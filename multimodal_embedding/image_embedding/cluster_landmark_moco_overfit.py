import os
import random
import re
import gc
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import matplotlib.cm as cm
import shutil

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from alignment import CanonicalAligner

from sklearn.metrics import pairwise_distances
import matplotlib.pyplot as plt
import csv
from shutil import copyfile
from PIL import Image
from sklearn.metrics import silhouette_score

try:
    import umap
except Exception:
    umap = None

try:
    import hdbscan
except Exception:
    hdbscan = None

from sklearn.cluster import KMeans

# ============================================================
# Config
# ============================================================
@dataclass
class CFG:
    # Data
    
    npy_root: str = "data/processed/landmarks_final_fix"
    img_root: str = "data/processed/image_landmarks" # 이미지 경로 확인 필수
    out_root: str = "data/processed/moco_landmark_out_teeth_overfit_k_64"

    # Model (MLP Settings)
    input_dim: int = 80
    hidden_dim: int = 256
    emb_dim: int = 768
    proj_dim: int = 256

    # Train (MoCo)
    epochs: int = 500
    batch_size: int = 2048
    num_workers: int = 8
    lr: float = 1e-3
    wd: float = 1e-4
    temperature: float = 0.1
    moco_m: float = 0.99
    queue_size: int = 4096
    seed: int = 42

    # Temporal positive
    use_temporal_positive: bool = True
    max_gap: int = 1
    temporal_prob: float = 0.5

    # Extract / Viz
    umap_neighbors: int = 15
    umap_min_dist: float = 0.0
    hdb_min_cluster_size: int = 2
    hdb_min_samples: int = 1
    
    # Eval
    eval_interval: int = 50
    val_ratio: float = 0.1
    
    # Logging
    log_temporal_stats_every: int = 50

    # ---------------------------------------------------------
    # [1] Geometry Settings (Corner & Flip)
    # ---------------------------------------------------------
    corner_idx: Tuple[int, int] = (7, 25)

    flip_pairs: List[Tuple[int, int]] = field(default_factory=lambda: [
        (4, 22), (5, 23), (6, 24), (7, 25),   
        (8, 26), (9, 27), (10, 28), (11, 29),
        (12, 30), (13, 31), (14, 32), (15, 33),  
        (16, 34), (17, 35), (18, 36), (19, 37),
        (20, 38), (21, 39),
    ])

    # ---------------------------------------------------------
    # [2] Feature Weighting
    # ---------------------------------------------------------
    use_feature_weighting: bool = True
    inner_lip_weight: float = 1.0
    
    inner_lip_indices: List[int] = field(default_factory=lambda: [
        15, 16, 17, 18, 19, 
        33, 34, 35, 36, 37
    ]) 
    use_teeth: bool = True
    teeth_weight: float = 2.0

    cluster_selection_method="leaf"
    cluster_selection_epsilon=0.05

    k=30

# ============================================================
# Utils
# ============================================================
def get_device() -> str:
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"

def seed_worker(worker_id):
    # worker마다 다른 seed를 주되, 매 실행마다 동일하도록 base_seed에서 파생
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def seed_everything(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # ✅ 결정론(Deterministic) 강제
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # ✅ 가능한 연산 결정론 강제(비결정 연산 쓰면 에러로 잡아줌)
    torch.use_deterministic_algorithms(True)

    # ✅ CUDA에서 matmul 결정론(환경변수)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

def parse_clip_and_frame(filename: str) -> Tuple[str, Optional[int]]:
    stem = os.path.splitext(filename)[0]
    match_f = re.search(r'_f(\d+)$', stem)
    if match_f:
        frame_idx = int(match_f.group(1))
        clip_id = stem[:match_f.start()]
        return clip_id, frame_idx
    match_d = re.search(r'(\d+)$', stem)
    if match_d:
        frame_idx = int(match_d.group(1))
        clip_id = stem[:match_d.start()].rstrip("_")
        return clip_id, frame_idx
    return stem, None

IMG_EXTS = [".png", ".jpg", ".jpeg", ".webp", ".bmp"]

def npy_to_img_path(cfg: CFG, npy_path: str) -> Optional[str]:
    """
    npy_root: data/processed/landmarks_final_fix
    img_root: data/processed/image_landmarks
    
    npy_path: data/processed/landmarks_final_fix/clip1/frame_005.npy
    -> return: data/processed/image_landmarks/clip1/frame_005.jpg
    """
    npy_path_obj = Path(npy_path)
    npy_root_obj = Path(cfg.npy_root)
    img_root_obj = Path(cfg.img_root)
    
    try:
        # 1. npy_root를 기준으로 하위 경로(상대 경로)만 추출
        # 예: clip1/frame_005.npy
        rel_path = npy_path_obj.relative_to(npy_root_obj)
    except ValueError:
        # npy_path가 npy_root 안에 없는 경우 (경로 꼬임 방지)
        return None

    # 2. 확장자(.npy) 제거
    # 예: clip1/frame_005
    rel_path_no_ext = rel_path.with_suffix('')
    
    # 3. img_root와 결합 후 확장자 탐색
    for ext in IMG_EXTS:
        # 예: data/processed/image_landmarks / clip1/frame_005 + .jpg
        cand = img_root_obj / rel_path_no_ext.with_suffix(ext)
        if cand.exists():
            return str(cand)
            
    return None

def save_montage(img_paths, save_path, ncol=10, thumb_size=128):
    if len(img_paths) == 0:
        return
    imgs = []
    for p in img_paths:
        try:
            imgs.append(Image.open(p).convert("RGB"))
        except:
            pass
    if not imgs: return

    imgs = [im.resize((thumb_size, thumb_size)) for im in imgs]
    n = len(imgs)
    ncol = min(ncol, n)
    nrow = (n + ncol - 1) // ncol

    canvas = Image.new("RGB", (ncol * thumb_size, nrow * thumb_size), (255, 255, 255))
    for i, im in enumerate(imgs):
        r = i // ncol
        c = i % ncol
        canvas.paste(im, (c * thumb_size, r * thumb_size))
    canvas.save(save_path)

from PIL import Image, ImageDraw, ImageFont

def save_annotated_montage(data_list, save_path, ncol=10, thumb_size=128):
    """
    data_list: List of tuples (img_path, score)
    """
    if len(data_list) == 0:
        return

    imgs = []
    for img_path, score in data_list:
        try:
            im = Image.open(img_path).convert("RGB")
            im = im.resize((thumb_size, thumb_size))
            
            # Draw Score
            draw = ImageDraw.Draw(im)
            
            # 텍스트 가독성을 위해 배경(검은색) 박스 살짝 추가
            text = f"{score:.2f}"
            
            # 폰트 설정 (기본 폰트 사용)
            try:
                # 폰트 크기를 키우고 싶으면 ttf 파일 경로를 지정해야 함. 
                # 없으면 기본 로드 (작을 수 있음)
                font = ImageFont.load_default() 
            except:
                font = None
            
            # 텍스트 위치 (좌측 상단)
            tx, ty = 3, 3
            
            # 텍스트 배경 그리기 (가독성 확보)
            bbox = draw.textbbox((tx, ty), text, font=font)
            draw.rectangle(bbox, fill="black")
            
            # 텍스트 쓰기 (노란색)
            draw.text((tx, ty), text, font=font, fill="yellow")

            imgs.append(im)
        except Exception as e:
            # 이미지 로드 실패 시 빈 검은색 이미지로 대체
            pass

    if not imgs: return

    n = len(imgs)
    ncol = min(ncol, n)
    nrow = (n + ncol - 1) // ncol

    canvas = Image.new("RGB", (ncol * thumb_size, nrow * thumb_size), (30, 30, 30)) # 배경 약간 회색
    for i, im in enumerate(imgs):
        r = i // ncol
        c = i % ncol
        canvas.paste(im, (c * thumb_size, r * thumb_size))
    
    canvas.save(save_path)

def two_phase_cluster(cfg: CFG, X_cluster: np.ndarray) -> np.ndarray:
    """
    X_cluster: (N, D)  # ✅ PCA space (recommended)
    return: labels (N,)
    """
    # [Step 1] HDBSCAN micro-clusters
    if hdbscan is None:
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=cfg.k, random_state=cfg.seed, n_init=10)
        return kmeans.fit_predict(X_cluster)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=cfg.hdb_min_cluster_size,
        min_samples=cfg.hdb_min_samples,
        cluster_selection_epsilon=cfg.cluster_selection_epsilon,
        metric="euclidean",
        cluster_selection_method=cfg.cluster_selection_method,
    )
    hdb_labels = clusterer.fit_predict(X_cluster)

    unique = sorted(set(hdb_labels))
    if -1 in unique:
        unique.remove(-1)

    out_dir = Path(cfg.out_root)
    print("Generating final visualization...")
    reducer_vis = umap.UMAP(
        n_neighbors=50, min_dist=0.1, n_components=2,
        metric="euclidean", random_state=cfg.seed
    )
    emb2 = reducer_vis.fit_transform(X_cluster)

    plot_clusters_color_marker(
        emb2, hdb_labels,
        out_dir / "final_first_stage_all_viz_marker.png",
        title=f"Final hdb-Stage Result | color+marker",
        s=10, alpha=0.78
    )

    # micro-cluster가 부족하면 HDBSCAN 결과 그대로 사용
    if len(unique) < cfg.k:
        return hdb_labels

    # [Step 2] centroid -> kmeans
    centroids = []
    valid_hdb = []
    for lbl in unique:
        mask = (hdb_labels == lbl)
        centroids.append(X_cluster[mask].mean(axis=0))
        valid_hdb.append(lbl)
    centroids = np.asarray(centroids)

    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=cfg.k, random_state=cfg.seed, n_init=10)
    meta_labels = kmeans.fit_predict(centroids)

    # map back
    final_labels = np.full(len(X_cluster), -1, dtype=np.int32)
    for hdb_lbl, meta_lbl in zip(valid_hdb, meta_labels):
        final_labels[hdb_labels == hdb_lbl] = int(meta_lbl)

    return final_labels

def one_phase_cluster(cfg: CFG, X_cluster: np.ndarray) -> np.ndarray:
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=cfg.k, random_state=cfg.seed, n_init=10)
    return kmeans.fit_predict(X_cluster)

def run_full_inference(cfg: CFG, all_paths: List[Path], model: nn.Module, device: str):
    """
    학습 종료 후 전체 데이터(Train+Val)에 대해 Feature 추출 및 
    1-Stage Clustering ( K-Means) 수행
    """
    print("\n" + "="*50)
    print(" >>> Starting Full Inference on ALL Data (1-Stage Clustering) <<<")
    print("="*50)

    model.eval()

    # 1. Dataset & Loader
    # Inference 시에는 Augmentation 없이 정렬만 수행
    aug_inf = LandmarkAugmentor(cfg, is_train=False, output_teeth=cfg.use_teeth)
    ds_full = LandmarkMoCoDataset(cfg, all_paths, aug_inf, aug_inf)
    
    # ✅ [FIX] Dataset이 실제로 캐싱한 "유효 샘플 경로"를 사용해야 함
    # (all_paths 기준 슬라이싱은 ds_full에서 continue가 발생하면 매핑이 깨질 수 있음)
    npy_paths = list(ds_full.path_cache)  # str path list (valid only)

    # Shuffle=False로 설정하여 순서 유지
    dl_full = DataLoader(
        ds_full,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        drop_last=False,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(cfg.seed),
        persistent_workers=(cfg.num_workers > 0),
    )
    # 2. Extract Features
    feats = []
    
    print("Extracting features...")
    with torch.no_grad():
        for (q, _) in tqdm(dl_full, desc="Full Inference"):
            q = q.to(device)
            z = model.encode(q)
            feats.append(z.cpu().numpy())
    
    if len(feats) == 0:
        print("No features extracted.")
        return

    X_all = np.concatenate(feats, axis=0)
    print(f"Feature shape: {X_all.shape}")

    # ✅ [FIX] 안전 체크: feature 개수와 path 개수 일치해야 함
    if len(npy_paths) != X_all.shape[0]:
        raise RuntimeError(
            f"[Mapping Error] npy_paths({len(npy_paths)}) != features({X_all.shape[0]}). "
            f"Dataset filtering/skip likely occurred unexpectedly."
        )

    # 3. Dimensionality Reduction (PCA -> UMAP)
    print("Running PCA...")
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(50, X_all.shape[1]), random_state=cfg.seed)
    Xp = pca.fit_transform(X_all)

    # ✅ 클러스터링은 PCA space에서만
    X_cluster = Xp

    labels = one_phase_cluster(cfg, X_cluster)
    valid = (labels != -1)
    n_valid = int(valid.sum())
    n_cls = len(set(labels[valid]))  # noise 제외

    sil = None
    if n_valid > 1 and n_cls >= 2:
        # silhouette는 feature space에서 계산해야 함: X_cluster 사용
        sil = float(silhouette_score(X_cluster[valid], labels[valid], metric="euclidean"))
        print(f"Silhouette (sample-level, no-noise): {sil:.4f}")
    else:
        print(f"Silhouette skipped (valid={n_valid}, clusters={n_cls})")
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = np.sum(labels == -1)
    print(f"Final Result: {n_clusters} clusters, {n_noise} noise samples.")

    if cfg.use_teeth==False:
        cfg.out_root="data/processed/moco_landmark_out_no_teeth_overfit"

    out_dir = Path(cfg.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    final_label_path = out_dir / "final_all_labels.npy"
    final_embed_path = out_dir / "final_all_embeds.npy"

    # labels 저장 (기존)
    label_dict = {}
    embed_dict = {}

    for i, path_str in enumerate(npy_paths):
        lbl = int(labels[i])
        if lbl == -1:
            continue

        label_dict[str(path_str)] = lbl

        # embedding 저장 (encode 결과)
        embed_dict[str(path_str)] = X_all[i].astype(np.float32)

    np.save(str(final_label_path), label_dict)
    np.save(str(final_embed_path), embed_dict)

    print(f"Saved labels to: {final_label_path}")
    print(f"Saved embeds to: {final_embed_path}")
    print(f"Removed noise samples: {np.sum(labels == -1)}")
    print(f"Saved samples: {len(embed_dict)}")
    
    # 6. Visualization
    if umap is not None:
        print("Generating final visualization...")
        reducer_vis = umap.UMAP(
            n_neighbors=50, min_dist=0.1, n_components=2,
            metric="euclidean", random_state=cfg.seed
        )
        emb2 = reducer_vis.fit_transform(Xp)

        plot_clusters_color_marker(
            emb2, labels,
            out_dir / "final_all_viz_marker.png",
            title=f"Final 1-Stage Result | Clusters={n_clusters} | color+marker",
            s=10, alpha=0.78
        )

        print("Saved final visualization.")

    else:
        print("UMAP not found, skipping final visualization...")

    report_cluster_diagnostics(cfg, labels, ds_full.data_cache, out_dir, tag="final")

    
    # 메모리 정리
    del ds_full, dl_full, X_all, labels
    gc.collect()


def save_cluster_images(cfg: CFG, top_n: int = 50, ncol: int = 10, thumb_size: int = 128):
    print(" >> Saving actual images by cluster + TOP-N montages...")

    out_dir = Path(cfg.out_root)
    label_path = out_dir / "final_all_labels.npy"
    if not label_path.exists():
        print(f"Error: {label_path} not found.")
        return

    results: Dict[str, int] = np.load(label_path, allow_pickle=True).item()

    # === (A) raw landmark 로드해서 {path -> (vec81)} 만들기 ===
    # NOTE: 여기서 vec81은 (81,) float (coords80 + teeth1)
    #       이미 학습 때 data_cache를 갖고 있지만, 여기 함수는 독립적으로 돌 수도 있으니 로드로 처리.
    raw_map: Dict[str, np.ndarray] = {}
    for npy_path_str in tqdm(results.keys(), desc="Loading landmarks for montage ranking"):
        try:
            v = np.load(npy_path_str).astype(np.float32).flatten()
            if v.size == 80:
                v = np.concatenate([v, [0.0]]).astype(np.float32)
            if v.size != 81:
                continue
            raw_map[npy_path_str] = v
        except:
            continue

    # === (B) 클러스터 폴더 생성 ===
    cluster_root = out_dir / "clusters"
    if cluster_root.exists():
        shutil.rmtree(cluster_root)
    cluster_root.mkdir(exist_ok=True)

    # === (C) 클러스터별 npy 리스트 모으기 ===
    cluster_to_paths: Dict[int, List[str]] = {}
    for npy_path_str, label in results.items():
        if label == -1:
            continue
        if npy_path_str not in raw_map:
            continue
        cluster_to_paths.setdefault(int(label), []).append(npy_path_str)

    # === (D) 이미지 복사 + centroid top-n montage ===
    copied = 0
    for label, npy_list in tqdm(cluster_to_paths.items(), desc="Per-cluster processing"):
        save_folder = cluster_root / str(label)
        save_folder.mkdir(exist_ok=True)

        # 1) 이미지 복사 (전부)
        for npy_path_str in npy_list:
            img_path_str = npy_to_img_path(cfg, npy_path_str)
            if img_path_str and os.path.exists(img_path_str):
                src = Path(img_path_str)
                dst = save_folder / src.name
                try:
                    shutil.copy2(src, dst)
                    copied += 1
                except:
                    pass

        # 2) centroid 계산 (coords80만 사용 추천)
        vecs = np.stack([raw_map[p] for p in npy_list], axis=0)   # (M,81)
        centroid = vecs.mean(axis=0, keepdims=True)
        dists = np.linalg.norm(vecs - centroid, axis=1)

        order = np.argsort(dists)                                    # 가까운게 대표

        top_idx = order[:min(top_n, len(order))]
        top_items = []
        for i in top_idx:
            npy_path_str = npy_list[int(i)]
            img_path_str = npy_to_img_path(cfg, npy_path_str)
            if img_path_str and os.path.exists(img_path_str):
                top_items.append((img_path_str, float(dists[int(i)])))

        # 4) 몽타주 저장 (거리값을 점수로 annotate)
        #    "score"를 dist로 찍어두면 대표성 확인하기 좋음
        montage_path = cluster_root / "montage" / str(label) / f"montage_top{len(top_items)}_centroidDist.png"
        montage_folder = cluster_root / "montage" / str(label)
        montage_folder.mkdir(parents=True,exist_ok=True)
        save_annotated_montage(
            top_items,
            str(montage_path),
            ncol=ncol,
            thumb_size=thumb_size
        )

    print(f"Done! Copied {copied} images to {cluster_root}")
    print(f"Also saved TOP-N montages per cluster (centroid-distance).")



def report_cluster_diagnostics(
    cfg: CFG,
    labels: np.ndarray,
    raw_data: np.ndarray,
    out_dir: Path,
    tag: str = "epoch"
):
    """
    labels: (N,) clustering 결과
    raw_data: (N,81)  (앞 80: (40,2) coords, 마지막 1: teeth score)
    out_dir: 저장 폴더
    tag: 파일명 구분용 ("ep050" 같은 거)
    """
    assert raw_data.ndim == 2 and raw_data.shape[1] >= 81
    assert len(labels) == raw_data.shape[0]

    teeth = raw_data[:, 80].astype(np.float32)

    # ✅ canonical align 먼저 적용
    aligner = CanonicalAligner(corner_idx=cfg.corner_idx)

    coords_raw = raw_data[:, :80].reshape(-1, 40, 2)
    coords_canon = np.empty_like(coords_raw, dtype=np.float32)

    for i in range(coords_raw.shape[0]):
        coords_canon[i], _ = aligner.align(coords_raw[i])

    # ✅ 이후 metric은 canonical 기준으로
    opening, width = compute_opening_width(coords_canon, center_ratio=0.30)
    coord_norm = np.linalg.norm(coords_canon.reshape(len(coords_canon), -1), axis=1)

    # ---- 클러스터별 요약 ----
    uniq = sorted(set(labels.tolist()))
    rows = []
    for lbl in uniq:
        mask = (labels == lbl)
        n = int(mask.sum())
        if n == 0:
            continue

        t = teeth[mask]
        op = opening[mask]
        wd = width[mask]
        cn = coord_norm[mask]

        rows.append([
            int(lbl),
            n,
            float(t.mean()),  float(t.std()),
            float(op.mean()), float(op.std()),
            float(wd.mean()), float(wd.std()),
            float(cn.mean()), float(cn.std()),
        ])

    # ---- 저장 ----
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"cluster_diag_{tag}.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "cluster", "count",
            "teeth_mean", "teeth_std",
            "opening_mean", "opening_std",
            "width_mean", "width_std",
            "coordNorm_mean", "coordNorm_std",
        ])
        writer.writerows(rows)

    # ---- quick print 상위 몇 개만 ----
    # teeth_std가 너무 작고 cluster별 teeth_mean이 극단적으로 갈리면 "치아로만 뭉침" 의심
    rows_sorted = sorted(rows, key=lambda r: (r[2], -r[1]))  # teeth_mean 기준 정렬
    print(f"\n[ClusterDiag:{tag}] saved -> {csv_path}")
    print("  (showing first 8 clusters sorted by teeth_mean)")
    for r in rows_sorted[:8]:
        print(f"  c={r[0]:>2} n={r[1]:>5} | teeth μ={r[2]:.3f} σ={r[3]:.3f} | "
      f"open μ={r[4]:.3f} σ={r[5]:.3f} | width μ={r[6]:.3f} σ={r[7]:.3f}")
    # ---- 전역 상관(참고용) ----
    # labels가 categorical이라 완전한 의미는 없지만, "대충 teeth가 label을 밀고 가는지" 감만 봄
    try:
        valid = labels != -1
        if valid.sum() > 10:
            corr = np.corrcoef(teeth[valid], labels[valid].astype(np.float32))[0, 1]
            print(f"  approx corr(teeth, label) = {corr:.4f}  (rough indicator)")
    except Exception:
        pass


def compute_opening_width(coords_40x2: np.ndarray, center_ratio: float = 0.30):
    """
    coords_40x2: (N, 40, 2)
    center_ratio: x-중앙에 해당하는 점들만 사용해서 opening 계산 (0~1)
                 0.30이면 x중앙 30% 구간에 들어오는 포인트들로 y-span을 봄.
    return:
        opening: (N,)
        width:   (N,)
    """
    x = coords_40x2[:, :, 0]
    y = coords_40x2[:, :, 1]

    # width = 좌우 범위
    x_min = x.min(axis=1)
    x_max = x.max(axis=1)
    width = x_max - x_min  # (N,)

    # opening = 중앙 x-구간에 있는 점들의 y 범위
    x_mid = (x_min + x_max) * 0.5
    half = width * (center_ratio * 0.5)

    # 중앙 구간 마스크: |x - x_mid| <= half
    mask = np.abs(x - x_mid[:, None]) <= half[:, None]

    # 마스크가 너무 빡세서 점이 0개가 되는 샘플 방지: fallback으로 전체 y-span 사용
    opening = np.zeros(x.shape[0], dtype=np.float32)
    for i in range(x.shape[0]):
        if mask[i].any():
            yi = y[i][mask[i]]
            opening[i] = yi.max() - yi.min()
        else:
            # fallback
            opening[i] = y[i].max() - y[i].min()

    return opening, width

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm

def plot_clusters_color_marker(
    emb2,
    labels,
    out_path,
    title,
    s=10,
    alpha=0.75,
    show_legend=True,
    legend_max_cols=6,      # adjust if too wide
    legend_fontsize=8,
):
    labels = np.asarray(labels)
    noise_mask = (labels == -1)
    cluster_ids = sorted([c for c in np.unique(labels) if c != -1])

    # markers (expand if you have more clusters)
    markers = [
        'o','s','D','P','h','H','d','p','8',
        '>','<','^','X', '8', '*', 'd', 
    ]
    marker_map = {cid: markers[i % len(markers)] for i, cid in enumerate(cluster_ids)}

    # color palette (tab20 + tab20b + tab20c)
    palette = []
    for cmap_name in ["tab20", "tab20b", "tab20c"]:
        cmap = cm.get_cmap(cmap_name)
        palette.extend([cmap(i) for i in range(cmap.N)])
    color_map = {cid: palette[i % len(palette)] for i, cid in enumerate(cluster_ids)}

    fig, ax = plt.subplots(figsize=(12, 10))

    # noise first
    if np.any(noise_mask):
        ax.scatter(
            emb2[noise_mask, 0], emb2[noise_mask, 1],
            c="lightgray", s=2, alpha=0.12, marker=".", linewidths=0
        )

    # clusters
    for cid in cluster_ids:
        m = (labels == cid)
        ax.scatter(
            emb2[m, 0], emb2[m, 1],
            c=[color_map[cid]],
            marker=marker_map[cid],
            s=s, alpha=alpha,
            edgecolors="black", linewidths=0.15,
            label=f"C{cid}"
        )

    ax.set_title(title)

    legend_loc="upper right"

    # ---- Legend ----
    if show_legend and len(cluster_ids) > 0:
        handles = [
            Line2D([0],[0],
                   marker=marker_map[cid],
                   color='w',
                   label=f"C{cid}",
                   markerfacecolor=color_map[cid],
                   markeredgecolor='black',
                   markersize=5,   # smaller
                   linewidth=0)
            for cid in cluster_ids
        ]

        ncol = min(6, int(np.ceil(len(cluster_ids) / 8)))  # more rows, fewer columns
        ax.legend(
            handles=handles,
            loc=legend_loc,
            frameon=True,
            framealpha=0.6,      # transparent so plot remains visible
            fontsize=7,
            ncol=ncol,
            borderpad=0.3,
            labelspacing=0.3,
            handletextpad=0.3,
            columnspacing=0.6
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


class LandmarkAugmentor:
    def __init__(self, cfg: CFG, is_train=True, output_teeth: bool = True):
        self.cfg = cfg
        self.is_train = is_train
        self.output_teeth = output_teeth
        self.aligner = CanonicalAligner(corner_idx=cfg.corner_idx)

    def normalize(self, x):
        has_score = (x.size == 81)
        if has_score:
            coords = x[:-1].reshape(-1, 2)
            score = x[-1]
        else:
            coords = x.reshape(-1, 2)
            score = 0.0

        x_canon, _ = self.aligner.align(coords)
        x_flat = x_canon.flatten()

        if has_score:
            return np.concatenate([x_flat, [score]]).astype(np.float32)
        return x_flat.astype(np.float32)

    def apply_weighting(self, x):
        if self.cfg.use_feature_weighting and len(self.cfg.inner_lip_indices) > 0:
            x[self.cfg.inner_lip_indices] *= self.cfg.inner_lip_weight
        return x

    def random_flip(self, x, rng: np.random.Generator):
        # x: (40, 2)
        if rng.random() < 0.5:
            x = x.copy()
            x[:, 0] = -x[:, 0]
            if len(self.cfg.flip_pairs) > 0:
                x_flipped = x.copy()
                for i, j in self.cfg.flip_pairs:
                    if i < len(x) and j < len(x):
                        x_flipped[i] = x[j]
                        x_flipped[j] = x[i]
                return x_flipped
        return x

    def __call__(self, x_orig, rng: Optional[np.random.Generator] = None):
        # rng 없으면 (viz/inf 등) 고정 RNG로 처리
        if rng is None:
            rng = np.random.default_rng(0)

        has_score = (x_orig.size == 81)
        if has_score:
            coords = x_orig[:-1].reshape(-1, 2)
            score = float(x_orig[-1])
        else:
            coords = x_orig.reshape(-1, 2)
            score = 0.0

        # 1) canonical align (결정론)
        x_canon, _ = self.aligner.align(coords)

        # 2) augmentation (결정론: rng 기반)
        if self.is_train:
            x_canon = self.random_flip(x_canon, rng)

            theta = rng.uniform(-0.10, 0.10)
            c, s = np.cos(theta), np.sin(theta)
            R = np.array([[c, -s], [s, c]], dtype=np.float32)
            x_canon = x_canon @ R.T

            sc = rng.uniform(0.97, 1.03)
            x_canon = x_canon * sc

            noise = rng.normal(0.0, 0.003, size=x_canon.shape).astype(np.float32)
            x_canon = x_canon + noise

        # 3) weighting
        x_canon = self.apply_weighting(x_canon)

        x_flat = x_canon.flatten()

        if self.output_teeth:
            out = np.concatenate([x_flat, [score * self.cfg.teeth_weight]]).astype(np.float32)
        else:
            out = x_flat.astype(np.float32)
        return torch.tensor(out, dtype=torch.float32)


# ============================================================
# Model & MoCo
# ============================================================
class SimpleMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)

class MoCoLandmark(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        
        self.encoder_q = SimpleMLP(cfg.input_dim, cfg.hidden_dim, cfg.emb_dim)
        self.proj_q = nn.Sequential(nn.ReLU(), nn.Linear(cfg.emb_dim, cfg.proj_dim))

        self.encoder_k = SimpleMLP(cfg.input_dim, cfg.hidden_dim, cfg.emb_dim)
        self.proj_k = nn.Sequential(nn.ReLU(), nn.Linear(cfg.emb_dim, cfg.proj_dim))

        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
        for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        self.register_buffer("queue", torch.randn(cfg.proj_dim, cfg.queue_size))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        m = self.cfg.moco_m
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * m + param_q.data * (1. - m)
        for param_q, param_k in zip(self.proj_q.parameters(), self.proj_k.parameters()):
            param_k.data = param_k.data * m + param_q.data * (1. - m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        
        if ptr + batch_size > self.cfg.queue_size:
            rem = self.cfg.queue_size - ptr
            self.queue[:, ptr:self.cfg.queue_size] = keys[:rem].T
            self.queue[:, :batch_size-rem] = keys[rem:].T
        else:
            self.queue[:, ptr:ptr + batch_size] = keys.T
            
        ptr = (ptr + batch_size) % self.cfg.queue_size
        self.queue_ptr[0] = ptr

    def forward(self, im_q, im_k, is_eval=False):
        """
        is_eval=True 일 경우: Momentum Update와 Queue Update를 건너뜀 (검증용)
        """
        feat_q = self.encoder_q(im_q)
        proj_q = self.proj_q(feat_q)
        q = F.normalize(proj_q, dim=1)

        with torch.no_grad():
            # 검증 때는 Momentum Encoder를 업데이트하지 않음 (Key는 현재 상태 그대로 사용)
            if not is_eval:
                self._momentum_update_key_encoder()
            
            feat_k = self.encoder_k(im_k)
            proj_k = self.proj_k(feat_k)
            k = F.normalize(proj_k, dim=1)

        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.cfg.temperature

        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(logits.device)
        loss = F.cross_entropy(logits, labels)

        # 검증 때는 Queue에 데이터를 넣지 않음 (Train 데이터 오염 방지)
        if not is_eval:
            self._dequeue_and_enqueue(k)
            
        return loss

    @torch.no_grad()
    def encode(self, x):
        return F.normalize(self.encoder_q(x), dim=1)


class LandmarkMoCoDataset(Dataset):
    def __init__(self, cfg: CFG, paths: List[Path], augmentor_q, augmentor_k):
        self.cfg = cfg
        self.paths = paths
        self.aug_q = augmentor_q
        self.aug_k = augmentor_k
        
        print("Caching all landmarks to memory...")
        self.data_cache = []
        self.meta_cache = []
        self.path_cache = []
        
        clip_groups = {} 
        cnt=0

        for idx, p in enumerate(tqdm(paths)):
            try:
                # 🔹 [1] image 존재 여부 먼저 체크
                img_path = npy_to_img_path(cfg, str(p))
                if img_path is None or not os.path.exists(img_path):
                    continue   # image 없으면 완전 무시

                # 🔹 [2] npy 로드
                raw_data = np.load(p)
                raw_data = raw_data.flatten()

                if raw_data.size == 81:
                    pass
                elif raw_data.size == 80:
                    raw_data = np.concatenate([raw_data, [0.0]]).astype(np.float32)
                else:
                    continue

                self.data_cache.append(raw_data)
                self.path_cache.append(str(p))

                clip_id, frame_idx = parse_clip_and_frame(p.name)
                self.meta_cache.append((clip_id, frame_idx))

                if frame_idx is not None:
                    if clip_id not in clip_groups:
                        clip_groups[clip_id] = []
                    clip_groups[clip_id].append((frame_idx, len(self.data_cache)-1))

            except Exception:
                continue


        # 리스트를 numpy array로 변환 (N, 81)
        if len(self.data_cache) > 0:
            self.data_cache = np.array(self.data_cache, dtype=np.float32)
        else:
            print("⚠️ Warning: No valid data loaded! Check file paths or dimensions.")
            # 빈 상태로 넘어가면 DataLoader에서 에러나므로 여기서 멈추는게 낫지만
            # 일단 진행하도록 둡니다.

        print("npy files correspond to image:"+str(len(self.data_cache)))
        
        self.temporal_neighbors = {}
        for clip_id, frames in clip_groups.items():
            frames.sort(key=lambda x: x[0])
            frame_indices = np.array([f[0] for f in frames])
            dataset_indices = np.array([f[1] for f in frames])
            self.temporal_neighbors[clip_id] = (frame_indices, dataset_indices)

        self.stable_set = self._compute_stable_sets(keep_percent=30)

    def _compute_stable_sets(self, keep_percent=30):
        stable_set = {}
        for clip_id, (f_indices, d_indices) in self.temporal_neighbors.items():
            if len(d_indices) < 3: continue
            
            # (T, 81)
            raw_lms = self.data_cache[d_indices]
            
            # Stability 계산할 때는 좌표(80개)만 쓰는 게 안전함
            # Augmentor.normalize가 81개를 받아서 처리하도록 수정되었으므로 그대로 호출
            lms_n = np.stack([self.aug_q.normalize(lm.copy()) for lm in raw_lms], axis=0)
            
            # 좌표 부분(80개)만 써서 움직임 계산 (81번째 점수는 움직임이 아님)
            # lms_n은 (T, 81) 일 것임 (normalize가 81개를 반환한다면)
            # 안전하게 앞 80개만 reshape해서 계산
            coords_n = lms_n[:, :-1].reshape(-1, 40, 2)
            
            diffs = np.linalg.norm(coords_n[1:] - coords_n[:-1], axis=2)
            motion = diffs.mean(axis=1)
            thr = np.percentile(motion, keep_percent)

            s = set()
            for t in range(1, len(d_indices)):
                if motion[t-1] <= thr:
                    s.add(int(d_indices[t]))
            stable_set[clip_id] = s
        return stable_set

    def __len__(self):
        return len(self.data_cache)
    
    def _get_temporal_positive_idx(self, idx: int, rng: np.random.Generator) -> int:
        clip_id, frame_idx = self.meta_cache[idx]
        if frame_idx is None or clip_id not in self.temporal_neighbors:
            return idx
        if clip_id not in self.stable_set or idx not in self.stable_set[clip_id]:
            return idx

        f_indices, d_indices = self.temporal_neighbors[clip_id]
        pos = np.searchsorted(f_indices, frame_idx)

        start = max(0, pos - self.cfg.max_gap)
        end   = min(len(f_indices), pos + self.cfg.max_gap + 1)

        candidates = []
        for i in range(start, end):
            if i == pos:
                continue
            j = int(d_indices[i])
            if j in self.stable_set[clip_id]:
                candidates.append(j)

        # ✅ 결정은 rng로만 (완전 재현)
        if candidates and (rng.random() < self.cfg.temporal_prob):
            # rng.choice는 list도 가능하지만, 안전하게 index로 선택
            pick = int(rng.integers(0, len(candidates)))
            return int(candidates[pick])

        return idx

    def __getitem__(self, idx):
        lm_q_raw = self.data_cache[idx]

        base = self.cfg.seed * 10_000_000 + idx
        rng_pos = np.random.default_rng(base + 0)  # temporal positive 결정용
        rng_q   = np.random.default_rng(base + 1)  # q augment
        rng_k   = np.random.default_rng(base + 2)  # k augment

        idx_k = idx
        if self.cfg.use_temporal_positive:
            idx_k = self._get_temporal_positive_idx(idx, rng_pos)

        lm_k_raw = self.data_cache[idx_k]          # ✅ idx_k 결정 후 로드

        q = self.aug_q(lm_q_raw, rng=rng_q)
        k = self.aug_k(lm_k_raw, rng=rng_k)

        return q, k
    
class CachedVizDataset(Dataset):
    def __init__(self, cfg: CFG, data_cache: np.ndarray, augmentor):
        self.cfg = cfg
        self.data_cache = data_cache
        self.aug = augmentor

    def __len__(self):
        return len(self.data_cache)

    def __getitem__(self, idx):
        x = self.data_cache[idx]
        rng = np.random.default_rng(self.cfg.seed * 10_000_000 + idx)  # 고정
        q = self.aug(x, rng=rng)
        return q, q
    
def train_moco_landmark(cfg: CFG):
    device = get_device()
    seed_everything(cfg.seed)
    cfg.input_dim = 81 if cfg.use_teeth else 80
    
    # 1. Paths (전체 데이터를 학습용으로 사용)
    npy_root = Path(cfg.npy_root)
    all_paths = sorted(list(npy_root.rglob("*.npy")))
    if not all_paths:
        print(f"No .npy files found in {cfg.npy_root}")
        return

    random.shuffle(all_paths)
    
    # [수정됨] Validation Split 제거 -> 전체가 Train Set
    train_paths = all_paths
    print(f" >> Training on ALL {len(train_paths)} samples (No Validation Set).")

    # 2. Dataset & Loader
    aug_train = LandmarkAugmentor(cfg, is_train=True, output_teeth=cfg.use_teeth)
    
    # ds_val, dl_val 제거됨
    ds_train = LandmarkMoCoDataset(cfg, train_paths, aug_train, aug_train)

    # ---- VIZ cache (한 번만 만들기) ----
    aug_viz = LandmarkAugmentor(cfg, is_train=False, output_teeth=cfg.use_teeth)

    ds_viz = CachedVizDataset(cfg, ds_train.data_cache, aug_viz)

    g = torch.Generator()
    g.manual_seed(cfg.seed)

    dl_viz = DataLoader(
        ds_viz,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        drop_last=False,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )

    dl_train = DataLoader(
        ds_train,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
        persistent_workers=True,
        pin_memory=True,
        prefetch_factor=3,
        worker_init_fn=seed_worker,
        generator=g,                 # ✅ shuffle까지 고정
    )

    # 3. Model
    model = MoCoLandmark(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)   

    scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None
    
    out_dir = Path(cfg.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Starting MoCo training... (Inner Lip Weight: {cfg.inner_lip_weight}x)")
    
    # [수정됨] Best Model 기준을 Train Loss로 변경
    best_train_loss = float('inf')

    for epoch in range(1, cfg.epochs + 1):
        # --- Train Loop ---
        model.train()
        train_loss_sum = 0
        train_count = 0
        
        pbar = tqdm(dl_train, desc=f"Ep {epoch} [Train]", leave=False)
        for q, k in pbar:
            q, k = q.to(device, non_blocking=True), k.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    loss = model(q, k, is_eval=False)   # ✅ forward 딱 1번
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = model(q, k, is_eval=False)       # ✅ forward 딱 1번
                loss.backward()
                optimizer.step()

            train_loss_sum += loss.item()
            train_count += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            
        avg_train_loss = train_loss_sum / train_count
        print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f}")

        # [수정됨] Save Best Model based on TRAIN Loss
        # Overfitting이 목표이므로 Train Loss가 낮아질수록 좋은 모델로 간주
        if avg_train_loss < best_train_loss:
            best_train_loss = avg_train_loss
            torch.save(model.state_dict(), out_dir / "moco_landmark_best.pt")
            print(f"  >>> New Best Model Saved! (Train Loss: {best_train_loss:.6f})")

        if epoch % cfg.eval_interval == 0 or epoch == cfg.epochs:
            print(f" >> Running Full Visualization on Epoch {epoch} (All Data)...")
            model.eval()

            feats = []
            with torch.no_grad():
                for q, _ in tqdm(dl_viz, desc=f"Ep {epoch} Viz", leave=False):
                    q = q.to(device, non_blocking=True)
                    z = model.encode(q)
                    feats.append(z.cpu().numpy())

            if not feats:
                continue

            X_all = np.concatenate(feats, axis=0)

            # PCA -> (optional) UMAP 10D for visualization
            from sklearn.decomposition import PCA
            pca = PCA(n_components=min(50, X_all.shape[1]), random_state=cfg.seed)
            Xp = pca.fit_transform(X_all)

            # ✅ 클러스터링은 PCA space에서만
            X_cluster = Xp
            labels = one_phase_cluster(cfg, X_cluster)
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            print(f" -> Ep {epoch} Result: {n_clusters} clusters found (1-phase).")

            report_cluster_diagnostics(cfg, labels, ds_train.data_cache, out_dir, tag=f"ep{epoch:03d}")

            # =========================
            # 2D viz (color + marker) + heatmaps
            # =========================
            if umap is not None:
                reducer2 = umap.UMAP(
                    n_neighbors=50, min_dist=0.1, n_components=2,
                    metric="euclidean", random_state=cfg.seed
                )
                emb2 = reducer2.fit_transform(Xp)   # ✅ viz-only
            else:
                emb2 = Xp[:, :2]

            # ---- (A) Cluster scatter: color + marker ----
            plot_clusters_color_marker(
                emb2, labels,
                out_dir / f"viz_epoch_{epoch:03d}_all_data_marker.png",
                title=f"Ep {epoch} (All Data) | Clusters={n_clusters} | 1-phase | color+marker",
                s=10, alpha=0.78
            )


            # ---- (B) Heatmaps ----
            raw_data = ds_train.data_cache
            t_vals = raw_data[:, 80]
            coords = raw_data[:, :80].reshape(-1, 40, 2)
            opening_vals, width_vals = compute_opening_width(coords, center_ratio=0.30)

            def save_heatmap(values, title, fname, cmap):
                plt.figure(figsize=(12, 10))
                sc = plt.scatter(emb2[:, 0], emb2[:, 1], c=values, cmap=cmap, s=2, alpha=0.6)
                plt.colorbar(sc, label=title)
                plt.title(f"Ep {epoch} | {title}")
                plt.savefig(out_dir / fname, dpi=200)
                plt.close()

            save_heatmap(t_vals, "Teeth Score", f"dist_teeth_ep{epoch:03d}.png", "coolwarm")
            save_heatmap(opening_vals, "Opening", f"dist_opening_ep{epoch:03d}.png", "inferno")
            save_heatmap(width_vals, "Width", f"dist_width_ep{epoch:03d}.png", "plasma")
                

            del X_all, Xp, feats, labels
            gc.collect()

            
    # 마지막 모델 저장
    torch.save(model.state_dict(), out_dir / "moco_landmark_final.pt")
    print(f"Training Complete. Best Train Loss: {best_train_loss:.6f}")

    # ============================================================
    # Final Inference
    # ============================================================
    best_model_path = out_dir / "moco_landmark_best.pt"
    if best_model_path.exists():
        print("Loading best model (lowest train loss) for full inference...")
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint)
    else:
        print("Best model not found, using final model...")

    run_full_inference(cfg, all_paths, model, device)

if __name__ == "__main__":
    cfg = CFG()
    cfg.input_dim = 81 if cfg.use_teeth else 80
    train_moco_landmark(cfg)
    save_cluster_images(cfg)
