import os
import random
import re
import gc
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Dict, Optional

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

try:
    import umap
except Exception:
    umap = None

try:
    import hdbscan
except Exception:
    hdbscan = None


# ============================================================
# Config
# ============================================================
@dataclass
class CFG:
    # Data
    npy_root: str = "data/processed/landmarks_final_fix"
    img_root: str = "data/processed/image_landmarks" # 이미지 경로 확인 필수
    out_root: str = "data/processed/moco_landmark_out_teeth"

    # Model (MLP Settings)
    input_dim: int = 81
    hidden_dim: int = 256
    emb_dim: int = 128
    proj_dim: int = 128

    # Train (MoCo)
    epochs: int = 300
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
    hdb_min_cluster_size: int = 15
    hdb_min_samples: int = 3
    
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
    inner_lip_weight: float = 2.0
    
    inner_lip_indices: List[int] = field(default_factory=lambda: [
        15, 16, 17, 18, 19, 
        33, 34, 35, 36, 37
    ]) 
    teeth_weight=2.0

    cluster_selection_method="leaf"
    cluster_selection_epsilon=0.25


# ============================================================
# Utils
# ============================================================
def get_device() -> str:
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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


# ============================================================
# [NEW] Full Inference Function
# ============================================================
def run_full_inference(cfg: CFG, all_paths: List[Path], model: nn.Module, device: str):
    """
    학습 종료 후 전체 데이터(Train+Val)에 대해 Feature 추출 및 클러스터링 수행
    """
    print("\n" + "="*50)
    print(" >>> Starting Full Inference on ALL Data (Train + Val) <<<")
    print("="*50)

    # 1. Dataset & Loader for ALL data (No Augmentation)
    #    Inference 시에는 is_train=False로 하여 랜덤 변형을 끕니다.
    aug_inf = LandmarkAugmentor(cfg, is_train=False)
    
    # 전체 데이터를 대상으로 하는 Dataset 생성
    print(f"Creating inference dataset for {len(all_paths)} files...")
    ds_full = LandmarkMoCoDataset(cfg, all_paths, aug_inf, aug_inf)
    
    # Shuffle=False로 설정하여 순서를 유지 (path matching 용이)
    dl_full = DataLoader(ds_full, batch_size=cfg.batch_size, shuffle=False, 
                         num_workers=cfg.num_workers, drop_last=False, pin_memory=True)

    # 2. Extract Features
    model.eval()
    feats = []
    
    print("Extracting features...")
    with torch.no_grad():
        for q, _ in tqdm(dl_full, desc="Full Inference"):
            q = q.to(device)
            z = model.encode(q)
            feats.append(z.cpu().numpy())
    
    if len(feats) == 0:
        print("No features extracted.")
        return

    X_all = np.concatenate(feats, axis=0)
    print(f"Feature shape: {X_all.shape}")

    # 3. Clustering Process (PCA -> UMAP -> HDBSCAN)
    #    메모리 절약 및 노이즈 제거를 위해 PCA 먼저 수행
    from sklearn.decomposition import PCA
    print("Running PCA...")
    pca = PCA(n_components=min(50, X_all.shape[1]), random_state=cfg.seed)
    Xp = pca.fit_transform(X_all)

    Xu = Xp
    if umap is not None:
        print("Running UMAP...")
        reducer = umap.UMAP(n_neighbors=cfg.umap_neighbors, 
                            min_dist=cfg.umap_min_dist, 
                            n_components=10, 
                            metric="cosine", 
                            random_state=cfg.seed)
        Xu = reducer.fit_transform(Xp)
    else:
        print("UMAP not found, skipping...")

    labels = np.full(len(X_all), -1) # Default noise
    
    if hdbscan is not None:
        print("Running HDBSCAN...")
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=cfg.hdb_min_cluster_size, 
            min_samples=cfg.hdb_min_samples,
            cluster_selection_epsilon=CFG.cluster_selection_epsilon,
            metric="euclidean", 
            cluster_selection_method=CFG.cluster_selection_method
        )
        labels = clusterer.fit_predict(Xu)
    else:
        print("HDBSCAN not found, skipping clustering...")

    # 4. Save Results (.npy)
    out_dir = Path(cfg.out_root)
    final_npy_path = out_dir / "final_all_labels.npy"
    
    # { 'path': label } 딕셔너리 생성
    result_dict = {}
    
    # ds_full.path_cache는 원본 경로 문자열 리스트를 가지고 있음
    # dl_full이 shuffle=False이므로 순서가 일치함
    for i, label in enumerate(labels):
        if i < len(ds_full.path_cache):
            path_str = ds_full.path_cache[i]
            result_dict[path_str] = int(label)
            
    np.save(str(final_npy_path), result_dict)
    print(f"Saved final labels to: {final_npy_path}")
    
    # 5. Summary & Visualization (Optional)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = np.sum(labels == -1)
    print(f"Final Result: {n_clusters} clusters found, {n_noise} noise samples.")

    # 전체 데이터에 대한 UMAP 시각화 저장
    if umap is not None:
        print("Generating final visualization...")
        reducer_vis = umap.UMAP(n_neighbors=50, min_dist=0.1, n_components=2, metric="cosine", random_state=cfg.seed)
        emb2 = reducer_vis.fit_transform(Xp)
        
        plt.figure(figsize=(12, 10))
        noise_mask = (labels == -1)
        # Noise
        plt.scatter(emb2[noise_mask, 0], emb2[noise_mask, 1], c='lightgray', s=1, alpha=0.1, label='Noise')
        # Clusters
        if np.any(~noise_mask):
            plt.scatter(emb2[~noise_mask, 0], emb2[~noise_mask, 1], c=labels[~noise_mask], cmap='tab20', s=2, alpha=0.6)
            
        plt.title(f"Final All Data | Clusters={n_clusters}")
        plt.savefig(out_dir / "final_all_viz.png")
        plt.close()
        print("Saved final visualization.")

    
    
    # 메모리 정리
    del ds_full, dl_full, X_all, Xu, labels
    gc.collect()

def save_cluster_images(cfg: CFG):
    print(" >> Saving actual images by cluster...")
    
    # 1. 저장된 라벨 파일 로드
    out_dir = Path(cfg.out_root)
    label_path = out_dir / "final_all_labels.npy"
    
    if not label_path.exists():
        print(f"Error: {label_path} not found.")
        return

    # { 'path/to/frame.npy': label_int }
    results = np.load(label_path, allow_pickle=True).item()
    
    # 2. 클러스터별 폴더 생성
    cluster_root = out_dir / "clusters"
    if cluster_root.exists():
        shutil.rmtree(cluster_root) # 기존 폴더 있으면 삭제 후 재생성 (선택사항)
    cluster_root.mkdir(exist_ok=True)
    
    # 3. 이미지 복사
    count = 0
    for npy_path_str, label in tqdm(results.items(), desc="Copying images"):
        if label == -1: continue # 노이즈(-1)는 저장 안 함 (필요하면 저장하세요)
        
        # (1) npy 경로 -> 이미지 경로 변환
        img_path_str = npy_to_img_path(cfg, npy_path_str)
        
        if img_path_str and os.path.exists(img_path_str):
            # (2) 해당 클러스터 폴더 만들기
            save_folder = cluster_root / str(label)
            save_folder.mkdir(exist_ok=True)
            
            # (3) 파일 복사
            src = Path(img_path_str)
            dst = save_folder / src.name
            shutil.copy2(src, dst)
            count += 1
            
            # (옵션) 너무 많으면 클러스터당 100장까지만 저장하기
            # if len(list(save_folder.glob("*"))) > 100: continue
            
    print(f"Done! Copied {count} images to {cluster_root}")


class LandmarkAugmentor:
    def __init__(self, cfg: CFG, is_train=True):
        self.cfg = cfg
        self.is_train = is_train
        self.aligner = CanonicalAligner(corner_idx=cfg.corner_idx)

    def normalize(self, x):
        """Stability Check용 (Augmentation 없이 정렬만)"""
        # x: (81,) or (80,)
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
        # x는 여기서 (40, 2) 형태여야 함
        if self.cfg.use_feature_weighting and len(self.cfg.inner_lip_indices) > 0:
            x[self.cfg.inner_lip_indices] *= self.cfg.inner_lip_weight
        return x

    def random_flip(self, x):
        # x: (40, 2) 좌표
        if np.random.rand() < 0.5:
            x[:, 0] = -x[:, 0]
            if len(self.cfg.flip_pairs) > 0:
                x_flipped = x.copy()
                for i, j in self.cfg.flip_pairs:
                    if i < len(x) and j < len(x):
                        x_flipped[i] = x[j]
                        x_flipped[j] = x[i]
                return x_flipped
        return x

    def __call__(self, x_orig):
        # 1. 분리
        has_score = (x_orig.size == 81)
        if has_score:
            coords = x_orig[:-1].reshape(-1, 2)
            score = x_orig[-1]
        else:
            coords = x_orig.reshape(-1, 2)
            score = 0.0

        # 2. 정렬
        x_canon, _ = self.aligner.align(coords)
        
        # 3. Augmentation (좌표만!)
        if self.is_train:
            x_canon = self.random_flip(x_canon) 
            
            theta = np.random.uniform(-0.10, 0.10)
            c, s = np.cos(theta), np.sin(theta)
            R = np.array([[c, -s],[s, c]], dtype=np.float32)
            x_canon = x_canon @ R.T

            sc = np.random.uniform(0.97, 1.03)
            x_canon = x_canon * sc

            x_canon = x_canon + np.random.normal(0, 0.003, x_canon.shape).astype(np.float32)

        # 4. Weighting
        x_canon = self.apply_weighting(x_canon)
        
        # 5. 합치기
        x_flat = x_canon.flatten()
        
        # [중요] Score 가중치 (선택사항: 2.0배 강조)
        final_vec = np.concatenate([x_flat, [score * self.cfg.teeth_weight]])
        
        return torch.tensor(final_vec, dtype=torch.float32)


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

        for idx, p in enumerate(tqdm(paths)):
            try:
                # [수정된 로직] 81차원 / 80차원 모두 지원
                raw_data = np.load(p) # (81,) or (80,) or (40, 2)
                raw_data = raw_data.flatten() # 일단 1차원으로 폅니다.

                # 1. 81개짜리 (Teeth Score 포함)
                if raw_data.size == 81:
                    pass # OK, 그대로 사용
                # 2. 80개짜리 (기존 데이터) -> 끝에 0.0 붙여서 81개로 맞춤
                elif raw_data.size == 80:
                    raw_data = np.concatenate([raw_data, [0.0]]).astype(np.float32)
                else:
                    # 40x2도 아니고 80도 아니고 81도 아니면 스킵
                    continue 
                
                self.data_cache.append(raw_data)
                self.path_cache.append(str(p))
                
                clip_id, frame_idx = parse_clip_and_frame(p.name)
                self.meta_cache.append((clip_id, frame_idx))
                
                if frame_idx is not None:
                    if clip_id not in clip_groups: clip_groups[clip_id] = []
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
    
    # ... 나머지 메서드(_get_temporal_positive_idx, __getitem__)는 그대로 둠 ...
    def _get_temporal_positive_idx(self, idx):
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
            if i == pos: continue
            j = int(d_indices[i])
            if j in self.stable_set[clip_id]:
                candidates.append(j)

        if candidates and random.random() < self.cfg.temporal_prob:
            return random.choice(candidates)
        return idx

    def __getitem__(self, idx):
        lm_q_raw = self.data_cache[idx]
        idx_k = idx
        if self.cfg.use_temporal_positive:
            idx_k = self._get_temporal_positive_idx(idx)
        lm_k_raw = self.data_cache[idx_k]

        q = self.aug_q(lm_q_raw)
        k = self.aug_k(lm_k_raw)
        return q, k
    
def train_moco_landmark(cfg: CFG):
    device = get_device()
    seed_everything(cfg.seed)
    
    # 1. Paths
    npy_root = Path(cfg.npy_root)
    all_paths = sorted(list(npy_root.rglob("*.npy")))
    if not all_paths:
        print(f"No .npy files found in {cfg.npy_root}")
        return

    random.shuffle(all_paths)
    n_val = int(len(all_paths) * cfg.val_ratio)
    val_paths = all_paths[:n_val]
    train_paths = all_paths[n_val:]
    print(f"Train: {len(train_paths)}, Val: {len(val_paths)}")

    # 2. Dataset & Loader
    aug_train = LandmarkAugmentor(cfg, is_train=True)
    aug_val = LandmarkAugmentor(cfg, is_train=False)

    ds_train = LandmarkMoCoDataset(cfg, train_paths, aug_train, aug_train)
    ds_val = LandmarkMoCoDataset(cfg, val_paths, aug_val, aug_val) 

    dl_train = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True, 
                          num_workers=cfg.num_workers, drop_last=True, persistent_workers=True, pin_memory=True, prefetch_factor=3)
    # Val batch size는 Drop last 안 해도 되지만, 안정성을 위해 설정
    dl_val = DataLoader(ds_val, batch_size=cfg.batch_size, shuffle=False, 
                        num_workers=cfg.num_workers, drop_last=True, persistent_workers=True, pin_memory=True)

    # 3. Model
    model = MoCoLandmark(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)   

    scaler = torch.cuda.amp.GradScaler() if device == "cuda" else None
    
    out_dir = Path(cfg.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Starting MoCo training... (Inner Lip Weight: {cfg.inner_lip_weight}x)")
    
    # [NEW] Best Model 추적용 변수
    best_val_loss = float('inf')

    for epoch in range(1, cfg.epochs + 1):
        # --- Train Loop ---
        model.train()
        train_loss_sum = 0
        train_count = 0
        
        pbar = tqdm(dl_train, desc=f"Ep {epoch} [Train]", leave=False)
        for q, k in pbar:
            q, k = q.to(device), k.to(device)
            # is_eval=False (기본값): 학습 모드 (Queue 업데이트 함)
            loss = model(q, k, is_eval=False)
            
            optimizer.zero_grad()
            
            if scaler:
                with torch.cuda.amp.autocast():
                    loss = model(q, k, is_eval=False)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = model(q, k, is_eval=False)
                loss.backward()
                optimizer.step()
            
            train_loss_sum += loss.item()
            train_count += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            
        avg_train_loss = train_loss_sum / train_count

        # --- [NEW] Validation Loop (Loss Calculation) ---
        model.eval()
        val_loss_sum = 0
        val_count = 0
        
        with torch.no_grad():
            for q, k in dl_val:
                q, k = q.to(device), k.to(device)
                # is_eval=True: 검증 모드 (Queue/Momentum 업데이트 안 함 -> 중요!)
                loss = model(q, k, is_eval=True)
                val_loss_sum += loss.item()
                val_count += 1
        
        # 데이터가 너무 적어서 val_count가 0일 경우 방지
        avg_val_loss = val_loss_sum / val_count if val_count > 0 else float('inf')

        print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # --- [NEW] Save Best Model ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), out_dir / "moco_landmark_best.pt")
            print(f"  >>> New Best Model Saved! (Val Loss: {best_val_loss:.6f})")

        # Eval & Viz
        # ... (이전 코드 동일) ...

        # Eval & Viz
        if epoch % cfg.eval_interval == 0 or epoch == cfg.epochs:
            print(f" >> Running Full Visualization on Epoch {epoch} (All Data)...")
            model.eval()
            
            # 1. 전체 데이터셋 로더 생성
            aug_viz = LandmarkAugmentor(cfg, is_train=False)
            ds_viz = LandmarkMoCoDataset(cfg, all_paths, aug_viz, aug_viz) 
            dl_viz = DataLoader(ds_viz, batch_size=cfg.batch_size, shuffle=False, 
                                num_workers=cfg.num_workers, drop_last=False, pin_memory=True)

            # 2. 전체 데이터 Feature 추출
            feats = []
            with torch.no_grad():
                for q, _ in tqdm(dl_viz, desc=f"Ep {epoch} Viz", leave=False):
                    q = q.to(device)
                    z = model.encode(q)
                    feats.append(z.cpu().numpy())
            
            if len(feats) > 0:
                X_all = np.concatenate(feats, axis=0)
                
                # 3. 차원 축소 (PCA -> UMAP)
                from sklearn.decomposition import PCA
                pca = PCA(n_components=min(50, X_all.shape[1]), random_state=cfg.seed)
                Xp = pca.fit_transform(X_all)

                Xu = Xp
                if umap is not None:
                    reducer = umap.UMAP(n_neighbors=cfg.umap_neighbors, min_dist=cfg.umap_min_dist, 
                                      n_components=10, metric="cosine", random_state=cfg.seed)
                    Xu = reducer.fit_transform(Xp)
                
                # 4. 클러스터링 (HDBSCAN)
                labels = np.full(len(X_all), -1)
                if hdbscan is not None:
                    clusterer = hdbscan.HDBSCAN(
                        min_cluster_size=cfg.hdb_min_cluster_size, 
                        min_samples=cfg.hdb_min_samples, 
                        cluster_selection_epsilon=CFG.cluster_selection_epsilon,  # 떡짐 방지 위해 0.05로 하향 추천
                        metric="euclidean", 
                        cluster_selection_method=CFG.cluster_selection_method  # 떡짐 방지 위해 leaf 추천
                    )
                    labels = clusterer.fit_predict(Xu)

                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                print(f" -> Ep {epoch} Result: {n_clusters} clusters found.")

                # 5. 시각화 저장
                if umap is not None:
                    # 시각화용 2D UMAP
                    reducer2 = umap.UMAP(n_neighbors=50, min_dist=0.1, n_components=2, metric="cosine", random_state=cfg.seed)
                    emb2 = reducer2.fit_transform(Xp)
                    
                    # (A) 기본 클러스터 맵 그리기
                    plt.figure(figsize=(12, 10))
                    noise_mask = (labels == -1)
                    plt.scatter(emb2[noise_mask, 0], emb2[noise_mask, 1], c='lightgray', s=1, alpha=0.1, label='Noise')
                    if np.any(~noise_mask):
                        plt.scatter(emb2[~noise_mask, 0], emb2[~noise_mask, 1], c=labels[~noise_mask], cmap='tab20', s=2, alpha=0.6)
                    plt.title(f"Ep {epoch} (All Data) | Clusters={n_clusters}")
                    plt.savefig(out_dir / f"viz_epoch_{epoch:03d}_all_data.png")
                    plt.close()

                    # ==========================================================
                    # [추가됨] 발음 분포(Heatmap) 분석 시각화
                    # ==========================================================
                    print("   -> Generating Feature Heatmaps...")
                    
                    # 데이터 캐시에서 원본 랜드마크 가져오기 (N, 81)
                    raw_data = ds_viz.data_cache  
                    
                    # 1. Teeth Score (80번 인덱스)
                    t_vals = raw_data[:, 80]
                    
                    # 2. 좌표 계산 (앞 80개 -> 40개 좌표)
                    coords = raw_data[:, :80].reshape(-1, 40, 2)
                    
                    # 3. 입 벌림 정도 (Y축 표준편차) -> /a/ 발음 판별
                    y_stds = coords[:, :, 1].std(axis=1)
                    
                    # 4. 입술 가로 길이 (X축 표준편차) -> /i/ vs /u/ 판별
                    x_stds = coords[:, :, 0].std(axis=1)

                    def save_heatmap(values, title, fname, cmap):
                        plt.figure(figsize=(12, 10))
                        # 값이 클수록 진한 색
                        sc = plt.scatter(emb2[:, 0], emb2[:, 1], c=values, cmap=cmap, s=2, alpha=0.6)
                        plt.colorbar(sc, label=title)
                        plt.title(f"Ep {epoch} | {title}")
                        plt.savefig(out_dir / fname)
                        plt.close()

                    # 3장 저장
                    save_heatmap(t_vals, "Teeth Score (Red=High)", f"dist_teeth_ep{epoch:03d}.png", 'coolwarm')
                    save_heatmap(y_stds, "Mouth Opening Y-std (Yellow=Open)", f"dist_opening_ep{epoch:03d}.png", 'inferno')
                    save_heatmap(x_stds, "Mouth Width X-std (Yellow=Wide)", f"dist_width_ep{epoch:03d}.png", 'plasma')
                    # ==========================================================

            # 메모리 정리
            del ds_viz, dl_viz, X_all, Xu, feats
            gc.collect()

            
    # 마지막 모델 저장
    torch.save(model.state_dict(), out_dir / "moco_landmark_final.pt")
    print(f"Training Complete. Best Val Loss: {best_val_loss:.6f}")

    # ============================================================
    # [NEW] Run Final Inference on ALL Data
    # ============================================================
    
    # 1. Best Model 로드 (성능이 가장 좋았던 시점의 가중치 사용)
    best_model_path = out_dir / "moco_landmark_best.pt"
    if best_model_path.exists():
        print("Loading best model for full inference...")
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint)
    else:
        print("Best model not found, using final model...")

    # 2. 전체 데이터에 대해 수행
    run_full_inference(cfg, all_paths, model, device)


if __name__ == "__main__":
    cfg = CFG()
    train_moco_landmark(cfg)
    save_cluster_images(cfg)