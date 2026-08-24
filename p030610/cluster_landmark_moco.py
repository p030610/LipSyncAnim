import os
import random
import re
import gc
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Dict, Optional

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
    npy_root: str = "landmarks"
    img_root: str = "image_landmarks" # 이미지 경로 확인 필수
    out_root: str = "contrastive_pair"

    # Model (MLP Settings)
    input_dim: int = 81
    hidden_dim: int = 256
    emb_dim: int = 128
    proj_dim: int = 128

    # Train (MoCo)
    epochs: int = 300
    batch_size: int = 256
    num_workers: int = 16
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
    hdb_min_samples: int = 1
    
    # Eval
    eval_interval: int = 10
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
    inner_lip_weight: float = 5.0
    #320line
    inner_lip_indices: List[int] = field(default_factory=lambda: [
        9, 10, 11, 1, 29, 28, 27,  # 상순
        14, 18, 13, 2, 31, 36, 32  # 하순
    ]) 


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
    # 1. npy 경로: data/processed/landmarks/clip1/frame.npy
    # 2. img 경로: data/processed/image_landmarks/clip1/frame.jpg
    # 경로 치환 방식 (String Replacement) - 가장 확실함
    npy_str = str(npy_path)
    
    # 1) landmarks -> image_landmarks 로 변경
    # 2) .npy -> .jpg (혹은 다른 확장자) 로 변경
    
    # 먼저 확장자 떼기
    base_path = os.path.splitext(npy_str)[0] # .../frame
    
    # landmarks 폴더를 image_landmarks로 치환
    # (주의: 경로 구조에 따라 'landmarks'란 단어가 여러 번 나오면 꼬일 수 있음. 
    #  보통은 replace("landmarks", "image_landmarks")로 충분)
    img_base = base_path.replace(CFG.npy_root, CFG.img_root)
    
    # 확장자 붙여서 존재 확인
    for ext in IMG_EXTS:
        cand = img_base + ext
        if os.path.exists(cand):
            return cand
            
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
        final_vec = np.concatenate([x_flat, [score * 36.0]])
        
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

    def forward(self, im_q, im_k):
        feat_q = self.encoder_q(im_q)
        proj_q = self.proj_q(feat_q)
        q = F.normalize(proj_q, dim=1)

        with torch.no_grad():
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
                          num_workers=cfg.num_workers, drop_last=True, persistent_workers=True)
    dl_val = DataLoader(ds_val, batch_size=cfg.batch_size, shuffle=False, 
                        num_workers=cfg.num_workers)

    # 3. Model
    model = MoCoLandmark(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    
    out_dir = Path(cfg.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Starting MoCo training... (Inner Lip Weight: {cfg.inner_lip_weight}x)")
    
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0
        count = 0
        
        pbar = tqdm(dl_train, desc=f"Ep {epoch}", leave=False)
        for q, k in pbar:
            q, k = q.to(device), k.to(device)
            loss = model(q, k)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            count += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            
        avg_loss = epoch_loss / count
        print(f"Epoch {epoch:03d} | Loss: {avg_loss:.6f}")
        
        # 5. Eval & Viz
        if epoch % cfg.eval_interval == 0 or epoch == cfg.epochs:
            model.eval()
            feats = []
            with torch.no_grad():
                for q, _ in dl_val:
                    q = q.to(device)
                    z = model.encode(q)
                    feats.append(z.cpu().numpy())
            
            if len(feats) == 0:
                continue
                
            X = np.concatenate(feats, axis=0)

            # Stable Set Filtering
            stable_mask = np.zeros(len(ds_val), dtype=bool)
            for clip_id, s in ds_val.stable_set.items():
                for idx in s:
                    if 0 <= idx < len(stable_mask): stable_mask[idx] = True
            
            # If not enough stable samples, use all
            stable_idxs = np.where(stable_mask)[0]
            if len(stable_idxs) < 200:
                X_use = X
                stable_idxs = np.arange(len(X))
            else:
                X_use = X[stable_mask]

            # PCA
            from sklearn.decomposition import PCA
            Xp = PCA(n_components=min(50, X_use.shape[1]), random_state=cfg.seed).fit_transform(X_use)

            # UMAP
            if umap is not None:
                reducer = umap.UMAP(n_neighbors=cfg.umap_neighbors, min_dist=cfg.umap_min_dist, 
                                  n_components=10, metric="cosine", random_state=cfg.seed)
                Xu = reducer.fit_transform(Xp)
            else:
                Xu = Xp

            # HDBSCAN & Clustering
            if hdbscan is not None:
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=cfg.hdb_min_cluster_size, 
                    min_samples=1,                             # [핵심 1] 5 -> 1 (밀도가 낮아도 클러스터로 인정)
                    cluster_selection_epsilon=0.25,             # [핵심 2] 0.5 거리 내의 점은 같은 클러스터로 병합 (노이즈 감소 효과 큼)
                    metric="euclidean", 
                    cluster_selection_method="eom"             # [핵심 3] 'leaf' -> 'eom' (Excess of Mass, 더 큰 덩어리를 선호함)
                )
                labels = clusterer.fit_predict(Xu)
                
                # ---- [수정됨] Image Generation Loop with Scores ----
                cluster_dir = out_dir / f"clusters_epoch_{epoch:03d}"
                cluster_dir.mkdir(parents=True, exist_ok=True)

                # Label -> Dataset Indices Mapping
                label_to_dsidx = {}
                for i, lab in enumerate(labels):
                    if lab == -1: continue
                    ds_idx = int(stable_idxs[i])
                    label_to_dsidx.setdefault(int(lab), []).append(ds_idx)

                clusters_sorted = sorted(label_to_dsidx.items(), key=lambda kv: len(kv[1]), reverse=True)
                
                print(f" -> Exporting {len(clusters_sorted)} cluster galleries with Scores...")

                for lab, ds_indices in clusters_sorted:
                    if len(ds_indices) > 60:
                        ds_indices = random.sample(ds_indices, 60)
                    
                    # Create cluster folder
                    cdir = cluster_dir / f"cluster_{lab:03d}"
                    cdir.mkdir(parents=True, exist_ok=True)
                    
                    montage_data = [] # (path, score) 저장용 리스트

                    for j, ds_idx in enumerate(ds_indices):
                        npy_p = ds_val.path_cache[ds_idx]
                        img_p = npy_to_img_path(cfg, npy_p)
                        
                        # Score 가져오기 (마지막 차원)
                        raw_vec = ds_val.data_cache[ds_idx]
                        score = raw_vec[-1]
                        
                        if img_p:
                            # 개별 파일 복사 (디버깅용)
                            out_p = cdir / f"{j:03d}_S{score:.2f}_{Path(img_p).name}"
                            try:
                                copyfile(img_p, out_p)
                            except: pass
                            
                            # 몽타주용 데이터 추가
                            montage_data.append((img_p, float(score)))
                    
                    # Score가 표시된 몽타주 저장 함수 호출
                    save_annotated_montage(montage_data, str(cdir / f"montage_cluster_{lab:03d}.png"))

                # Noise saving (-1 label)
                noise_dsidx = [int(stable_idxs[i]) for i, lab in enumerate(labels) if lab == -1]
                if len(noise_dsidx) > 100: noise_dsidx = random.sample(noise_dsidx, 100)
                
                noise_data = []
                for ds_idx in noise_dsidx:
                    img_p = npy_to_img_path(cfg, ds_val.path_cache[ds_idx])
                    raw_vec = ds_val.data_cache[ds_idx]
                    score = raw_vec[-1]
                    if img_p: 
                        noise_data.append((img_p, float(score)))
                
                if noise_data:
                    noise_dir = cluster_dir / "noise_-1"
                    noise_dir.mkdir(parents=True, exist_ok=True)
                    save_annotated_montage(noise_data, str(noise_dir / "montage_noise.png"))

                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                
                # labels == -1 인 것이 노이즈입니다.
                n_noise = np.sum(labels == -1) 
                total_samples = len(labels)
                noise_ratio = float(n_noise / total_samples)
                
                # 출력 포맷 변경: noise_count 추가
                print(f" -> Eval: clusters={n_clusters}, "
                      f"noise_count={n_noise}/{total_samples}, "
                      f"noise_ratio={noise_ratio:.3f}")
                
                # UMAP Visualization Plot
                if umap is not None:
                    reducer2 = umap.UMAP(n_neighbors=50, min_dist=0.1, n_components=2, metric="cosine", random_state=cfg.seed)
                    emb2 = reducer2.fit_transform(Xp)
                    plt.figure(figsize=(12, 10))
                    # Noise 먼저 회색으로 그리기
                    noise_mask = (labels == -1)
                    plt.scatter(emb2[noise_mask, 0], emb2[noise_mask, 1], c='lightgray', s=3, alpha=0.3, label='Noise')
                    # Cluster 데이터 그리기
                    plt.scatter(emb2[~noise_mask, 0], emb2[~noise_mask, 1], c=labels[~noise_mask], cmap='tab20', s=5, alpha=0.7)
                    plt.title(f"Ep {epoch} | Clusters={n_clusters}")
                    plt.colorbar()
                    plt.savefig(out_dir / f"viz_epoch_{epoch:03d}.png")
                    plt.close()

    torch.save(model.state_dict(), out_dir / "moco_landmark_final.pt")
    print("Training Complete.")

if __name__ == "__main__":
    cfg = CFG()
    train_moco_landmark(cfg)