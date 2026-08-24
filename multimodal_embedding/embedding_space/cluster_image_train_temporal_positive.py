import os
import random
import shutil
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from torchvision.models import resnet18, resnet50
from torchvision.models import ResNet18_Weights, ResNet50_Weights

from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import matplotlib.pyplot as plt

import csv

try:
    import umap
except Exception:
    umap = None

try:
    import hdbscan
except Exception:
    hdbscan = None


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ============================================================
# Config
# ============================================================
@dataclass
class CFG:
    # Data
    img_root: str = "data/processed/Image"  # ROI image root (rectangular OK)
    out_root: str = "data/processed/moco_mouth_out"

    # Model
    backbone: str = "resnet18"   # "resnet18" or "resnet50"
    emb_dim: int = 768
    proj_dim: int = 2048

    # Input preprocess
    size: int = 112
    pad_value: int = 0
    use_grayscale: bool = True

    # Train (MoCo)
    epochs: int = 50
    batch_size: int = 128
    num_workers: int = 4
    lr: float = 3e-4
    wd: float = 1e-4
    temperature: float = 0.2
    moco_m: float = 0.999
    queue_size: int = 4096
    seed: int = 42
    use_debiased: bool = True
    tau_plus: float = 0.1   # false negative rate 추정치 (0.05~0.2 추천)
    dcl_eps: float = 1e-6   # numerical stability

    # Temporal positive (NEW)
    use_temporal_positive: bool = True   # ✅ 켜기
    max_gap: int = 3                     # ✅ 네가 말한 3프레임
    temporal_prob: float = 1.0           # 1.0이면 가능한 경우 항상 temporal로

    # Extract / Viz
    pca_dim: int = 100
    umap_neighbors: int = 30
    umap_min_dist: float = 0.05
    use_cosine: bool = True
    cluster_method: str = "hdbscan"      # "hdbscan" or "kmeans"
    kmeans_k: int = 15
    per_cluster: int = 30
    viz_max_points: int = 8000

    # Eval during training
    eval_interval: int = 5
    val_ratio: float = 0.05
    val_subset_size: int = 2000

    # HDBSCAN params (tuned for val_subset=2000)
    hdb_min_cluster_size: int = 80
    hdb_min_samples: int = 10

    neighbor_search_window: int = 10
    fallback_same_clip_prob: float = 0.3
    log_temporal_stats_every: int = 200


# ============================================================
# Device / Seed
# ============================================================
def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Utils
# ============================================================
def list_images(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])


def parse_clip_and_frame(img_path: Path, img_root: Path) -> Tuple[str, Optional[int]]:
    """
    ✅ temporal positive를 위해 (clip_id, frame_idx)를 파싱한다.

    기본 규칙:
      - clip_id: IMG_ROOT 기준 상대경로의 parent 폴더 (예: P3_4 같은 폴더)
      - frame_idx: 파일명에서 '가장 마지막 숫자 그룹'을 frame으로 사용
        예) "vocals_01_frame000123.jpg" -> 123
            "000123.jpg" -> 123
            "P3_4_15.jpg" -> 15

    frame_idx 파싱 실패하면 None 반환 -> temporal positive 못 쓰고 fallback됨.
    """
    # rel = img_path.relative_to(img_root)
    # # clip_id = str(rel.parent)  # 폴더 단위 클립 묶기(가장 안전)
    # clip_id = img_path.split("_")[0]+"_"+img_path.split("_")[1].split("_")[0]


    stem = img_path.stem  # "P1_42_f84"
    clip_part, frame_part = stem.rsplit("_f", 1)

    clip_id = clip_part          # "P1_42"
    frame_idx = int(frame_part)  # 84
    return clip_id, frame_idx


# ============================================================
# Letterbox (aspect-preserving) to square
# ============================================================
def letterbox_square(img: Image.Image, size: int, pad_value: int = 0) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")

    w, h = img.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (size, size), (pad_value, pad_value, pad_value))

    scale = min(size / w, size / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    img_resized = img.resize((nw, nh), resample=Image.BILINEAR)

    canvas = Image.new("RGB", (size, size), (pad_value, pad_value, pad_value))
    left = (size - nw) // 2
    top = (size - nh) // 2
    canvas.paste(img_resized, (left, top))
    return canvas


class LetterboxSquare:
    def __init__(self, size: int, pad_value: int = 0):
        self.size = size
        self.pad_value = pad_value

    def __call__(self, img: Image.Image) -> Image.Image:
        return letterbox_square(img, self.size, self.pad_value)


# ============================================================
# Build transforms
# ============================================================
def build_transforms(cfg: CFG):
    if cfg.backbone == "resnet18":
        weights = ResNet18_Weights.DEFAULT
    else:
        weights = ResNet50_Weights.DEFAULT
    mean, std = weights.transforms().mean, weights.transforms().std

    base = [LetterboxSquare(cfg.size, cfg.pad_value)]
    if cfg.use_grayscale:
        base += [transforms.Grayscale(num_output_channels=3)]

    #Augmentation
    aug = transforms.Compose([
        *base,
        transforms.RandomResizedCrop(cfg.size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.05),
        
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    aug_k = transforms.Compose([
        *base,
        transforms.RandomResizedCrop(cfg.size, scale=(0.95, 1.0), ratio=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    plain = transforms.Compose([
        *base,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return aug, aug_k, plain


# ============================================================
# Backbone
# ============================================================
def build_backbone(cfg: CFG) -> Tuple[nn.Module, int]:
    if cfg.backbone == "resnet18":
        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        feat_dim = 512
    elif cfg.backbone == "resnet50":
        net = resnet50(weights=ResNet50_Weights.DEFAULT)
        feat_dim = 2048
    else:
        raise ValueError("backbone must be resnet18 or resnet50")

    net.fc = nn.Identity()
    return net, feat_dim


# ============================================================
# Projection head
# ============================================================
class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=True),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# MoCo (with Debiased Contrastive Loss)
# ============================================================
class MoCo(nn.Module):
    def __init__(self, cfg: CFG, feat_dim: int):
        super().__init__()
        self.cfg = cfg

        self.encoder_q, _ = build_backbone(cfg)
        self.encoder_k, _ = build_backbone(cfg)

        self.head_q = MLPHead(feat_dim, cfg.proj_dim, cfg.emb_dim)
        self.head_k = MLPHead(feat_dim, cfg.proj_dim, cfg.emb_dim)

        # freeze key encoder
        for pq, pk in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            pk.data.copy_(pq.data)
            pk.requires_grad = False
        for pq, pk in zip(self.head_q.parameters(), self.head_k.parameters()):
            pk.data.copy_(pq.data)
            pk.requires_grad = False

        self.register_buffer("queue", torch.randn(cfg.emb_dim, cfg.queue_size))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        m = self.cfg.moco_m
        for pq, pk in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            pk.data = pk.data * m + pq.data * (1.0 - m)
        for pq, pk in zip(self.head_q.parameters(), self.head_k.parameters()):
            pk.data = pk.data * m + pq.data * (1.0 - m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor):
        keys = keys.detach()
        bs = keys.shape[0]
        K = self.cfg.queue_size
        ptr = int(self.queue_ptr.item())

        end = ptr + bs
        if end <= K:
            self.queue[:, ptr:end] = keys.T
        else:
            first = K - ptr
            self.queue[:, ptr:K] = keys[:first].T
            rest = bs - first
            self.queue[:, 0:rest] = keys[first:].T

        self.queue_ptr[0] = (ptr + bs) % K

    def forward(self, im_q: torch.Tensor, im_k: torch.Tensor):
        """
        Returns:
          loss (torch.Tensor): scalar
          stats (dict): optional debug stats
        """
        T = self.cfg.temperature

        # ----- query -----
        q = self.head_q(self.encoder_q(im_q))
        q = F.normalize(q, dim=1)  # (B, D)

        # ----- key (momentum encoder) -----
        with torch.no_grad():
            self._momentum_update_key_encoder()
            k = self.head_k(self.encoder_k(im_k))
            k = F.normalize(k, dim=1)  # (B, D)

        # similarities
        # pos: (B,)
        s_pos = torch.einsum("bd,bd->b", q, k)
        # neg: (B, K)
        s_neg = torch.einsum("bd,dk->bk", q, self.queue.clone())

        if not getattr(self.cfg, "use_debiased", True):
            # ---- vanilla InfoNCE (as CE on logits) ----
            logits = torch.cat([s_pos.unsqueeze(1), s_neg], dim=1) / T
            labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
            loss = F.cross_entropy(logits, labels)
            stats = {"mode": "infonce"}
        else:
            # ---- Debiased Contrastive Learning (DCL) ----
            tau_plus = float(getattr(self.cfg, "tau_plus", 0.1))
            eps = float(getattr(self.cfg, "dcl_eps", 1e-6))

            # exp(sim/T)
            pos_exp = torch.exp(s_pos / T)                 # (B,)
            neg_exp = torch.exp(s_neg / T)                 # (B, K)
            neg_mean = neg_exp.mean(dim=1)                 # (B,)

            # debiased negative term: max( E[neg] - tau_plus * pos, eps )
            # (논문 형태에 맞춰 mean 기반으로 처리)
            debiased_neg = torch.clamp(neg_mean - tau_plus * pos_exp, min=eps)  # (B,)

            loss = -torch.log(pos_exp / (pos_exp + debiased_neg))
            loss = loss.mean()

            stats = {
                "mode": "dcl",
                "tau_plus": tau_plus,
                "pos_sim_mean": float(s_pos.mean().detach().cpu()),
                "neg_sim_mean": float(s_neg.mean().detach().cpu()),
            }

        # update queue with current keys
        with torch.no_grad():
            self._dequeue_and_enqueue(k)

        return loss, stats

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.head_q(self.encoder_q(x))
        z = F.normalize(z, dim=1)
        return z


# ============================================================
# Dataset (Temporal Positive + Fallback)
# ============================================================
class MouthRoiMoCoTemporalDataset(Dataset):
    """
    ✅ q: idx 이미지에서 aug_q
    ✅ k: (가능하면) 같은 clip 내에서 frame gap<=max_gap인 이웃 프레임을 골라 aug_k
       없다면 fallback -> 같은 이미지에서 aug_k
    """
    def __init__(self, cfg: CFG, img_root: Path, paths: List[Path], tfm_q, tfm_k):
        self.cfg = cfg
        self.img_root = img_root
        self.paths = paths
        self.tfm_q = tfm_q
        self.tfm_k = tfm_k

        # Build clip -> sorted frames index
        # clip_map[clip_id] = list of (frame_idx, path)
        self.clip_map: Dict[str, List[Tuple[int, Path]]] = {}
        self.meta: List[Tuple[str, Optional[int]]] = []

        for p in self.paths:
            clip_id, frame_idx = parse_clip_and_frame(p, img_root)
            self.meta.append((clip_id, frame_idx))
            if frame_idx is None:
                continue
            self.clip_map.setdefault(clip_id, []).append((frame_idx, p))

        for clip_id in self.clip_map:
            self.clip_map[clip_id].sort(key=lambda x: x[0])

        # For fast lookup: clip_id -> frames array, paths array
        self.clip_frames: Dict[str, np.ndarray] = {}
        self.clip_paths: Dict[str, List[Path]] = {}
        for clip_id, lst in self.clip_map.items():
            self.clip_frames[clip_id] = np.array([x[0] for x in lst], dtype=np.int32)
            self.clip_paths[clip_id] = [x[1] for x in lst]
        
        self.temporal_used = 0
        self.temporal_total = 0
        self.fallback_same_clip_used = 0

    def __len__(self):
        return len(self.paths)

    def _pick_temporal_neighbor(self, clip_id: str, frame_idx: int) -> Optional[Path]:
        frames = self.clip_frames.get(clip_id, None)
        if frames is None or frames.size <= 1:
            return None

        pos = int(np.searchsorted(frames, frame_idx))
        w = self.cfg.neighbor_search_window

        # 후보 탐색 (중복 없이)
        cand_js = []
        for j in range(max(0, pos - w), min(len(frames), pos + w + 1)):
            gap = abs(int(frames[j]) - frame_idx)
            if 0 < gap <= self.cfg.max_gap:
                cand_js.append(j)

        if not cand_js:
            return None

        # gap이 가장 작은 후보들만 남기고 랜덤 선택
        gaps = [abs(int(frames[j]) - frame_idx) for j in cand_js]
        min_gap = min(gaps)
        best = [j for j, g in zip(cand_js, gaps) if g == min_gap]

        j = random.choice(best)
        return self.clip_paths[clip_id][j]

    def __getitem__(self, idx):
        p_q = self.paths[idx]
        clip_id, frame_idx = self.meta[idx]

        with Image.open(p_q) as img_q:
            xq = self.tfm_q(img_q)

        # default fallback: same image
        p_k = p_q

        self.temporal_total += 1

        if self.cfg.use_temporal_positive and frame_idx is not None:
            if random.random() < self.cfg.temporal_prob:
                nb = self._pick_temporal_neighbor(clip_id, frame_idx)
                if nb is not None:
                    p_k = nb
                    self.temporal_used += 1
                else:
                    # gap<=3 이웃이 없으면: 같은 clip에서 랜덤 프레임을 약한 positive로 (옵션)
                    if random.random() < self.cfg.fallback_same_clip_prob and clip_id in self.clip_paths:
                        candidates = self.clip_paths[clip_id]
                        if len(candidates) > 1:
                            p_k = random.choice(candidates)
                            if p_k != p_q:
                                self.fallback_same_clip_used += 1

        with Image.open(p_k) as img_k:
            xk = self.tfm_k(img_k)
        return xq, xk


class MouthRoiPlainDataset(Dataset):
    def __init__(self, paths: List[Path], tfm):
        self.paths = paths
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        with Image.open(p) as img:
            x = self.tfm(img)
        return x, str(p)


# ============================================================
# Train/Val split helpers
# ============================================================
def split_train_val(paths: List[Path], seed: int, val_ratio: float) -> Tuple[List[Path], List[Path]]:
    rng = np.random.RandomState(seed)
    idx = np.arange(len(paths))
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * val_ratio))
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]
    train_paths = [paths[i] for i in tr_idx]
    val_paths   = [paths[i] for i in val_idx]
    return train_paths, val_paths


def pick_fixed_subset(paths: List[Path], seed: int, k: int) -> List[Path]:
    if len(paths) <= k:
        return paths
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(paths), size=k, replace=False)
    return [paths[i] for i in idx]


# ============================================================
# Eval helpers
# ============================================================
@torch.no_grad()
def extract_subset_embeddings(model: MoCo,
                             device: str,
                             paths: List[Path],
                             tfm_plain,
                             batch_size: int,
                             num_workers: int) -> np.ndarray:
    ds = MouthRoiPlainDataset(paths, tfm_plain)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=(device == "cuda"))
    model.eval()

    X = np.zeros((len(paths), model.cfg.emb_dim), dtype=np.float32)
    idx0 = 0
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        z = model.encode(x).cpu().numpy().astype(np.float32)
        bs = z.shape[0]
        X[idx0:idx0+bs] = z
        idx0 += bs
    return X


def compute_cluster_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    N = len(labels)
    noise_ratio = float((labels == -1).sum()) / max(1, N)

    cluster_ids = [c for c in sorted(set(labels.tolist())) if c != -1]
    num_clusters = len(cluster_ids)

    intra_vals = []
    centroids = []
    for c in cluster_ids:
        idx = np.where(labels == c)[0]
        if len(idx) < 2:
            continue
        Xi = X[idx]
        D = pairwise_distances(Xi, metric="cosine")
        mean_intra = (D.sum() - np.trace(D)) / (len(idx) * (len(idx) - 1))
        intra_vals.append(mean_intra)
        centroids.append(Xi.mean(axis=0))

    intra_mean_dist = float(np.mean(intra_vals)) if intra_vals else float("nan")

    inter_centroid_mean_dist = float("nan")
    if len(centroids) >= 2:
        C = np.stack(centroids, axis=0)
        Dc = pairwise_distances(C, metric="cosine")
        inter_centroid_mean_dist = float((Dc.sum() - np.trace(Dc)) / (len(C) * (len(C) - 1)))

    return {
        "num_clusters": int(num_clusters),
        "noise_ratio": float(noise_ratio),
        "intra_mean_dist": intra_mean_dist,
        "inter_centroid_mean_dist": inter_centroid_mean_dist,
    }


def append_metrics_csv(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            w.writeheader()
        w.writerow(row)


# ============================================================
# Training
# ============================================================
def train_moco(cfg: CFG, device: str) -> Path:
    out_root = Path(cfg.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    seed_everything(cfg.seed)

    img_root = Path(cfg.img_root)
    all_paths = list_images(img_root)
    if not all_paths:
        raise RuntimeError(f"No images found in {cfg.img_root}")

    train_paths, val_paths = split_train_val(all_paths, cfg.seed, cfg.val_ratio)
    val_subset_paths = pick_fixed_subset(val_paths, seed=cfg.seed + 123, k=cfg.val_subset_size)

    #Augmentation
    tfm_q, tfm_k, tfm_plain = build_transforms(cfg)

    # ===== DEBUG: temporal pairs =====
    if cfg.num_workers != 0:
        print("[DEBUG] For temporal pair printing, set cfg.num_workers = 0 temporarily.")
    # (추천) 디버그때만 강제로 0
    dbg_ds = MouthRoiMoCoTemporalDataset(cfg, img_root, train_paths, tfm_q, tfm_k)
    for i in range(30):
        idx = random.randrange(len(dbg_ds.paths))
        p_q = dbg_ds.paths[idx]
        clip_id, fq = dbg_ds.meta[idx]
        if fq is None:
            continue
        p_k = dbg_ds._pick_temporal_neighbor(clip_id, fq)
        print("Q:", p_q.name, "clip:", clip_id, "f:", fq)
        if p_k is None:
            print("  -> no temporal neighbor within gap")
        else:
            _, fk = parse_clip_and_frame(p_k, img_root)
            print("  -> K:", p_k.name, "f:", fk, "gap:", abs(fk - fq))
    print("===== DEBUG END =====")

    # ✅ Temporal dataset 사용
    ds_train = MouthRoiMoCoTemporalDataset(cfg, img_root, train_paths, tfm_q, tfm_k)
    dl_train = DataLoader(
        ds_train,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )

    _, feat_dim = build_backbone(cfg)
    model = MoCo(cfg, feat_dim=feat_dim).to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.wd
    )

    best_loss = float("inf")
    best_ckpt = out_root / "moco_best.pt"
    metrics_csv = out_root / "val_metrics.csv"

    print(f"[TRAIN] device={device} backbone={cfg.backbone} emb_dim={cfg.emb_dim}")
    print(f"[TRAIN] all={len(all_paths)} train={len(train_paths)} val={len(val_paths)} val_subset={len(val_subset_paths)}")
    print(f"[TRAIN] temporal_positive={cfg.use_temporal_positive} max_gap={cfg.max_gap} temporal_prob={cfg.temporal_prob}")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, n = 0.0, 0

        step = 0

        pbar = tqdm(dl_train, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
        for im_q, im_k in pbar:
            im_q = im_q.to(device, non_blocking=True)
            im_k = im_k.to(device, non_blocking=True)

            loss, stats = model(im_q, im_k)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = im_q.size(0)
            running += float(loss.item()) * bs
            n += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")

            step += 1
            if cfg.use_temporal_positive and (step % cfg.log_temporal_stats_every == 0):
                used = ds_train.temporal_used
                tot  = ds_train.temporal_total
                fb   = ds_train.fallback_same_clip_used
                rate = used / max(1, tot)
                print(f"[TEMP] used={used}/{tot} ({rate*100:.1f}%), fallback_same_clip={fb}")

        epoch_loss = running / max(1, n)
        print(f"[TRAIN] epoch={epoch:03d} train_loss={epoch_loss:.6f}")

        # train-loss best (그대로 유지)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, best_ckpt)
            print(f"[TRAIN] saved best(train_loss) -> {best_ckpt} (loss={best_loss:.6f})")

        # ===== eval every N epochs =====
        if (epoch % cfg.eval_interval) == 0:
            X = extract_subset_embeddings(
                model=model,
                device=device,
                paths=val_subset_paths,
                tfm_plain=tfm_plain,
                batch_size=cfg.batch_size,
                num_workers=cfg.num_workers,
            )

            used = cfg.cluster_method.lower()

            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=cfg.hdb_min_cluster_size,
                min_samples=cfg.hdb_min_samples,
                metric="cosine",
                algorithm="generic",
            )
            labels = clusterer.fit_predict(X.astype(np.float64))

            # ✅ label 단색 디버깅 출력
            uniq, cnt = np.unique(labels, return_counts=True)
            print("[EVAL] label histogram (first 20):", list(zip(uniq.tolist(), cnt.tolist()))[:20])

            m = compute_cluster_metrics(X, labels)
            row = {
                "epoch": epoch,
                "train_loss": float(epoch_loss),
                "cluster_method": used,
                **m,
            }
            append_metrics_csv(metrics_csv, row)

            print(f"[EVAL] epoch={epoch} clusters={row['num_clusters']} noise={row['noise_ratio']:.3f} "
                  f"intra={row['intra_mean_dist']:.4f} interC={row['inter_centroid_mean_dist']:.4f}")

            # UMAP labeled plot (optional)
            if umap is not None:
                reducer = umap.UMAP(
                    n_neighbors=cfg.umap_neighbors,
                    min_dist=cfg.umap_min_dist,
                    metric="cosine",
                    random_state=0,
                )
                Y = reducer.fit_transform(X)
                plt.figure(figsize=(10, 8))
                # NOTE:
                # UMAP is computed from X for visualization only.
                # Colors (labels) come from clustering in original embedding space X.
                plt.scatter(Y[:, 0], Y[:, 1], c=labels, s=4)
                plt.title(f"UMAP val-subset (epoch={epoch}, {used})")
                plt.tight_layout()
                plt.savefig(out_root / f"umap_val_epoch{epoch:03d}.png", dpi=200)
                plt.close()

    return best_ckpt


# ============================================================
# Final embedding extraction + clustering (same as before)
# ============================================================
@torch.no_grad()
def extract_embeddings(cfg: CFG, device: str, ckpt_path: Path) -> Tuple[np.ndarray, List[Path]]:
    out_root = Path(cfg.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    img_root = Path(cfg.img_root)
    img_paths = list_images(img_root)
    if not img_paths:
        raise RuntimeError(f"No images found in {cfg.img_root}")

    _, _, tfm_plain = build_transforms(cfg)
    ds = MouthRoiPlainDataset(img_paths, tfm_plain)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                    num_workers=cfg.num_workers, pin_memory=(device == "cuda"))

    ckpt = torch.load(ckpt_path, map_location="cpu")
    _, feat_dim = build_backbone(cfg)
    model = MoCo(cfg, feat_dim=feat_dim).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    N = len(img_paths)
    X = np.zeros((N, cfg.emb_dim), dtype=np.float32)

    idx0 = 0
    for x, _ in tqdm(dl, desc="Extract embeddings", leave=False):
        x = x.to(device, non_blocking=True)
        z = model.encode(x).cpu().numpy().astype(np.float32)
        bs = z.shape[0]
        X[idx0:idx0+bs] = z
        idx0 += bs

    np.save(out_root / "features_768.npy", X)
    with open(out_root / "paths.txt", "w", encoding="utf-8") as f:
        for p in img_paths:
            f.write(str(p) + "\n")

    print(f"[EXTRACT] saved features_768.npy shape={X.shape}")
    return X, img_paths


def run_viz_and_cluster(cfg: CFG, X: np.ndarray, img_paths: List[Path]):
    out_root = Path(cfg.out_root)


    # 2) Clustering (embedding space X에서 cosine)
    used = cfg.cluster_method.lower()
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=max(cfg.hdb_min_cluster_size, 80),
        min_samples=max(cfg.hdb_min_samples, 20),
        metric="cosine",
        algorithm="generic",
    )
    # labels = clusterer.fit_predict(X64)
    labels = clusterer.fit_predict(X.astype(np.float64))
    np.save(out_root / "labels_hdbscan.npy", labels)
    print(f"[CLUSTER] HDBSCAN clusters={(labels.max()+1) if labels.max()>=0 else 0}, noise={(labels==-1).sum()}")
   
    # 3) UMAP 기반 시각화, 색은 labels로
    if umap is not None:
        reducer = umap.UMAP(
            n_neighbors=cfg.umap_neighbors,
            min_dist=cfg.umap_min_dist,
            metric="cosine",
            random_state=0,
        )

        # (a) 샘플 버전
        if len(X) > cfg.viz_max_points:
            idx = np.random.RandomState(0).choice(len(X), size=cfg.viz_max_points, replace=False)
            Ys = reducer.fit_transform(X[idx])
            np.save(out_root / "umap2d_sampled.npy", Ys)

            plt.figure(figsize=(10, 8))
            plt.scatter(Ys[:, 0], Ys[:, 1], c=labels[idx], s=2)
            plt.title("UMAP sampled (colored by labels from X)")
            plt.tight_layout()
            plt.savefig(out_root / "umap2d_sampled_labeled.png", dpi=200)
            plt.close()

        # (b) 전체 버전
        Y = reducer.fit_transform(X)
        np.save(out_root / "umap2d.npy", Y)

        plt.figure(figsize=(10, 8))
        plt.scatter(Y[:, 0], Y[:, 1], c=labels, s=2)
        plt.title("UMAP all (colored by labels from X)")
        plt.tight_layout()
        plt.savefig(out_root / "umap2d_labeled.png", dpi=200)
        plt.close()

        print("[UMAP] saved umap2d_labeled.png (and sampled version if applicable)")

    # 4) cluster_vis
    vis_dir = out_root / f"cluster_vis_{used}"
    vis_dir.mkdir(parents=True, exist_ok=True)

    for cid in sorted(set(labels.tolist())):
        cdir = vis_dir / (f"cluster_{cid:03d}" if cid >= 0 else "cluster_noise_-1")
        cdir.mkdir(parents=True, exist_ok=True)
        idxs = np.where(labels == cid)[0]
        for idx in idxs[:cfg.per_cluster]:
            src = img_paths[idx]
            dst = cdir / f"{idx:06d}_{src.name}"
            try:
                shutil.copy2(src, dst)
            except Exception:
                pass

    print(f"[VIS] cluster samples saved to: {vis_dir}")


# ============================================================
# Main
# ============================================================
def main():
    cfg = CFG()
    device = get_device()
    print(f"[INFO] device={device}")

    best_ckpt = train_moco(cfg, device)
    X, paths = extract_embeddings(cfg, device, best_ckpt)
    run_viz_and_cluster(cfg, X, paths)

    print(f"\n[DONE] All outputs are under: {cfg.out_root}")


if __name__ == "__main__":
    main()