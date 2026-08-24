import os
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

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

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

from sklearn.metrics import pairwise_distances
import csv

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
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class CFG:
    # Data
    img_root: str = "data/processed/Image"  # ROI image root (rectangular OK)
    out_root: str = "data/processed/moco_mouth_out"

    # Model
    backbone: str = "resnet18"   # "resnet18" or "resnet50"
    emb_dim: int = 768           # final embedding dim you want
    proj_dim: int = 2048         # projection head hidden dim (MoCo v2 uses 2048 often)

    # Input preprocess
    size: int = 112
    pad_value: int = 0
    use_grayscale: bool = True  # True면 색 정보 제거(입모양 중심) -> 클러스터링에 도움될 때 많음

    # Train (MoCo)
    epochs: int = 50
    batch_size: int = 128
    num_workers: int = 4
    lr: float = 3e-4             # AdamW 기본값 (M1에서도 안정적)
    wd: float = 1e-4
    temperature: float = 0.2
    moco_m: float = 0.999        # momentum encoder update rate
    queue_size: int = 4096       # memory bank size (작게 시작 가능)
    seed: int = 42
    amp: bool = False            # MPS에서 AMP는 케이스 따라 불안정할 수 있어 기본 False

    # Extract / Viz
    pca_dim: int = 50
    umap_neighbors: int = 30
    umap_min_dist: float = 0.05
    use_cosine: bool = True      # 임베딩은 보통 cosine이 안정적 -> L2 normalize 후 cosine
    cluster_method: str = "hdbscan"  # "hdbscan" or "kmeans"
    kmeans_k: int = 15
    per_cluster: int = 30        # cluster_vis에 복사할 샘플 수
    viz_max_points: int = 8000   # UMAP scatter가 너무 무거우면 샘플링해서 그림

    # Eval during training
    eval_interval: int = 5         # 매 N epoch마다 평가
    val_ratio: float = 0.05        # train/val split 비율
    val_subset_size: int = 2000    # 평가에 사용할 val 샘플 수(속도용)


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
# Utils: file listing
# ============================================================
def list_images(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])


# ============================================================
# Letterbox (aspect-preserving) to square
# ============================================================
def letterbox_square(img: Image.Image, size: int, pad_value: int = 0) -> Image.Image:
    """Resize keeping aspect ratio, then pad to (size,size). Avoids distortion."""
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
    """Pickle-safe callable for DataLoader multi-workers (no lambda)."""
    def __init__(self, size: int, pad_value: int = 0):
        self.size = size
        self.pad_value = pad_value

    def __call__(self, img: Image.Image) -> Image.Image:
        return letterbox_square(img, self.size, self.pad_value)


# ============================================================
# Dataset for MoCo: returns two augmented views of the same image
# ============================================================
class MouthRoiMoCoDataset(Dataset):
    """
    MoCo/SimCLR style dataset:
      - for each ROI image, create two different augmented views (q and k)
    """
    def __init__(self, paths: List[Path], tfm_q, tfm_k):
        self.paths = paths
        self.tfm_q = tfm_q
        self.tfm_k = tfm_k

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        img = Image.open(p)
        xq = self.tfm_q(img)
        xk = self.tfm_k(img)
        return xq, xk


class MouthRoiPlainDataset(Dataset):
    """For embedding extraction (single view)."""
    def __init__(self, paths: List[Path], tfm):
        self.paths = paths
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        img = Image.open(p)
        x = self.tfm(img)
        return x, str(p)


# ============================================================
# Build augmentations (important!)
# ============================================================
def build_transforms(cfg: CFG):
    """
    입 ROI SSL에서 핵심은 'shape'는 유지하고 nuisance(색/조명/노이즈)는 제거하는 증강.
    - 강한 ColorJitter/Grayscale가 identity/조명 제거에 도움이 됨
    - 너무 과한 crop은 입이 잘릴 수 있으니 scale 범위를 좁게 잡음
    """
    # Use ImageNet stats (backbone is ImageNet-pretrained)
    if cfg.backbone == "resnet18":
        weights = ResNet18_Weights.DEFAULT
    else:
        weights = ResNet50_Weights.DEFAULT
    mean, std = weights.transforms().mean, weights.transforms().std

    base = [
        LetterboxSquare(cfg.size, cfg.pad_value),
    ]

    # (선택) grayscale 강제: 색이 클러스터를 망치면 True가 도움되는 경우 많음
    if cfg.use_grayscale:
        base += [transforms.Grayscale(num_output_channels=3)]

    # Two-view augmentations
    aug = transforms.Compose([
        *base,
        # 약한 crop: 입이 잘리는 걸 막기 위해 scale/ration 범위를 좁게
        transforms.RandomResizedCrop(cfg.size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    # For key view, use similar augmentation (MoCo v2 often uses same family)
    aug_k = transforms.Compose([
        *base,
        transforms.RandomResizedCrop(cfg.size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    # Plain (no random aug) for embedding extraction
    plain = transforms.Compose([
        *base,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return aug, aug_k, plain


# ============================================================
# Build backbone encoder (ImageNet pretrained), output feature vector
# ============================================================
def build_backbone(cfg: CFG) -> Tuple[nn.Module, int]:
    """
    Returns:
      backbone: outputs pooled feature vector (B, C)
      feat_dim: C
    """
    if cfg.backbone == "resnet18":
        weights = ResNet18_Weights.DEFAULT
        net = resnet18(weights=weights)
        feat_dim = 512
    elif cfg.backbone == "resnet50":
        weights = ResNet50_Weights.DEFAULT
        net = resnet50(weights=weights)
        feat_dim = 2048
    else:
        raise ValueError("backbone must be resnet18 or resnet50")

    # Remove classifier
    net.fc = nn.Identity()  # forward -> (B, feat_dim)
    return net, feat_dim


# ============================================================
# Projection head (MoCo v2 uses 2-layer MLP)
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
# MoCo v2 Module
# ============================================================
class MoCo(nn.Module):
    """
    MoCo v2 core:
      - encoder_q, encoder_k
      - momentum update of encoder_k
      - queue (memory bank) for negative keys
    """
    def __init__(self, cfg: CFG, feat_dim: int):
        super().__init__()
        self.cfg = cfg

        # Encoders
        self.encoder_q, _ = build_backbone(cfg)
        self.encoder_k, _ = build_backbone(cfg)

        # Projection heads -> 768-d embedding
        self.head_q = MLPHead(feat_dim, cfg.proj_dim, cfg.emb_dim)
        self.head_k = MLPHead(feat_dim, cfg.proj_dim, cfg.emb_dim)

        # Initialize key encoder weights = query encoder weights
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
        for param_q, param_k in zip(self.head_q.parameters(), self.head_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        # Create the queue (emb_dim, K)
        self.register_buffer("queue", torch.randn(cfg.emb_dim, cfg.queue_size))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """Momentum update: key = m*key + (1-m)*query"""
        m = self.cfg.moco_m
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * m + param_q.data * (1.0 - m)
        for param_q, param_k in zip(self.head_q.parameters(), self.head_k.parameters()):
            param_k.data = param_k.data * m + param_q.data * (1.0 - m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor):
        """
        Enqueue current keys and dequeue old keys.
        keys: (B, emb_dim)
        """
        keys = keys.detach()
        batch_size = keys.shape[0]
        K = self.cfg.queue_size

        ptr = int(self.queue_ptr.item())
        assert K % batch_size == 0 or batch_size <= K, "For simplicity, keep batch_size <= queue_size"

        # If batch_size > remaining space, wrap around
        end = ptr + batch_size
        if end <= K:
            self.queue[:, ptr:end] = keys.T
        else:
            first = K - ptr
            self.queue[:, ptr:K] = keys[:first].T
            rest = batch_size - first
            self.queue[:, 0:rest] = keys[first:].T

        ptr = (ptr + batch_size) % K
        self.queue_ptr[0] = ptr

    def forward(self, im_q: torch.Tensor, im_k: torch.Tensor) -> torch.Tensor:
        """
        Returns InfoNCE logits and labels.
        """
        # Compute query features
        q = self.encoder_q(im_q)      # (B, feat_dim)
        q = self.head_q(q)            # (B, emb_dim)
        q = F.normalize(q, dim=1)     # normalize for cosine similarity

        # Compute key features (no grad)
        with torch.no_grad():
            self._momentum_update_key_encoder()

            k = self.encoder_k(im_k)
            k = self.head_k(k)
            k = F.normalize(k, dim=1)

        # Positive logits: q·k
        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)  # (B,1)

        # Negative logits: q·queue
        l_neg = torch.einsum("nc,ck->nk", [q, self.queue.clone().detach()])  # (B,K)

        # Logits: [pos | neg] / T
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.cfg.temperature

        # Labels: positives are the 0-th
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)

        # Update queue
        with torch.no_grad():
            self._dequeue_and_enqueue(k)

        return logits, labels

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return 768-d normalized embedding for a single-view input."""
        f = self.encoder_q(x)
        z = self.head_q(f)
        z = F.normalize(z, dim=1)
        return z


# ============================================================
# Training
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
    """평가용 val subset을 학습 내내 고정하기 위해 seed 기반으로 샘플링."""
    if len(paths) <= k:
        return paths
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(paths), size=k, replace=False)
    return [paths[i] for i in idx]


@torch.no_grad()
def extract_subset_embeddings(model: "MoCo",
                             device: str,
                             paths: List[Path],
                             tfm_plain,
                             batch_size: int,
                             num_workers: int) -> np.ndarray:
    """val subset 임베딩(768-d) 추출. model.encode() 사용."""
    ds = MouthRoiPlainDataset(paths, tfm_plain)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    model.eval()

    X = np.zeros((len(paths), model.cfg.emb_dim), dtype=np.float32)
    idx0 = 0
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        z = model.encode(x)  # (B,768) already L2-normalized
        z = z.detach().cpu().numpy().astype(np.float32)
        bs = z.shape[0]
        X[idx0:idx0+bs] = z
        idx0 += bs
    return X


def compute_cluster_metrics(Xp: np.ndarray, labels: np.ndarray) -> dict:
    """
    Xp: (N, d) PCA space
    labels: (N,) cluster ids, -1 is noise (HDBSCAN)
    지표:
      - num_clusters (noise 제외)
      - noise_ratio
      - intra_mean_dist (클러스터 내부 평균거리의 평균)
      - inter_centroid_mean_dist (클러스터 중심 간 평균거리)
    """
    N = len(labels)
    noise_ratio = float((labels == -1).sum()) / max(1, N)

    # clusters excluding noise
    cluster_ids = [c for c in sorted(set(labels.tolist())) if c != -1]
    num_clusters = len(cluster_ids)

    # intra-cluster mean distance
    intra_vals = []
    centroids = []
    for c in cluster_ids:
        idx = np.where(labels == c)[0]
        if len(idx) < 2:
            continue
        Xi = Xp[idx]
        # pairwise distances inside cluster
        D = pairwise_distances(Xi, metric="euclidean")
        # 평균 (대각 제외)
        mean_intra = (D.sum() - np.trace(D)) / (len(idx) * (len(idx) - 1))
        intra_vals.append(mean_intra)
        centroids.append(Xi.mean(axis=0))

    intra_mean_dist = float(np.mean(intra_vals)) if intra_vals else float("nan")

    # inter-centroid distances
    inter_centroid_mean_dist = float("nan")
    if len(centroids) >= 2:
        C = np.stack(centroids, axis=0)
        Dc = pairwise_distances(C, metric="euclidean")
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


def train_moco(cfg: CFG, device: str) -> Path:
    out_root = Path(cfg.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    seed_everything(cfg.seed)

    all_paths = list_images(Path(cfg.img_root))
    if not all_paths:
        raise RuntimeError(f"No images found in {cfg.img_root}")

    # ---- train/val split ----
    train_paths, val_paths = split_train_val(all_paths, cfg.seed, cfg.val_ratio)

    # ---- 고정 val subset(속도용) ----
    val_subset_paths = pick_fixed_subset(val_paths, seed=cfg.seed + 123, k=cfg.val_subset_size)

    # transforms
    tfm_q, tfm_k, tfm_plain = build_transforms(cfg)

    ds_train = MouthRoiMoCoDataset(train_paths, tfm_q, tfm_k)
    dl_train = DataLoader(
        ds_train,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )

    # Build model
    _, feat_dim = build_backbone(cfg)
    model = MoCo(cfg, feat_dim=feat_dim).to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.wd
    )

    best_loss = float("inf")
    best_ckpt = out_root / "moco_best.pt"

    # metrics log file
    metrics_csv = out_root / "val_metrics.csv"

    print(f"[TRAIN] device={device} backbone={cfg.backbone} emb_dim={cfg.emb_dim}")
    print(f"[TRAIN] all={len(all_paths)} train={len(train_paths)} val={len(val_paths)} val_subset={len(val_subset_paths)}")
    print(f"[TRAIN] batch={cfg.batch_size} epochs={cfg.epochs} eval_interval={cfg.eval_interval}")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        n = 0

        pbar = tqdm(dl_train, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
        for im_q, im_k in pbar:
            im_q = im_q.to(device, non_blocking=True)
            im_k = im_k.to(device, non_blocking=True)

            logits, labels = model(im_q, im_k)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = im_q.size(0)
            running += float(loss.item()) * bs
            n += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = running / max(1, n)
        print(f"[TRAIN] epoch={epoch:03d} train_loss={epoch_loss:.6f}")

        # ---- 기존 best 저장은 train_loss 기준 ----
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, best_ckpt)
            print(f"[TRAIN] saved best(train_loss) -> {best_ckpt} (loss={best_loss:.6f})")

        # ============================================================
        # ✅ 매 N epoch마다: val subset 임베딩 → PCA→(UMAP)→HDBSCAN → 지표 기록
        # ============================================================
        if (epoch % cfg.eval_interval) == 0:
            # 1) val subset 임베딩 추출 (768-d, normalize된 상태)
            X = extract_subset_embeddings(
                model=model,
                device=device,
                paths=val_subset_paths,
                tfm_plain=tfm_plain,
                batch_size=cfg.batch_size,
                num_workers=cfg.num_workers,
            )

            # 2) PCA
            pca = PCA(n_components=cfg.pca_dim, random_state=0)
            Xp = pca.fit_transform(X)

            # 3) 클러스터링 (HDBSCAN 우선, 없으면 KMeans)
            labels = None
            used = cfg.cluster_method.lower()
            if used == "hdbscan" and (hdbscan is not None):
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=80,
                    min_samples=20,
                    metric="euclidean",
                )
                labels = clusterer.fit_predict(Xp)
            else:
                # fallback to kmeans
                used = "kmeans"
                km = KMeans(n_clusters=cfg.kmeans_k, random_state=0, n_init="auto")
                labels = km.fit_predict(Xp)

            # 4) 지표 계산
            m = compute_cluster_metrics(Xp, labels)
            row = {
                "epoch": epoch,
                "train_loss": float(epoch_loss),
                "pca_explained": float(pca.explained_variance_ratio_.sum()),
                "cluster_method": used,
                **m,
            }
            append_metrics_csv(metrics_csv, row)
            print(f"[EVAL] epoch={epoch} clusters={row['num_clusters']} noise={row['noise_ratio']:.3f} "
                  f"intra={row['intra_mean_dist']:.4f} interC={row['inter_centroid_mean_dist']:.4f}")

            # 5) (옵션) UMAP scatter 저장 (umap 설치되어 있으면)
            if umap is not None:
                reducer = umap.UMAP(
                    n_neighbors=cfg.umap_neighbors,
                    min_dist=cfg.umap_min_dist,
                    metric="cosine" if cfg.use_cosine else "euclidean",
                    random_state=0,
                )
                Y = reducer.fit_transform(Xp)
                # 라벨이 있으면 색칠해서 저장 (노이즈(-1)는 회색처럼 보이게)
                plt.figure(figsize=(10, 8))
                if used == "hdbscan":
                    # noise=-1 포함
                    plt.scatter(Y[:, 0], Y[:, 1], c=labels, s=4)
                else:
                    plt.scatter(Y[:, 0], Y[:, 1], c=labels, s=4)
                plt.title(f"UMAP val-subset (epoch={epoch}, {used})")
                plt.tight_layout()
                plt.savefig(out_root / f"umap_val_epoch{epoch:03d}.png", dpi=200)
                plt.close()

    return best_ckpt


# ============================================================
# Embedding extraction
# ============================================================
@torch.no_grad()
def extract_embeddings(cfg: CFG, device: str, ckpt_path: Path) -> Tuple[np.ndarray, List[Path]]:
    out_root = Path(cfg.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    img_paths = list_images(Path(cfg.img_root))
    if not img_paths:
        raise RuntimeError(f"No images found in {cfg.img_root}")

    _, _, tfm_plain = build_transforms(cfg)
    ds = MouthRoiPlainDataset(img_paths, tfm_plain)
    dl = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device == "cuda"),
    )

    # Load model
    ckpt = torch.load(ckpt_path, map_location="cpu")
    # Use current cfg for transforms; model needs feat_dim by backbone
    _, feat_dim = build_backbone(cfg)
    model = MoCo(cfg, feat_dim=feat_dim).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    N = len(img_paths)
    X = np.zeros((N, cfg.emb_dim), dtype=np.float32)

    idx0 = 0
    pbar = tqdm(dl, desc="Extract embeddings", leave=False)
    for x, paths in pbar:
        x = x.to(device, non_blocking=True)
        z = model.encode(x)  # (B, 768) normalized
        z_np = z.detach().cpu().numpy().astype(np.float32)

        bs = z_np.shape[0]
        X[idx0:idx0+bs] = z_np
        idx0 += bs

    # Save
    np.save(out_root / "features_768.npy", X)
    with open(out_root / "paths.txt", "w", encoding="utf-8") as f:
        for p in img_paths:
            f.write(str(p) + "\n")

    print(f"[EXTRACT] saved features_768.npy shape={X.shape}")
    return X, img_paths


# ============================================================
# Visualization + Clustering
# ============================================================
def run_viz_and_cluster(cfg: CFG, X: np.ndarray, img_paths: List[Path]):
    out_root = Path(cfg.out_root)

    # X is already L2-normalized by encode(), so cosine distance makes sense
    # PCA
    pca = PCA(n_components=cfg.pca_dim, random_state=0)
    Xp = pca.fit_transform(X)
    np.save(out_root / f"features_pca{cfg.pca_dim}.npy", Xp)
    print(f"[PCA] dim={cfg.pca_dim}, explained={pca.explained_variance_ratio_.sum():.4f}")

    # UMAP 2D (optional)
    Y = None
    if umap is not None:
        reducer = umap.UMAP(
            n_neighbors=cfg.umap_neighbors,
            min_dist=cfg.umap_min_dist,
            metric="cosine" if cfg.use_cosine else "euclidean",
            random_state=0,
        )
        # 30k 점은 그림이 무거울 수 있어서 샘플링해서 저장/그림
        if len(Xp) > cfg.viz_max_points:
            idx = np.random.RandomState(0).choice(len(Xp), size=cfg.viz_max_points, replace=False)
            Ys = reducer.fit_transform(Xp[idx])
            plt.figure(figsize=(10, 8))
            plt.scatter(Ys[:, 0], Ys[:, 1], s=2)
            plt.title(f"UMAP (sampled {cfg.viz_max_points})")
            plt.tight_layout()
            plt.savefig(out_root / "umap2d_sampled.png", dpi=200)
            plt.close()
            print("[UMAP] saved umap2d_sampled.png")
        # 전체 좌표도 저장하고 싶으면(시간/메모리 더 듦)
        Y = reducer.fit_transform(Xp)
        np.save(out_root / "umap2d.npy", Y)
        plt.figure(figsize=(10, 8))
        plt.scatter(Y[:, 0], Y[:, 1], s=2)
        plt.title("UMAP (all points)")
        plt.tight_layout()
        plt.savefig(out_root / "umap2d.png", dpi=200)
        plt.close()
        print("[UMAP] saved umap2d.png & umap2d.npy")
    else:
        print("[UMAP] umap-learn not installed. Skipping UMAP.")

    # Clustering
    labels = None
    if cfg.cluster_method.lower() == "hdbscan":
        if hdbscan is None:
            print("[CLUSTER] hdbscan not installed -> fallback to kmeans")
            cfg.cluster_method = "kmeans"
        else:
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=80,      # 30k 프레임이면 너무 작게 잡지 않는 게 보통 좋음
                min_samples=20,
                metric="euclidean",       # PCA space에서는 euclidean이 보통 무난
            )
            labels = clusterer.fit_predict(Xp)
            np.save(out_root / "labels_hdbscan.npy", labels)
            print(f"[CLUSTER] HDBSCAN done. clusters={(labels.max()+1) if labels.max()>=0 else 0}, noise={(labels==-1).sum()}")

    if cfg.cluster_method.lower() == "kmeans":
        km = KMeans(n_clusters=cfg.kmeans_k, random_state=0, n_init="auto")
        labels = km.fit_predict(Xp)
        np.save(out_root / f"labels_kmeans_k{cfg.kmeans_k}.npy", labels)
        print(f"[CLUSTER] KMeans done. K={cfg.kmeans_k}")

    # cluster_vis (이미지 복사로 눈으로 확인)
    vis_dir = out_root / f"cluster_vis_{cfg.cluster_method}"
    if cfg.cluster_method.lower() == "kmeans":
        vis_dir = out_root / f"cluster_vis_kmeans_k{cfg.kmeans_k}"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # 클러스터 id 목록
    unique = sorted(set(labels.tolist()))
    # HDBSCAN의 -1(noise)은 따로 빼서 보고 싶으면 포함
    for cid in unique:
        cdir = vis_dir / (f"cluster_{cid:03d}" if cid >= 0 else "cluster_noise_-1")
        cdir.mkdir(parents=True, exist_ok=True)

        idxs = np.where(labels == cid)[0]
        if len(idxs) == 0:
            continue

        # 샘플링: 너무 많으면 앞에서 cfg.per_cluster개만
        take = idxs[:cfg.per_cluster]
        for j, idx in enumerate(take):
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

    # 1) Train MoCo
    best_ckpt = train_moco(cfg, device)

    # 2) Extract embeddings (768-d)
    X, paths = extract_embeddings(cfg, device, best_ckpt)

    # 3) Viz + Cluster + cluster_vis
    run_viz_and_cluster(cfg, X, paths)

    print(f"\n[DONE] All outputs are under: {cfg.out_root}")


if __name__ == "__main__":
    main()