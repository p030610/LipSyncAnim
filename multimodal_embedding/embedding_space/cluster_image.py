import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from torchvision.models import resnet18, mobilenet_v3_small
from torchvision.models import ResNet18_Weights, MobileNet_V3_Small_Weights

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import shutil

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# =========================
# Config
# =========================
IMG_ROOT  = Path("data/processed/Image")  # input (rectangular ok)
OUT_ROOT  = Path("data/processed/Image_mouth_emb_768_pad")  # output embeddings
MODEL_NAME = "resnet18"   # "resnet18" or "mobilenet_v3_small"

SIZE = 112
PAD_VALUE = 0

BATCH_SIZE = 256
NUM_WORKERS = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Target embedding dim
EMB_DIM = 768

# Projection behavior
PROJ_BIAS = False           # usually good for embeddings
L2_NORMALIZE = False        # set True if you want cosine-distance clustering

OUT_ROOT.mkdir(parents=True, exist_ok=True)

class LetterboxSquare:
    def __init__(self, size: int, pad_value: int = 0):
        self.size = size
        self.pad_value = pad_value

    def __call__(self, img: Image.Image) -> Image.Image:
        return letterbox_square(img, self.size, self.pad_value)


# =========================
# Utils
# =========================
def list_images(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])

def out_path_for(in_path: Path, in_root: Path, out_root: Path, suffix: str = ".npy") -> Path:
    rel = in_path.relative_to(in_root)
    return (out_root / rel).with_suffix(suffix)


# =========================
# Square resize with padding (letterbox)
# =========================
def letterbox_square(img: Image.Image, size: int, pad_value: int = 0) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")

    w, h = img.size
    if w == 0 or h == 0:
        return Image.new("RGB", (size, size), (pad_value, pad_value, pad_value))

    scale = min(size / w, size / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    img_resized = img.resize((nw, nh), resample=Image.BILINEAR)

    canvas = Image.new("RGB", (size, size), (pad_value, pad_value, pad_value))
    left = (size - nw) // 2
    top  = (size - nh) // 2
    canvas.paste(img_resized, (left, top))
    return canvas


# =========================
# Dataset
# =========================
class MouthRoiDataset(Dataset):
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


# =========================
# Model (feature extractor + projection)
# =========================
class FeatureWithProjection(nn.Module):
    def __init__(self, feature_model: nn.Module, in_dim: int, out_dim: int = 768, bias: bool = False):
        super().__init__()
        self.feature_model = feature_model
        self.proj = nn.Linear(in_dim, out_dim, bias=bias)

        # Optional: make projection deterministic & stable (not required)
        # nn.init.orthogonal_(self.proj.weight)

    def forward(self, x):
        feat = self.feature_model(x)      # (B, C, 1, 1)
        feat = feat.flatten(1)            # (B, C)
        emb = self.proj(feat)             # (B, out_dim)
        return emb


def build_model(name: str) -> Tuple[nn.Module, transforms.Compose, int]:
    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT
        base = resnet18(weights=weights)
        feature_model = nn.Sequential(*list(base.children())[:-1])  # -> (B,512,1,1)
        feat_dim = 512

        

        preprocess = transforms.Compose([
            LetterboxSquare(SIZE, PAD_VALUE),
            transforms.ToTensor(),
            transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
        ])

    elif name == "mobilenet_v3_small":
        weights = MobileNet_V3_Small_Weights.DEFAULT
        base = mobilenet_v3_small(weights=weights)
        feature_model = nn.Sequential(base.features, nn.AdaptiveAvgPool2d(1))  # -> (B,576,1,1)
        feat_dim = 576

        preprocess = transforms.Compose([
            LetterboxSquare(SIZE, PAD_VALUE),
            transforms.ToTensor(),
            transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
        ])

    else:
        raise ValueError(f"Unknown MODEL_NAME: {name}")

    # Wrap with projection to 768-d
    model_768 = FeatureWithProjection(feature_model, in_dim=feat_dim, out_dim=EMB_DIM, bias=PROJ_BIAS)
    return model_768, preprocess, EMB_DIM

def main():
    img_paths = list_images(IMG_ROOT)
    if not img_paths:
        print(f"[WARN] No images found in: {IMG_ROOT}")
        return

    model, tfm, out_dim = build_model(MODEL_NAME)
    model = model.to(DEVICE).eval()

    ds = MouthRoiDataset(img_paths, tfm)
    dl = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
    )

    print(f"[INFO] device={DEVICE}, model={MODEL_NAME} + proj->{out_dim}, size={SIZE}, pad={PAD_VALUE}, #images={len(img_paths)}")

    # -------------------------
    # 1) Extract embeddings (collect into one big array)
    # -------------------------
    N = len(img_paths)
    feats = np.zeros((N, out_dim), dtype=np.float32)

    idx0 = 0
    with torch.no_grad():
        for x, paths in tqdm(dl, desc="Extract embeddings (768-d)"):
            bs = x.size(0)
            x = x.to(DEVICE, non_blocking=True)
            emb = model(x)  # (B, 768)

            if L2_NORMALIZE:
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)

            emb_np = emb.cpu().numpy().astype(np.float32)
            feats[idx0:idx0+bs] = emb_np
            idx0 += bs

    # Save whole matrix + paths mapping (clustering에 매우 편함)
    np.save(OUT_ROOT / "features_768.npy", feats)
    with open(OUT_ROOT / "paths.txt", "w", encoding="utf-8") as f:
        for p in img_paths:
            f.write(str(p) + "\n")

    print(f"[INFO] Saved: features_768.npy (shape={feats.shape}), paths.txt")

    # -------------------------
    # 2) PCA (optional but usually helps)
    # -------------------------
    PCA_DIM = 64   # 32~128 추천
    pca = PCA(n_components=PCA_DIM, random_state=0)
    feats_pca = pca.fit_transform(feats)
    np.save(OUT_ROOT / f"features_pca{PCA_DIM}.npy", feats_pca)
    print(f"[INFO] PCA -> {PCA_DIM} dims, explained_var={pca.explained_variance_ratio_.sum():.4f}")

    # -------------------------
    # 3) Clustering (KMeans baseline)
    # -------------------------
    K = 20  # 일단 20으로 시작 (원하면 자동 추정도 가능)
    kmeans = KMeans(n_clusters=K, random_state=0, n_init="auto")
    labels = kmeans.fit_predict(feats_pca)
    np.save(OUT_ROOT / f"labels_kmeans_k{K}.npy", labels)
    print(f"[INFO] KMeans done. K={K}")

    # -------------------------
    # 4) Make a "visualization" folder: copy some samples per cluster
    # -------------------------
    VIS_DIR = OUT_ROOT / f"cluster_vis_kmeans_k{K}"
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    PER_CLUSTER = 30  # 각 클러스터에서 몇 장 볼지
    for c in range(K):
        c_dir = VIS_DIR / f"cluster_{c:03d}"
        c_dir.mkdir(parents=True, exist_ok=True)

        idxs = np.where(labels == c)[0]
        if len(idxs) == 0:
            continue

        # 앞에서 PER_CLUSTER개만 복사 (원하면 랜덤 샘플링도 가능)
        for j, idx in enumerate(idxs[:PER_CLUSTER]):
            src = img_paths[idx]
            # 파일명이 겹칠 수 있으니 인덱스 붙여서 저장
            dst = c_dir / f"{idx:06d}_{src.name}"
            try:
                shutil.copy2(src, dst)
            except Exception as e:
                print(f"[WARN] copy failed: {src} -> {dst} ({e})")

    print(f"\n[DONE] Clustering visualization saved to: {VIS_DIR}")


if __name__ == "__main__":
    main()