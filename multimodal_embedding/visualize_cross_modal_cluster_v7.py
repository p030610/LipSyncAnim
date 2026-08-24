import argparse
import csv
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

try:
    import umap
except Exception:
    umap = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.Mapping_network import AudioProjector, LipAE


FRAME_PATTERN = re.compile(r"crop_f(?P<frame>\d+)")
IMG_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]


@dataclass
class CFG:
    root_dir: Path = PROJECT_ROOT
    img_root: Path = PROJECT_ROOT / "data/processed/image_landmarks"
    aud_root: Path = PROJECT_ROOT / "data/processed/features_layer6"
    label_dict_path: Path = PROJECT_ROOT / "contrastive_pair/final_all_labels.npy"
    ckpt_dir: Path = PROJECT_ROOT / "checkpoints/collab_v22_final"
    checkpoint_path: Optional[Path] = None
    out_dir: Path = PROJECT_ROOT / "outputs/cross_modal_v7_viz"

    latent_dim: int = 768
    batch_size: int = 256
    num_workers: int = 0
    seed: int = 42

    max_pairs: int = 30000
    plot_pairs: int = 4000
    line_pairs: int = 300
    metric_pairs: int = 4000


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_checkpoint_path(cfg: CFG) -> Path:
    if cfg.checkpoint_path is not None:
        if not cfg.checkpoint_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {cfg.checkpoint_path}")
        return cfg.checkpoint_path

    candidates = sorted(cfg.ckpt_dir.glob("checkpoint_e*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"no checkpoint found in: {cfg.ckpt_dir}")
    return candidates[0]


def key_to_relative_label_path(file_key: str) -> Path:
    p = Path(file_key)
    parts = list(p.parts)
    if "landmarks_final_fix" in parts:
        idx = parts.index("landmarks_final_fix")
        return Path(*parts[idx + 1 :])
    if len(parts) >= 2:
        return Path(parts[-2]) / parts[-1]
    raise ValueError(f"Could not parse label key path: {file_key}")


def find_existing_image(img_root: Path, rel_npy: Path) -> Optional[Path]:
    rel_no_ext = rel_npy.with_suffix("")
    for ext in IMG_EXTS:
        cand = img_root / rel_no_ext.with_suffix(ext)
        if cand.exists():
            return cand
    return None


class JointEmbeddingDataset(Dataset):
    def __init__(self, cfg: CFG):
        if not cfg.label_dict_path.exists():
            raise FileNotFoundError(f"label dict not found: {cfg.label_dict_path}")

        raw_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
        items: List[Dict[str, object]] = []
        self.audio_map = {p.stem: p for p in cfg.aud_root.rglob("*.npy")}
        print(f"Discovered audio feature files: {len(self.audio_map)}")

        print("Matching label dictionary to image/audio files...")
        for file_key, label in tqdm(raw_dict.items()):
            try:
                rel_npy = key_to_relative_label_path(str(file_key))
            except Exception:
                continue

            video_id = rel_npy.parts[0]
            frame_match = FRAME_PATTERN.search(rel_npy.stem)
            if frame_match is None:
                continue

            img_path = find_existing_image(cfg.img_root, rel_npy)
            aud_path = self.audio_map.get(video_id) or self.audio_map.get(f"{video_id}_c")
            if img_path is None or aud_path is None:
                continue

            frame_idx = int(frame_match.group("frame"))
            items.append(
                {
                    "img_path": img_path,
                    "audio_path": aud_path,
                    "frame_idx": frame_idx,
                    "label": int(label),
                    "pair_key": f"{video_id}/{rel_npy.stem}",
                }
            )

        if not items:
            raise RuntimeError("No matched image/audio pairs found.")

        if cfg.max_pairs > 0 and len(items) > cfg.max_pairs:
            rng = random.Random(cfg.seed)
            items = rng.sample(items, cfg.max_pairs)

        self.items = items
        self.transform = transforms.Compose(
            [
                transforms.Resize((96, 96)),
                transforms.ToTensor(),
            ]
        )
        print(f"Matched pairs for visualization: {len(self.items)}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        image = self.transform(Image.open(item["img_path"]).convert("RGB"))

        audio_feat = np.load(item["audio_path"]).astype(np.float32)
        pos = min(int(int(item["frame_idx"]) * 5.0 / 3.0), len(audio_feat) - 1)
        audio_vec = audio_feat[pos]

        return {
            "image": image,
            "audio_feat": torch.from_numpy(audio_vec),
            "label": torch.tensor(int(item["label"]), dtype=torch.long),
            "pair_key": str(item["pair_key"]),
        }


def build_models(cfg: CFG, checkpoint_path: Path, device: torch.device):
    vis_model = LipAE(cfg.latent_dim).to(device)
    aud_projector = AudioProjector(cfg.latent_dim).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    vis_state = ckpt.get("vis") or ckpt.get("vis_state_dict")
    aud_state = ckpt.get("aud") or ckpt.get("aud_state_dict")

    if vis_state is None or aud_state is None:
        raise KeyError(f"Unexpected checkpoint keys: {sorted(ckpt.keys())}")

    vis_model.load_state_dict(vis_state)
    aud_projector.load_state_dict(aud_state)
    vis_model.eval()
    aud_projector.eval()
    return vis_model, aud_projector


@torch.no_grad()
def extract_embeddings(cfg: CFG, dataset: JointEmbeddingDataset, checkpoint_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    vis_model, aud_projector = build_models(cfg, checkpoint_path, device)

    video_embeds = []
    audio_embeds = []
    labels = []
    pair_keys: List[str] = []

    for batch in tqdm(loader, desc="Extracting embeddings"):
        imgs = batch["image"].to(device, non_blocking=True)
        auds = batch["audio_feat"].to(device, non_blocking=True)

        z_v, _ = vis_model(imgs)
        z_a = aud_projector(auds)

        z_v = F.normalize(z_v, dim=-1)
        z_a = F.normalize(z_a, dim=-1)

        video_embeds.append(z_v.cpu().numpy())
        audio_embeds.append(z_a.cpu().numpy())
        labels.append(batch["label"].cpu().numpy())
        pair_keys.extend(batch["pair_key"])

    return {
        "video": np.concatenate(video_embeds, axis=0).astype(np.float32),
        "audio": np.concatenate(audio_embeds, axis=0).astype(np.float32),
        "labels": np.concatenate(labels, axis=0).astype(np.int32),
        "pair_keys": np.asarray(pair_keys, dtype=object),
    }


def sample_indices(n: int, k: int, seed: int) -> np.ndarray:
    if k <= 0 or k >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=k, replace=False))


def reduce_to_2d(X: np.ndarray, seed: int) -> Tuple[np.ndarray, str]:
    if X.shape[0] < 3:
        return X[:, :2], "identity"

    pca_dim = min(50, X.shape[0] - 1, X.shape[1])
    Xp = PCA(n_components=pca_dim, random_state=seed).fit_transform(X)

    if umap is not None and X.shape[0] >= 10:
        reducer = umap.UMAP(
            n_neighbors=min(30, X.shape[0] - 1),
            min_dist=0.05,
            n_components=2,
            metric="cosine",
            random_state=seed,
        )
        return reducer.fit_transform(Xp), "umap"

    perplexity = max(5, min(30, (X.shape[0] - 1) // 3))
    Y = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(Xp)
    return Y, "tsne"


def save_metrics(cfg: CFG, payload: Dict[str, np.ndarray], out_dir: Path):
    audio = payload["audio"]
    video = payload["video"]
    labels = payload["labels"]
    pair_keys = payload["pair_keys"]

    pair_cos = np.sum(audio * video, axis=1)
    metric_idx = sample_indices(len(labels), cfg.metric_pairs, cfg.seed + 17)

    A = audio[metric_idx]
    V = video[metric_idx]
    L = labels[metric_idx]
    K = pair_keys[metric_idx]
    sim = A @ V.T

    a2v_nn = sim.argmax(axis=1)
    v2a_nn = sim.argmax(axis=0)

    a2v_pair_top1 = float(np.mean(a2v_nn == np.arange(len(metric_idx))))
    v2a_pair_top1 = float(np.mean(v2a_nn == np.arange(len(metric_idx))))
    a2v_label_top1 = float(np.mean(L[a2v_nn] == L))
    v2a_label_top1 = float(np.mean(L[v2a_nn] == L))

    same_mask = (L[:, None] == L[None, :])
    diff_mask = ~same_mask
    same_scores = sim[same_mask]
    diff_scores = sim[diff_mask]

    metrics = {
        "num_pairs_extracted": int(len(labels)),
        "metric_pairs_used": int(len(metric_idx)),
        "pair_cosine_mean": float(pair_cos.mean()),
        "pair_cosine_std": float(pair_cos.std()),
        "pair_cosine_min": float(pair_cos.min()),
        "pair_cosine_max": float(pair_cos.max()),
        "cross_modal_same_label_cosine_mean": float(same_scores.mean()),
        "cross_modal_diff_label_cosine_mean": float(diff_scores.mean()),
        "audio_to_video_pair_top1": a2v_pair_top1,
        "video_to_audio_pair_top1": v2a_pair_top1,
        "audio_to_video_label_top1": a2v_label_top1,
        "video_to_audio_label_top1": v2a_label_top1,
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    uniq = sorted(np.unique(labels).tolist())
    with (out_dir / "label_centroid_gap.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "count", "centroid_cosine", "centroid_gap"])
        for lbl in uniq:
            mask = (labels == lbl)
            count = int(mask.sum())
            if count == 0:
                continue
            a_cent = audio[mask].mean(axis=0)
            v_cent = video[mask].mean(axis=0)
            a_cent /= np.linalg.norm(a_cent) + 1e-8
            v_cent /= np.linalg.norm(v_cent) + 1e-8
            cosine = float(np.dot(a_cent, v_cent))
            writer.writerow([int(lbl), count, cosine, 1.0 - cosine])

    with (out_dir / "retrieval_preview.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "query_modality",
            "query_pair_key",
            "query_label",
            "nn_pair_key",
            "nn_label",
            "cosine",
            "label_match",
            "exact_pair_match",
        ])
        for row_idx in range(min(200, len(metric_idx))):
            nn = int(a2v_nn[row_idx])
            writer.writerow([
                "audio",
                str(K[row_idx]),
                int(L[row_idx]),
                str(K[nn]),
                int(L[nn]),
                float(sim[row_idx, nn]),
                int(L[nn] == L[row_idx]),
                int(nn == row_idx),
            ])

    return metrics


def plot_label_modality_scatter(
    Y: np.ndarray,
    labels: np.ndarray,
    modalities: np.ndarray,
    method_name: str,
    out_path: Path,
):
    fig, ax = plt.subplots(figsize=(13, 11))
    cmap = plt.get_cmap("nipy_spectral")
    vmin = float(labels.min())
    vmax = float(labels.max()) if labels.max() > labels.min() else float(labels.min() + 1)

    video_mask = (modalities == "video")
    audio_mask = ~video_mask

    sc = ax.scatter(
        Y[video_mask, 0],
        Y[video_mask, 1],
        c=labels[video_mask],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=18,
        alpha=0.72,
        marker="o",
        linewidths=0.0,
        label="video",
    )
    ax.scatter(
        Y[audio_mask, 0],
        Y[audio_mask, 1],
        c=labels[audio_mask],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=24,
        alpha=0.78,
        marker="x",
        linewidths=0.7,
        label="audio",
    )
    ax.set_title(f"Cross-modal embedding ({method_name.upper()}) | color=cluster label, marker=modality")
    ax.legend(loc="best")
    fig.colorbar(sc, ax=ax, label="cluster label")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_pair_lines(
    Y_video: np.ndarray,
    Y_audio: np.ndarray,
    labels: np.ndarray,
    method_name: str,
    out_path: Path,
):
    fig, ax = plt.subplots(figsize=(13, 11))
    for i in range(len(Y_video)):
        ax.plot(
            [Y_video[i, 0], Y_audio[i, 0]],
            [Y_video[i, 1], Y_audio[i, 1]],
            c="lightgray",
            alpha=0.25,
            linewidth=0.5,
        )

    ax.scatter(Y_video[:, 0], Y_video[:, 1], c=labels, cmap="nipy_spectral", s=22, marker="o", alpha=0.85, linewidths=0.0, label="video")
    ax.scatter(Y_audio[:, 0], Y_audio[:, 1], c=labels, cmap="nipy_spectral", s=28, marker="x", alpha=0.85, linewidths=0.8, label="audio")
    ax.set_title(f"Paired audio/video alignment ({method_name.upper()})")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_modality_only(
    Y: np.ndarray,
    modalities: np.ndarray,
    method_name: str,
    out_path: Path,
):
    fig, ax = plt.subplots(figsize=(13, 11))
    video_mask = (modalities == "video")
    audio_mask = ~video_mask
    ax.scatter(Y[video_mask, 0], Y[video_mask, 1], c="#1f77b4", s=18, alpha=0.72, marker="o", linewidths=0.0, label="video")
    ax.scatter(Y[audio_mask, 0], Y[audio_mask, 1], c="#d62728", s=24, alpha=0.78, marker="x", linewidths=0.7, label="audio")
    ax.set_title(f"Cross-modal embedding ({method_name.upper()}) | color=modality")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_visualizations(cfg: CFG, payload: Dict[str, np.ndarray], out_dir: Path):
    n = len(payload["labels"])
    plot_idx = sample_indices(n, cfg.plot_pairs, cfg.seed + 23)

    V = payload["video"][plot_idx]
    A = payload["audio"][plot_idx]
    L = payload["labels"][plot_idx]
    K = payload["pair_keys"][plot_idx]

    X = np.concatenate([V, A], axis=0)
    Y, method_name = reduce_to_2d(X, cfg.seed)

    Y_video = Y[: len(plot_idx)]
    Y_audio = Y[len(plot_idx) :]
    Y_all = np.concatenate([Y_video, Y_audio], axis=0)
    labels_all = np.concatenate([L, L], axis=0)
    modalities = np.asarray(["video"] * len(plot_idx) + ["audio"] * len(plot_idx))
    pair_keys_all = np.concatenate([K, K], axis=0)

    np.savez(
        out_dir / "cross_modal_embeddings_2d.npz",
        xy=Y_all.astype(np.float32),
        labels=labels_all.astype(np.int32),
        modalities=modalities,
        pair_keys=pair_keys_all,
        source_method=method_name,
    )

    plot_label_modality_scatter(
        Y_all,
        labels_all,
        modalities,
        method_name,
        out_dir / "cross_modal_label_modality.png",
    )
    plot_modality_only(
        Y_all,
        modalities,
        method_name,
        out_dir / "cross_modal_modality.png",
    )

    line_count = min(cfg.line_pairs, len(plot_idx))
    plot_pair_lines(
        Y_video[:line_count],
        Y_audio[:line_count],
        L[:line_count],
        method_name,
        out_dir / "cross_modal_pair_lines.png",
    )


def parse_args() -> CFG:
    parser = argparse.ArgumentParser(description="Visualize audio/video cross-modal embeddings for train_cluster_v7 checkpoints.")
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--img-root", type=Path, default=None)
    parser.add_argument("--aud-root", type=Path, default=None)
    parser.add_argument("--label-dict-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--plot-pairs", type=int, default=None)
    parser.add_argument("--line-pairs", type=int, default=None)
    parser.add_argument("--metric-pairs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = CFG()
    if args.checkpoint_path is not None:
        cfg.checkpoint_path = args.checkpoint_path
    if args.checkpoint_dir is not None:
        cfg.ckpt_dir = args.checkpoint_dir
    if args.img_root is not None:
        cfg.img_root = args.img_root
    if args.aud_root is not None:
        cfg.aud_root = args.aud_root
    if args.label_dict_path is not None:
        cfg.label_dict_path = args.label_dict_path
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.max_pairs is not None:
        cfg.max_pairs = args.max_pairs
    if args.plot_pairs is not None:
        cfg.plot_pairs = args.plot_pairs
    if args.line_pairs is not None:
        cfg.line_pairs = args.line_pairs
    if args.metric_pairs is not None:
        cfg.metric_pairs = args.metric_pairs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.seed is not None:
        cfg.seed = args.seed
    return cfg


def main():
    cfg = parse_args()
    seed_everything(cfg.seed)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = resolve_checkpoint_path(cfg)
    print(f"Using checkpoint: {checkpoint_path}")

    dataset = JointEmbeddingDataset(cfg)
    payload = extract_embeddings(cfg, dataset, checkpoint_path)

    np.savez(
        cfg.out_dir / "cross_modal_embeddings_raw.npz",
        video=payload["video"],
        audio=payload["audio"],
        labels=payload["labels"],
        pair_keys=payload["pair_keys"],
    )

    metrics = save_metrics(cfg, payload, cfg.out_dir)
    save_visualizations(cfg, payload, cfg.out_dir)

    print("Saved outputs:")
    print(f"  raw embeddings : {cfg.out_dir / 'cross_modal_embeddings_raw.npz'}")
    print(f"  metrics        : {cfg.out_dir / 'metrics.json'}")
    print(f"  centroid gap   : {cfg.out_dir / 'label_centroid_gap.csv'}")
    print(f"  scatter        : {cfg.out_dir / 'cross_modal_label_modality.png'}")
    print(f"  pair lines     : {cfg.out_dir / 'cross_modal_pair_lines.png'}")
    print(f"  modality plot  : {cfg.out_dir / 'cross_modal_modality.png'}")
    print(
        "Quick summary | "
        f"pair_cos_mean={metrics['pair_cosine_mean']:.4f}, "
        f"A2V_label_top1={metrics['audio_to_video_label_top1']:.4f}, "
        f"V2A_label_top1={metrics['video_to_audio_label_top1']:.4f}"
    )


if __name__ == "__main__":
    main()
