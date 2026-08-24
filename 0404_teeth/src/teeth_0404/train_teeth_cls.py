from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from .config import Config, load_config
from .dataset import TeethBatch, TeethDataset, teeth_collate
from .models.teeth_classifier import TeethScoreClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUN_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    positive_rate: float
    pred_positive_rate: float
    threshold: float
    smoothed_accuracy: float
    smoothed_f1: float
    num_batches: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train teeth score binary classifier from audio.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for config.train.epochs")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument(
        "--split-mode",
        type=str,
        choices=("random_frame", "video"),
        default="random_frame",
        help="Validation split mode. random_frame matches the seen-data evaluation setting.",
    )
    return parser.parse_args()


def format_lr_token(value: float) -> str:
    token = f"{value:.0e}".replace("+", "")
    return token.replace("-0", "-").replace("+0", "")


def build_run_suffix(cfg: Config) -> str:
    window_size = int(2 * cfg.data.context_frames + 1)
    parts = [
        f"ctx{cfg.data.context_frames}",
        f"win{window_size}",
        f"h{cfg.model.hidden_dim}",
        f"lat{cfg.model.latent_dim}",
        f"bs{cfg.train.batch_size}",
        f"lr{format_lr_token(cfg.train.lr)}",
    ]
    return "_".join(parts)


def resolve_output_dir(cfg: Config) -> Path:
    configured = Path(cfg.project.output_dir)
    base_dir = configured if configured.is_absolute() else RUN_ROOT / configured
    suffix = build_run_suffix(cfg)
    if base_dir.name.endswith(suffix):
        return base_dir
    return base_dir.parent / f"{base_dir.name}__{suffix}"


def split_dataset_random_frame(dataset: TeethDataset, val_ratio: float, seed: int) -> tuple[Subset, Subset]:
    total = len(dataset)
    if total < 2:
        raise RuntimeError("Dataset is too small to split into train/val.")
    val_size = max(1, int(total * val_ratio))
    if val_size >= total:
        val_size = 1
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total, generator=generator).tolist()
    val_indices = perm[:val_size]
    train_indices = perm[val_size:]
    if not train_indices:
        train_indices = perm[: total - 1]
        val_indices = perm[total - 1 :]
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def split_dataset_video(dataset: TeethDataset, val_ratio: float, seed: int) -> tuple[Subset, Subset]:
    total = len(dataset)
    if total < 2:
        raise RuntimeError("Dataset is too small to split into train/val.")

    videos_to_indices: dict[str, list[int]] = {}
    for idx, item in enumerate(dataset.items):
        videos_to_indices.setdefault(str(item["video_id"]), []).append(idx)

    video_ids = list(videos_to_indices.keys())
    if len(video_ids) < 2:
        raise RuntimeError("Need at least two videos to build video-level train/val split.")

    rng = random.Random(seed)
    rng.shuffle(video_ids)

    target_val_size = max(1, int(total * val_ratio))
    val_video_ids: list[str] = []
    val_size = 0
    for video_id in video_ids:
        if val_size >= target_val_size and val_video_ids:
            break
        val_video_ids.append(video_id)
        val_size += len(videos_to_indices[video_id])

    val_video_set = set(val_video_ids)
    val_indices = [idx for video_id in val_video_ids for idx in videos_to_indices[video_id]]
    train_indices = [idx for video_id in video_ids if video_id not in val_video_set for idx in videos_to_indices[video_id]]

    if not train_indices:
        moved_video = val_video_ids.pop()
        val_video_set.remove(moved_video)
        train_indices = videos_to_indices[moved_video]
        val_indices = [idx for video_id in val_video_ids for idx in videos_to_indices[video_id]]
    if not val_indices:
        raise RuntimeError("Video-level split produced empty validation set.")
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def split_dataset(
    dataset: TeethDataset,
    val_ratio: float,
    seed: int,
    split_mode: str,
) -> tuple[Subset, Subset]:
    if split_mode == "random_frame":
        return split_dataset_random_frame(dataset, val_ratio=val_ratio, seed=seed)
    if split_mode == "video":
        return split_dataset_video(dataset, val_ratio=val_ratio, seed=seed)
    raise ValueError(f"Unsupported split_mode={split_mode}")


def make_loader(
    dataset: Subset,
    batch_size: int,
    shuffle: bool,
    sampler: WeightedRandomSampler | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=0,
        collate_fn=teeth_collate,
    )


def build_model(cfg: Config, device: torch.device) -> TeethScoreClassifier:
    return TeethScoreClassifier(
        feature_dim=cfg.data.feature_dim,
        geometry_dim=80,
        hidden_dim=cfg.model.hidden_dim,
        latent_dim=cfg.model.latent_dim,
        dropout=cfg.model.dropout,
    ).to(device)


def estimate_class_weights(dataset: Subset) -> tuple[float, float]:
    positives = 0
    negatives = 0
    for idx in dataset.indices:
        label = float(dataset.dataset.items[idx]["label"][0])  # type: ignore[attr-defined]
        if label > 0.0:
            positives += 1
        else:
            negatives += 1

    total = positives + negatives
    if total == 0:
        return 1.0, 1.0

    positive_weight = total / max(2 * positives, 1)
    negative_weight = total / max(2 * negatives, 1)
    return float(positive_weight), float(negative_weight)


def make_weighted_sampler(dataset: Subset, positive_weight: float, negative_weight: float) -> WeightedRandomSampler:
    sample_weights = []
    for idx in dataset.indices:
        label = float(dataset.dataset.items[idx]["label"][0])  # type: ignore[attr-defined]
        sample_weights.append(positive_weight if label > 0.0 else negative_weight)
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def compute_binary_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    threshold: float,
) -> tuple[float, float, float, float, float]:
    preds = (probs >= threshold).astype(np.float32)
    targets = targets.astype(np.float32)
    total_examples = max(int(targets.size), 1)
    total_correct = int((preds == targets).sum())
    total_tp = int(((preds == 1) & (targets == 1)).sum())
    total_fp = int(((preds == 1) & (targets == 0)).sum())
    total_fn = int(((preds == 0) & (targets == 1)).sum())
    total_pred_positive = int((preds == 1).sum())

    accuracy = total_correct / total_examples
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    pred_positive_rate = total_pred_positive / total_examples
    return accuracy, precision, recall, f1, pred_positive_rate


def smooth_probabilities(
    probs: np.ndarray,
    video_ids: list[str],
    frame_indices: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    if kernel_size <= 1:
        return probs.copy()

    smoothed = probs.copy()
    half = kernel_size // 2
    by_video: dict[str, list[tuple[int, int]]] = {}
    for pos, (video_id, frame_idx) in enumerate(zip(video_ids, frame_indices.tolist())):
        by_video.setdefault(video_id, []).append((int(frame_idx), pos))

    for entries in by_video.values():
        entries.sort(key=lambda item: item[0])
        ordered_positions = [pos for _, pos in entries]
        ordered_probs = probs[ordered_positions]
        for local_idx, global_pos in enumerate(ordered_positions):
            start = max(0, local_idx - half)
            end = min(len(ordered_positions), local_idx + half + 1)
            smoothed[global_pos] = float(np.mean(ordered_probs[start:end]))
    return smoothed


def run_epoch(
    model: TeethScoreClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    positive_weight: float,
    negative_weight: float,
    max_batches: int | None,
) -> EpochMetrics:
    is_train = optimizer is not None
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_examples = 0
    total_correct = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_positive = 0
    total_pred_positive = 0
    seen_batches = 0
    collected_probs: list[np.ndarray] = []
    collected_targets: list[np.ndarray] = []
    collected_video_ids: list[str] = []
    collected_frame_idx: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            batch = TeethBatch(
                audio_window_seq=batch.audio_window_seq.to(device, non_blocking=True),
                geometry=batch.geometry.to(device, non_blocking=True),
                label=batch.label.to(device, non_blocking=True),
                video_ids=batch.video_ids,
                frame_idx=batch.frame_idx.to(device, non_blocking=True),
            )
            target = batch.label

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(batch.audio_window_seq, batch.geometry)
            logits = outputs["logits"]
            probs = outputs["probs"]
            preds = (probs >= 0.5).to(torch.float32)

            sample_weights = torch.where(
                target > 0.5,
                torch.full_like(target, positive_weight),
                torch.full_like(target, negative_weight),
            )
            loss = F.binary_cross_entropy_with_logits(logits, target, weight=sample_weights)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += float(loss.detach()) * target.shape[0]
            total_examples += int(target.shape[0])
            total_correct += int((preds == target).sum().item())
            total_tp += int(((preds == 1) & (target == 1)).sum().item())
            total_fp += int(((preds == 1) & (target == 0)).sum().item())
            total_fn += int(((preds == 0) & (target == 1)).sum().item())
            total_positive += int((target == 1).sum().item())
            total_pred_positive += int((preds == 1).sum().item())
            seen_batches += 1
            if not is_train:
                collected_probs.append(probs.detach().cpu().numpy().reshape(-1).astype(np.float32))
                collected_targets.append(target.detach().cpu().numpy().reshape(-1).astype(np.float32))
                collected_video_ids.extend(batch.video_ids)
                collected_frame_idx.append(batch.frame_idx.detach().cpu().numpy().reshape(-1).astype(np.int64))

    if total_examples == 0:
        return EpochMetrics(
            loss=0.0,
            accuracy=0.0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            positive_rate=0.0,
            pred_positive_rate=0.0,
            threshold=0.5,
            smoothed_accuracy=0.0,
            smoothed_f1=0.0,
            num_batches=0,
        )

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    accuracy = total_correct / total_examples
    positive_rate = total_positive / total_examples
    pred_positive_rate = total_pred_positive / total_examples
    threshold = 0.5
    smoothed_accuracy = accuracy
    smoothed_f1 = f1

    if not is_train and collected_probs:
        all_probs = np.concatenate(collected_probs, axis=0)
        all_targets = np.concatenate(collected_targets, axis=0)
        all_frame_idx = np.concatenate(collected_frame_idx, axis=0)
        best_metrics = None
        best_threshold = 0.5
        for candidate in np.linspace(0.1, 0.9, 17):
            candidate_metrics = compute_binary_metrics(all_probs, all_targets, float(candidate))
            if best_metrics is None or candidate_metrics[3] > best_metrics[3]:
                best_metrics = candidate_metrics
                best_threshold = float(candidate)
        assert best_metrics is not None
        accuracy, precision, recall, f1, pred_positive_rate = best_metrics
        threshold = best_threshold

        smoothed_probs = smooth_probabilities(all_probs, collected_video_ids, all_frame_idx, kernel_size=3)
        smoothed_accuracy, _, _, smoothed_f1, _ = compute_binary_metrics(smoothed_probs, all_targets, threshold)

    return EpochMetrics(
        loss=total_loss / total_examples,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        positive_rate=positive_rate,
        pred_positive_rate=pred_positive_rate,
        threshold=threshold,
        smoothed_accuracy=smoothed_accuracy,
        smoothed_f1=smoothed_f1,
        num_batches=seen_batches,
    )


def format_metrics(split: str, metrics: EpochMetrics) -> str:
    return (
        f"{split}: "
        f"loss={metrics.loss:.4f} | "
        f"acc={metrics.accuracy:.4f} | "
        f"precision={metrics.precision:.4f} | "
        f"recall={metrics.recall:.4f} | "
        f"f1={metrics.f1:.4f} | "
        f"thr={metrics.threshold:.2f} | "
        f"smooth_acc={metrics.smoothed_accuracy:.4f} | "
        f"smooth_f1={metrics.smoothed_f1:.4f} | "
        f"target_pos={metrics.positive_rate:.4f} | "
        f"pred_pos={metrics.pred_positive_rate:.4f} | "
        f"batches={metrics.num_batches}"
    )


def append_history_row(history_path: Path, row: dict[str, float | int]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not history_path.exists()
    with history_path.open("a", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def render_training_curve(output_dir: Path, history: list[dict[str, float | int]]) -> None:
    import matplotlib.pyplot as plt

    if not history:
        return

    epochs = [int(item["epoch"]) for item in history]
    train_loss = [float(item["train_loss"]) for item in history]
    val_loss = [float(item["val_loss"]) for item in history]
    train_f1 = [float(item["train_f1"]) for item in history]
    val_f1 = [float(item["val_f1"]) for item in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, train_loss, label="train_loss", color="#1f77b4", linewidth=2)
    axes[0].plot(epochs, val_loss, label="val_loss", color="#d62728", linewidth=2)
    axes[0].set_title("Binary CE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, train_f1, label="train_f1", color="#2ca02c", linewidth=2)
    axes[1].plot(epochs, val_f1, label="val_f1", color="#9467bd", linewidth=2)
    axes[1].set_title("Teeth Classification F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    curve_path = output_dir / "training_curve.png"
    plt.savefig(curve_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = TeethDataset(cfg, split_name="all")
    train_ds, val_ds = split_dataset(
        dataset,
        val_ratio=args.val_ratio,
        seed=cfg.train.seed,
        split_mode=args.split_mode,
    )
    positive_weight, negative_weight = estimate_class_weights(train_ds)
    train_sampler = make_weighted_sampler(train_ds, positive_weight=positive_weight, negative_weight=negative_weight)
    train_loader = make_loader(train_ds, batch_size=cfg.train.batch_size, shuffle=False, sampler=train_sampler)
    val_loader = make_loader(val_ds, batch_size=cfg.train.batch_size, shuffle=False)

    model = build_model(cfg, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=10,
        min_lr=1e-6,
    )

    epochs = args.epochs if args.epochs is not None else cfg.train.epochs
    output_dir = resolve_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str((output_dir / ".mplconfig").resolve()))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    print(f"project={cfg.project.name}")
    print(f"device={device}")
    print(f"output_dir={output_dir}")
    print(f"dataset_size={len(dataset)} train_size={len(train_ds)} val_size={len(val_ds)}")
    print(f"split_mode={args.split_mode}")
    print(
        f"video_coverage=train:{len({dataset.items[idx]['video_id'] for idx in train_ds.indices})} "
        f"val:{len({dataset.items[idx]['video_id'] for idx in val_ds.indices})}"
    )
    print(f"batch_size={cfg.train.batch_size} epochs={epochs}")
    print(f"audio_root={dataset.audio_root}")
    print(f"label_root={dataset.label_root}")
    print("model_input=geometry80 + audio_window")
    print(f"class_weights=positive:{positive_weight:.4f},negative:{negative_weight:.4f}")
    print("train_sampler=weighted_random_sampler")
    print(
        "label_rule="
        "teeth>0=>1 teeth==0=>0"
    )

    best_f1 = -1.0
    best_path = output_dir / "best.pt"
    history_path = output_dir / "history.csv"
    if history_path.exists():
        history_path.unlink()
    history_rows: list[dict[str, float | int]] = []
    no_improve_epochs = 0

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            positive_weight=positive_weight,
            negative_weight=negative_weight,
            max_batches=args.max_train_batches,
        )
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=None,
            device=device,
            positive_weight=positive_weight,
            negative_weight=negative_weight,
            max_batches=args.max_val_batches,
        )

        print(f"[epoch {epoch:03d}] {format_metrics('train', train_metrics)}")
        print(f"[epoch {epoch:03d}] {format_metrics('val', val_metrics)}")
        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_metrics.loss)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr != prev_lr:
            print(f"lr_scheduler=reduce_on_plateau old_lr={prev_lr:.8f} new_lr={new_lr:.8f}")

        history_row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_metrics.loss,
            "val_loss": val_metrics.loss,
            "train_acc": train_metrics.accuracy,
            "val_acc": val_metrics.accuracy,
            "train_f1": train_metrics.f1,
            "val_f1": val_metrics.f1,
            "train_precision": train_metrics.precision,
            "val_precision": val_metrics.precision,
            "train_recall": train_metrics.recall,
            "val_recall": val_metrics.recall,
            "val_threshold": val_metrics.threshold,
            "val_smooth_acc": val_metrics.smoothed_accuracy,
            "val_smooth_f1": val_metrics.smoothed_f1,
            "lr": new_lr,
        }
        history_rows.append(history_row)
        append_history_row(history_path, history_row)
        render_training_curve(output_dir, history_rows)

        if val_metrics.smoothed_f1 > best_f1 + cfg.train.early_stopping_min_delta:
            best_f1 = val_metrics.smoothed_f1
            no_improve_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "val_f1": val_metrics.f1,
                    "val_smoothed_f1": best_f1,
                    "val_threshold": val_metrics.threshold,
                    "label_rule": "teeth>0=>1 teeth==0=>0",
                    "threshold": val_metrics.threshold,
                },
                best_path,
            )
            print(f"saved_best={best_path}")
        else:
            no_improve_epochs += 1
            print(
                "early_stopping_status="
                f"no_improve_epochs={no_improve_epochs}/{cfg.train.early_stopping_patience}"
            )
            if no_improve_epochs >= cfg.train.early_stopping_patience:
                print(f"early_stopping_triggered=epoch_{epoch:03d}")
                break


if __name__ == "__main__":
    main()
