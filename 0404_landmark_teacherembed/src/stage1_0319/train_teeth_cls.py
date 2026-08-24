from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .config import Config, load_config
from .dataset import Stage1Batch, Stage1Dataset, stage1_collate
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
    num_batches: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train teeth score binary classifier from audio.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for config.train.epochs")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.1)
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


def split_dataset(dataset: Stage1Dataset, val_ratio: float, seed: int) -> tuple[Subset, Subset]:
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


def make_loader(dataset: Subset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=stage1_collate,
    )


def build_model(cfg: Config, device: torch.device) -> TeethScoreClassifier:
    return TeethScoreClassifier(
        feature_dim=cfg.data.feature_dim,
        hidden_dim=cfg.model.hidden_dim,
        latent_dim=cfg.model.latent_dim,
        dropout=cfg.model.dropout,
    ).to(device)


def extract_binary_teeth(teeth: torch.Tensor) -> torch.Tensor:
    return (teeth > 0).to(torch.float32)


def estimate_class_weights(dataset: Subset) -> tuple[float, float]:
    positives = 0
    negatives = 0
    for idx in dataset.indices:
        label = float(dataset.dataset.items[idx]["teeth"][0])  # type: ignore[attr-defined]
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

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            batch = Stage1Batch(
                audio_window_seq=batch.audio_window_seq.to(device, non_blocking=True),
                coords=batch.coords.to(device, non_blocking=True),
                teeth=batch.teeth.to(device, non_blocking=True),
                valid_mask=batch.valid_mask.to(device, non_blocking=True),
            )
            target = extract_binary_teeth(batch.teeth)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(batch.audio_window_seq)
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

    if total_examples == 0:
        return EpochMetrics(
            loss=0.0,
            accuracy=0.0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            positive_rate=0.0,
            pred_positive_rate=0.0,
            num_batches=0,
        )

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    accuracy = total_correct / total_examples
    positive_rate = total_positive / total_examples
    pred_positive_rate = total_pred_positive / total_examples

    return EpochMetrics(
        loss=total_loss / total_examples,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        positive_rate=positive_rate,
        pred_positive_rate=pred_positive_rate,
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

    dataset = Stage1Dataset(cfg, split_name="all")
    train_ds, val_ds = split_dataset(dataset, val_ratio=args.val_ratio, seed=cfg.train.seed)
    train_loader = make_loader(train_ds, batch_size=cfg.train.batch_size, shuffle=True)
    val_loader = make_loader(val_ds, batch_size=cfg.train.batch_size, shuffle=False)
    positive_weight, negative_weight = estimate_class_weights(train_ds)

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
    print(f"batch_size={cfg.train.batch_size} epochs={epochs}")
    print(f"audio_root={dataset.audio_root}")
    print(f"landmark_root={dataset.landmark_root}")
    print(f"class_weights=positive:{positive_weight:.4f},negative:{negative_weight:.4f}")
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
            "lr": new_lr,
        }
        history_rows.append(history_row)
        append_history_row(history_path, history_row)
        render_training_curve(output_dir, history_rows)

        if val_metrics.f1 > best_f1 + cfg.train.early_stopping_min_delta:
            best_f1 = val_metrics.f1
            no_improve_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "val_f1": best_f1,
                    "label_rule": "teeth>0=>1 teeth==0=>0",
                    "threshold": 0.5,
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
