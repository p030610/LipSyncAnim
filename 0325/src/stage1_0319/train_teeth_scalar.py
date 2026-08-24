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
from .evaluate_ablation_teeth import average_precision_binary, binary_metrics, pearson, roc_auc_score_binary
from .models import TeethScalarRegressor

RUN_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class EpochMetrics:
    loss: float
    mae: float
    mse: float
    corr: float
    auc: float
    ap: float
    f1: float
    best_f1: float
    target_mean: float
    pred_mean: float
    num_batches: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an audio-only teeth scalar regressor.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--audio-root", type=str, default=None)
    parser.add_argument("--landmark-root", type=str, default=None)
    parser.add_argument("--label-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def format_lr_token(value: float) -> str:
    token = f"{value:.0e}".replace("+", "")
    return token.replace("-0", "-").replace("+0", "")


def build_run_suffix(cfg: Config) -> str:
    window_size = int(2 * cfg.data.context_frames + 1)
    audio_mode = str(getattr(cfg.ablation, "audio_mode", "fixed")).lower()
    parts: list[str] = [f"ctx{cfg.data.context_frames}", f"win{window_size}"]
    if audio_mode != "fixed":
        contexts = "-".join(str(int(value)) for value in cfg.ablation.multi_window_contexts)
        parts.extend([audio_mode, f"mw{contexts}"])
        fusion = str(getattr(cfg.model, "audio_fusion", "mean")).lower()
        if fusion != "mean":
            parts.append(f"fusion{fusion}")
    index_ctx = int(getattr(cfg.ablation, "index_audio_context", 0))
    if index_ctx > 0:
        parts.append(f"idxctx{index_ctx}")
    parts.extend(
        [
            f"h{cfg.model.hidden_dim}",
            f"lat{cfg.model.latent_dim}",
            f"bs{cfg.train.batch_size}",
            f"lr{format_lr_token(cfg.train.lr)}",
        ]
    )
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
    return Subset(dataset, perm[val_size:]), Subset(dataset, perm[:val_size])


def make_loader(dataset: Subset, batch_size: int, shuffle: bool, seed: int | None = None) -> DataLoader:
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        collate_fn=stage1_collate,
    )


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: Config, device: torch.device) -> TeethScalarRegressor:
    audio_mode = str(getattr(cfg.ablation, "audio_mode", "fixed")).lower()
    branches = len(getattr(cfg.ablation, "multi_window_contexts", [1, 2, 3])) if audio_mode != "fixed" else 1
    return TeethScalarRegressor(
        feature_dim=cfg.data.feature_dim,
        hidden_dim=cfg.model.hidden_dim,
        latent_dim=cfg.model.latent_dim,
        dropout=cfg.model.dropout,
        audio_fusion=getattr(cfg.model, "audio_fusion", "mean"),
        audio_fusion_branches=branches,
        audio_fusion_hidden_dim=getattr(cfg.model, "audio_fusion_hidden_dim", 0),
    ).to(device)


def run_epoch(
    model: TeethScalarRegressor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    max_batches: int | None,
) -> EpochMetrics:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_examples = 0
    seen_batches = 0
    pred_all: list[np.ndarray] = []
    target_all: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            batch = Stage1Batch(
                audio_window_seq=batch.audio_window_seq.to(device, non_blocking=True),
                coords=batch.coords.to(device, non_blocking=True),
                teeth=batch.teeth.to(device, non_blocking=True),
                class_id=batch.class_id.to(device, non_blocking=True),
                rounded_mask=batch.rounded_mask.to(device, non_blocking=True),
                valid_mask=batch.valid_mask.to(device, non_blocking=True),
            )
            target = batch.teeth.clamp(0.0, 1.0)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(batch.audio_window_seq)
            pred = outputs["score"]
            loss = F.smooth_l1_loss(pred, target)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            batch_size = int(target.shape[0])
            total_loss += float(loss.detach()) * batch_size
            total_examples += batch_size
            seen_batches += 1
            pred_all.append(pred.squeeze(-1).detach().cpu().numpy())
            target_all.append(target.squeeze(-1).detach().cpu().numpy())

    if total_examples == 0:
        return EpochMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    pred_np = np.concatenate(pred_all)
    target_np = np.concatenate(target_all)
    diff = pred_np - target_np
    binary = binary_metrics(target_np, pred_np, threshold=0.5)
    return EpochMetrics(
        loss=total_loss / total_examples,
        mae=float(np.mean(np.abs(diff))),
        mse=float(np.mean(diff**2)),
        corr=pearson(pred_np, target_np),
        auc=roc_auc_score_binary(target_np, pred_np),
        ap=average_precision_binary(target_np, pred_np),
        f1=float(binary["teeth_f1"]),
        best_f1=float(binary["teeth_best_f1"]),
        target_mean=float(target_np.mean()),
        pred_mean=float(pred_np.mean()),
        num_batches=seen_batches,
    )


def format_metrics(split: str, metrics: EpochMetrics) -> str:
    return (
        f"{split}: loss={metrics.loss:.4f} | mae={metrics.mae:.4f} | mse={metrics.mse:.4f} | "
        f"corr={metrics.corr:.4f} | auc={metrics.auc:.4f} | ap={metrics.ap:.4f} | "
        f"f1={metrics.f1:.4f} | best_f1={metrics.best_f1:.4f} | "
        f"target_mean={metrics.target_mean:.4f} | pred_mean={metrics.pred_mean:.4f} | "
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
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [float(item["train_loss"]) for item in history], label="train_loss", linewidth=2)
    axes[0].plot(epochs, [float(item["val_loss"]) for item in history], label="val_loss", linewidth=2)
    axes[0].set_title("Teeth Scalar SmoothL1")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()
    axes[1].plot(epochs, [float(item["val_mae"]) for item in history], label="val_mae", linewidth=2)
    axes[1].plot(epochs, [float(item["val_corr"]) for item in history], label="val_corr", linewidth=2)
    axes[1].plot(epochs, [float(item["val_auc"]) for item in history], label="val_auc", linewidth=2)
    axes[1].set_title("Validation Scalar Metrics")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_curve.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.audio_root is not None:
        cfg.data.audio_root = args.audio_root
    if args.landmark_root is not None:
        cfg.data.landmark_root = args.landmark_root
    if args.label_path is not None:
        cfg.ablation.label_path = args.label_path
    if args.output_dir is not None:
        cfg.project.output_dir = args.output_dir

    set_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Stage1Dataset(cfg, split_name="all")
    train_ds, val_ds = split_dataset(dataset, val_ratio=args.val_ratio, seed=cfg.train.seed)
    train_loader = make_loader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, seed=cfg.train.seed)
    val_loader = make_loader(val_ds, batch_size=cfg.train.batch_size, shuffle=False)

    model = build_model(cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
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
    print(f"audio_mode={cfg.ablation.audio_mode} audio_fusion={getattr(cfg.model, 'audio_fusion', 'mean')}")
    print("target=continuous teeth scalar; geometry model is not part of this graph")

    best_val = float("inf")
    best_path = output_dir / "best.pt"
    history_path = output_dir / "history.csv"
    if history_path.exists():
        history_path.unlink()
    history_rows: list[dict[str, float | int]] = []
    no_improve_epochs = 0

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, args.max_train_batches)
        val_metrics = run_epoch(model, val_loader, None, device, args.max_val_batches)
        print(f"[epoch {epoch:03d}] {format_metrics('train', train_metrics)}")
        print(f"[epoch {epoch:03d}] {format_metrics('val', val_metrics)}")

        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_metrics.mae)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr != prev_lr:
            print(f"lr_scheduler=reduce_on_plateau old_lr={prev_lr:.8f} new_lr={new_lr:.8f}")

        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_metrics.loss,
            "val_loss": val_metrics.loss,
            "train_mae": train_metrics.mae,
            "val_mae": val_metrics.mae,
            "train_mse": train_metrics.mse,
            "val_mse": val_metrics.mse,
            "train_corr": train_metrics.corr,
            "val_corr": val_metrics.corr,
            "train_auc": train_metrics.auc,
            "val_auc": val_metrics.auc,
            "train_ap": train_metrics.ap,
            "val_ap": val_metrics.ap,
            "train_best_f1": train_metrics.best_f1,
            "val_best_f1": val_metrics.best_f1,
            "lr": new_lr,
        }
        history_rows.append(row)
        append_history_row(history_path, row)
        render_training_curve(output_dir, history_rows)

        if val_metrics.mae < best_val - cfg.train.early_stopping_min_delta:
            best_val = val_metrics.mae
            no_improve_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "val_mae": best_val,
                    "model_type": "teeth_scalar_regressor",
                    "target": "continuous_teeth_scalar",
                },
                best_path,
            )
            print(f"saved_best={best_path}")
        else:
            no_improve_epochs += 1
            print(f"early_stopping_status=no_improve_epochs={no_improve_epochs}/{cfg.train.early_stopping_patience}")
            if no_improve_epochs >= cfg.train.early_stopping_patience:
                print(f"early_stopping_triggered=epoch_{epoch:03d}")
                break


if __name__ == "__main__":
    main()
