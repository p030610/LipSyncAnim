from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import PoseAwareRoiDataset
from .losses import edge_loss, psnr_from_mse, weighted_charbonnier_loss
from .model import PoseAwareRoiGenerator


@dataclass
class TrainConfig:
    roi_root: str = "/home/ubuntu/data/lipsync/processed/Image"
    geometry_root: str = "/home/ubuntu/data/lipsync/processed/frontalized_facial81_with_only_trainsets"
    pose_root: str = "/home/ubuntu/data/lipsync/processed/pose"
    split_path: str = "/home/ubuntu/LipSyncAnim/0325/runs/roi_train_a3_arch_plus_independent_teeth_scalar/roi_av_clip_split_v1.json"
    out_dir: str = "/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v1"
    image_size: int = 192
    base_channels: int = 64
    batch_size: int = 16
    num_workers: int = 4
    epochs: int = 60
    lr: float = 1e-4
    weight_decay: float = 1e-2
    lambda_edge: float = 0.15
    mouth_weight: float = 2.0
    teeth_weight: float = 1.0
    seed: int = 42
    max_train_samples: int = 0
    max_val_samples: int = 0
    allow_missing_pose: bool = True
    save_every: int = 10


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(cfg: TrainConfig, split_name: str) -> DataLoader:
    max_samples = cfg.max_train_samples if split_name == "train" else cfg.max_val_samples
    ds = PoseAwareRoiDataset(
        roi_root=cfg.roi_root,
        geometry_root=cfg.geometry_root,
        pose_root=cfg.pose_root,
        split_path=cfg.split_path,
        split_name=split_name,
        image_size=cfg.image_size,
        allow_missing_pose=cfg.allow_missing_pose,
        max_samples=max_samples,
    )
    return DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=(split_name == "train"),
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(split_name == "train"),
    )


def save_preview(path: Path, batch: dict[str, torch.Tensor], pred: torch.Tensor, max_items: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ref = batch["reference"].detach().cpu().clamp(0, 1)
    target = batch["target"].detach().cpu().clamp(0, 1)
    pred = pred.detach().cpu().clamp(0, 1)
    rows = []
    for i in range(min(max_items, pred.shape[0])):
        tiles = []
        for tensor in [ref[i], pred[i], target[i]]:
            arr = (tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            tiles.append(Image.fromarray(arr))
        row = Image.new("RGB", (tiles[0].width * 3, tiles[0].height), "white")
        for j, tile in enumerate(tiles):
            row.paste(tile, (j * tile.width, 0))
        rows.append(row)
    canvas = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)), "white")
    for i, row in enumerate(rows):
        canvas.paste(row, (0, i * row.height))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "reference | prediction | target", fill=(255, 255, 255))
    canvas.save(path)


def run_epoch(
    model: PoseAwareRoiGenerator,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    cfg: TrainConfig,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_l1 = 0.0
    total_edge = 0.0
    total_mse = 0.0
    total_count = 0

    desc = "train" if training else "val"
    for batch in tqdm(loader, desc=desc, leave=False):
        reference = batch["reference"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        geometry = batch["geometry"].to(device, non_blocking=True)
        pose = batch["pose"].to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            out = model(reference, geometry, pose)
            pred = out["rgb"]
            loss_l1 = weighted_charbonnier_loss(
                pred,
                target,
                out["mouth_mask"],
                out["teeth_map"],
                mouth_weight=cfg.mouth_weight,
                teeth_weight=cfg.teeth_weight,
            )
            loss_edge = edge_loss(pred, target)
            loss = loss_l1 + cfg.lambda_edge * loss_edge

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        bsz = target.shape[0]
        total_loss += float(loss.detach()) * bsz
        total_l1 += float(loss_l1.detach()) * bsz
        total_edge += float(loss_edge.detach()) * bsz
        total_mse += float(F.mse_loss(pred.detach(), target, reduction="mean")) * bsz
        total_count += bsz

    mean_mse = total_mse / max(total_count, 1)
    return {
        "loss": total_loss / max(total_count, 1),
        "weighted_l1": total_l1 / max(total_count, 1),
        "edge": total_edge / max(total_count, 1),
        "mse": mean_mse,
        "psnr": psnr_from_mse(mean_mse),
    }


def save_checkpoint(path: Path, model: PoseAwareRoiGenerator, cfg: TrainConfig, epoch: int, metrics: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(cfg),
            "epoch": int(epoch),
            "metrics": metrics,
            "stage": "pose_aware_roi_generator",
        },
        path,
    )


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a new pose-aware ROI generator.")
    for field, value in asdict(TrainConfig()).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(arg, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(arg, type=type(value), default=value)
    args = parser.parse_args()
    return TrainConfig(**vars(args))


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(cfg, "train")
    val_loader = make_loader(cfg, "val")

    model = PoseAwareRoiGenerator(image_size=cfg.image_size, base_channels=cfg.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_val = float("inf")
    history: list[dict[str, object]] = []

    print(f"device={device} train_samples={len(train_loader.dataset)} val_samples={len(val_loader.dataset)}")
    for epoch in range(1, cfg.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, cfg)
        val_metrics = run_epoch(model, val_loader, None, device, cfg)
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(row)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"epoch={epoch:03d} train_loss={train_metrics['loss']:.6f} val_loss={val_metrics['loss']:.6f} val_psnr={val_metrics['psnr']:.2f}")

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            save_checkpoint(out_dir / "checkpoint_best.pth", model, cfg, epoch, val_metrics)

        if epoch % max(1, cfg.save_every) == 0 or epoch == cfg.epochs:
            save_checkpoint(out_dir / f"checkpoint_epoch_{epoch:03d}.pth", model, cfg, epoch, val_metrics)
            batch = next(iter(val_loader))
            model.eval()
            with torch.inference_mode():
                pred = model(
                    batch["reference"].to(device),
                    batch["geometry"].to(device),
                    batch["pose"].to(device),
                )["rgb"]
            save_preview(out_dir / "previews" / f"epoch_{epoch:03d}.jpg", batch, pred)


if __name__ == "__main__":
    main()
