from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import PoseAwareRoiDataset
from .losses import psnr_from_mse, weighted_charbonnier_loss
from .losses_v2 import VggPerceptualLoss, high_frequency_loss, laplacian_pyramid_loss, masked_gradient_loss
from .model_v2 import PoseAwareRoiGeneratorV2


@dataclass
class TrainV2Config:
    roi_root: str = "/home/ubuntu/data/lipsync/processed/Image"
    geometry_root: str = "/home/ubuntu/data/lipsync/processed/frontalized_facial81_with_only_trainsets"
    pose_root: str = "/home/ubuntu/data/lipsync/processed/pose"
    split_path: str = "/home/ubuntu/LipSyncAnim/0325/runs/roi_train_a3_arch_plus_independent_teeth_scalar/roi_av_clip_split_v1.json"
    out_dir: str = "/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v2"
    image_size: int = 192
    base_channels: int = 64
    detail_channels: int = 48
    detail_blocks: int = 4
    residual_scale: float = 0.16
    batch_size: int = 12
    num_workers: int = 4
    prefetch_factor: int = 2
    epochs: int = 60
    lr: float = 1e-4
    detail_lr_multiplier: float = 1.5
    weight_decay: float = 1e-2
    lambda_recon: float = 1.0
    lambda_coarse: float = 0.20
    lambda_edge: float = 0.12
    lambda_laplacian: float = 0.30
    lambda_high_frequency: float = 0.20
    lambda_perceptual: float = 0.0
    laplacian_levels: int = 3
    laplacian_high_weight: float = 1.6
    mouth_weight: float = 2.5
    teeth_weight: float = 2.0
    seed: int = 42
    max_train_samples: int = 0
    max_val_samples: int = 0
    allow_missing_pose: bool = False
    save_every: int = 10
    v1_init_checkpoint: str = ""
    freeze_coarse: bool = False
    freeze_coarse_epochs: int = 0
    best_metric: str = "loss"
    best_mode: str = "min"
    amp: bool = False
    amp_dtype: str = "fp16"
    channels_last: bool = False
    matmul_precision: str = "high"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(cfg: TrainV2Config, split_name: str) -> DataLoader:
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
    loader_kwargs = {
        "batch_size": cfg.batch_size,
        "shuffle": split_name == "train",
        "num_workers": cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": split_name == "train",
    }
    if cfg.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = cfg.prefetch_factor
    return DataLoader(
        ds,
        **loader_kwargs,
    )


def set_coarse_trainable(model: PoseAwareRoiGeneratorV2, trainable: bool) -> None:
    for param in model.coarse.parameters():
        param.requires_grad_(trainable)


def load_v1_into_coarse(model: PoseAwareRoiGeneratorV2, checkpoint_path: str, device: torch.device) -> None:
    if not checkpoint_path:
        return
    path = Path(checkpoint_path)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.coarse.load_state_dict(state, strict=False)
    print(f"loaded_v1_coarse={path}")
    print(f"coarse_missing_keys={len(missing)} coarse_unexpected_keys={len(unexpected)}")


def build_detail_mask(out: dict[str, torch.Tensor]) -> torch.Tensor:
    return (out["mouth_mask"] * 1.25 + out["teeth_map"] * 1.75).clamp(0.0, 1.0)


def gradient_metrics(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    pred_grad = pred_dx.abs().mean() + pred_dy.abs().mean()
    target_grad = target_dx.abs().mean() + target_dy.abs().mean()
    grad_l1 = (pred_dx - target_dx).abs().mean() + (pred_dy - target_dy).abs().mean()
    return pred_grad, target_grad, grad_l1


def autocast_context(device: torch.device, cfg: TrainV2Config):
    if not cfg.amp or device.type != "cuda":
        return nullcontext()
    dtype = torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def save_preview(path: Path, batch: dict[str, torch.Tensor], out: dict[str, torch.Tensor], max_items: int = 4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ref = batch["reference"].detach().cpu().clamp(0, 1)
    target = batch["target"].detach().cpu().clamp(0, 1)
    coarse = out["coarse_rgb"].detach().cpu().clamp(0, 1)
    pred = out["rgb"].detach().cpu().clamp(0, 1)
    rows = []
    for i in range(min(max_items, pred.shape[0])):
        tiles = []
        for tensor in [ref[i], coarse[i], pred[i], target[i]]:
            arr = (tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            tiles.append(Image.fromarray(arr))
        row = Image.new("RGB", (tiles[0].width * 4, tiles[0].height), "white")
        for j, tile in enumerate(tiles):
            row.paste(tile, (j * tile.width, 0))
        rows.append(row)
    canvas = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)), "white")
    for i, row in enumerate(rows):
        canvas.paste(row, (0, i * row.height))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "reference | coarse | v2 refined | target", fill=(255, 255, 255))
    canvas.save(path)


def run_epoch(
    model: PoseAwareRoiGeneratorV2,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    cfg: TrainV2Config,
    perceptual: VggPerceptualLoss | None,
    scaler: torch.amp.GradScaler | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    if perceptual is not None:
        perceptual.eval()

    totals = {
        "loss": 0.0,
        "recon": 0.0,
        "coarse": 0.0,
        "edge": 0.0,
        "laplacian": 0.0,
        "high_frequency": 0.0,
        "perceptual": 0.0,
        "mse": 0.0,
        "pred_gradient": 0.0,
        "gt_gradient": 0.0,
        "gradient_l1": 0.0,
    }
    total_count = 0

    desc = "train_v2" if training else "val_v2"
    for batch in tqdm(loader, desc=desc, leave=False):
        reference = batch["reference"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        if cfg.channels_last and device.type == "cuda":
            reference = reference.contiguous(memory_format=torch.channels_last)
            target = target.contiguous(memory_format=torch.channels_last)
        geometry = batch["geometry"].to(device, non_blocking=True)
        pose = batch["pose"].to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            with autocast_context(device, cfg):
                out = model(reference, geometry, pose)

            pred = out["rgb"].float()
            coarse = out["coarse_rgb"].float()
            target_f = target.float()
            out["mouth_mask"] = out["mouth_mask"].float()
            out["teeth_map"] = out["teeth_map"].float()
            detail_mask = build_detail_mask(out).float()

            loss_recon = weighted_charbonnier_loss(
                pred,
                target_f,
                out["mouth_mask"],
                out["teeth_map"],
                mouth_weight=cfg.mouth_weight,
                teeth_weight=cfg.teeth_weight,
            )
            loss_coarse = weighted_charbonnier_loss(
                coarse,
                target_f,
                out["mouth_mask"],
                out["teeth_map"],
                mouth_weight=cfg.mouth_weight,
                teeth_weight=cfg.teeth_weight,
            )
            loss_edge = masked_gradient_loss(pred, target_f, detail_mask)
            loss_lap = laplacian_pyramid_loss(
                pred,
                target_f,
                mask=detail_mask,
                levels=cfg.laplacian_levels,
                high_weight=cfg.laplacian_high_weight,
            )
            loss_hf = high_frequency_loss(pred, target_f, mask=detail_mask)
            loss_perc = pred.new_tensor(0.0)
            if perceptual is not None and cfg.lambda_perceptual > 0:
                with autocast_context(device, cfg):
                    loss_perc = perceptual(pred, target_f).float()
            pred_grad, target_grad, grad_l1 = gradient_metrics(pred, target_f)

            loss = (
                cfg.lambda_recon * loss_recon
                + cfg.lambda_coarse * loss_coarse
                + cfg.lambda_edge * loss_edge
                + cfg.lambda_laplacian * loss_lap
                + cfg.lambda_high_frequency * loss_hf
                + cfg.lambda_perceptual * loss_perc
            )

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

        bsz = target.shape[0]
        totals["loss"] += float(loss.detach()) * bsz
        totals["recon"] += float(loss_recon.detach()) * bsz
        totals["coarse"] += float(loss_coarse.detach()) * bsz
        totals["edge"] += float(loss_edge.detach()) * bsz
        totals["laplacian"] += float(loss_lap.detach()) * bsz
        totals["high_frequency"] += float(loss_hf.detach()) * bsz
        totals["perceptual"] += float(loss_perc.detach()) * bsz
        totals["mse"] += float(F.mse_loss(pred.detach(), target_f, reduction="mean")) * bsz
        totals["pred_gradient"] += float(pred_grad.detach()) * bsz
        totals["gt_gradient"] += float(target_grad.detach()) * bsz
        totals["gradient_l1"] += float(grad_l1.detach()) * bsz
        total_count += bsz

    metrics = {key: value / max(total_count, 1) for key, value in totals.items()}
    metrics["psnr"] = psnr_from_mse(metrics["mse"])
    metrics["gradient_ratio"] = metrics["pred_gradient"] / max(metrics["gt_gradient"], 1e-12)
    return metrics


def save_checkpoint(path: Path, model: PoseAwareRoiGeneratorV2, cfg: TrainV2Config, epoch: int, metrics: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(cfg),
            "epoch": int(epoch),
            "metrics": metrics,
            "stage": "pose_aware_roi_generator_v2",
        },
        path,
    )


def parse_args() -> TrainV2Config:
    parser = argparse.ArgumentParser(description="Train V2 pose-aware ROI generator with detail enhancer and high-frequency losses.")
    for field, value in asdict(TrainV2Config()).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(arg, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(arg, type=type(value), default=value)
    args = parser.parse_args()
    return TrainV2Config(**vars(args))


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(cfg, "train")
    val_loader = make_loader(cfg, "val")

    model = PoseAwareRoiGeneratorV2(
        image_size=cfg.image_size,
        base_channels=cfg.base_channels,
        detail_channels=cfg.detail_channels,
        detail_blocks=cfg.detail_blocks,
        residual_scale=cfg.residual_scale,
    ).to(device)
    if cfg.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    load_v1_into_coarse(model, cfg.v1_init_checkpoint, device)

    if cfg.freeze_coarse:
        set_coarse_trainable(model, False)
        optimizer_params = [{"params": model.detail.parameters(), "lr": cfg.lr * cfg.detail_lr_multiplier}]
    else:
        optimizer_params = [
            {"params": model.coarse.parameters(), "lr": cfg.lr},
            {"params": model.detail.parameters(), "lr": cfg.lr * cfg.detail_lr_multiplier},
        ]
    optimizer = torch.optim.AdamW(optimizer_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    perceptual = VggPerceptualLoss().to(device) if cfg.lambda_perceptual > 0 else None
    if perceptual is not None and cfg.channels_last and device.type == "cuda":
        perceptual = perceptual.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg.amp and cfg.amp_dtype == "fp16" and device.type == "cuda"))
    best_score = -float("inf") if cfg.best_mode == "max" else float("inf")
    best_loss = float("inf")
    history: list[dict[str, object]] = []

    print(f"device={device} train_samples={len(train_loader.dataset)} val_samples={len(val_loader.dataset)}")
    for epoch in range(1, cfg.epochs + 1):
        coarse_trainable = (not cfg.freeze_coarse) and epoch > cfg.freeze_coarse_epochs
        set_coarse_trainable(model, coarse_trainable)
        train_metrics = run_epoch(model, train_loader, optimizer, device, cfg, perceptual, scaler)
        val_metrics = run_epoch(model, val_loader, None, device, cfg, perceptual, None)
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics, "coarse_trainable": coarse_trainable}
        history.append(row)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"epoch={epoch:03d} train_loss={train_metrics['loss']:.6f} "
            f"val_loss={val_metrics['loss']:.6f} val_psnr={val_metrics['psnr']:.2f} "
            f"val_hf={val_metrics['high_frequency']:.6f} val_grad_ratio={val_metrics['gradient_ratio']:.3f}"
        )

        if cfg.best_metric not in val_metrics:
            raise KeyError(f"best_metric={cfg.best_metric!r} is not available. Available: {sorted(val_metrics)}")
        score = float(val_metrics[cfg.best_metric])
        improved = score > best_score if cfg.best_mode == "max" else score < best_score
        if improved:
            best_score = score
            save_checkpoint(out_dir / "checkpoint_best.pth", model, cfg, epoch, val_metrics)
        if val_metrics["loss"] < best_loss:
            best_loss = float(val_metrics["loss"])
            save_checkpoint(out_dir / "checkpoint_best_loss.pth", model, cfg, epoch, val_metrics)

        if epoch % max(1, cfg.save_every) == 0 or epoch == cfg.epochs:
            save_checkpoint(out_dir / f"checkpoint_epoch_{epoch:03d}.pth", model, cfg, epoch, val_metrics)
            batch = next(iter(val_loader))
            model.eval()
            with torch.inference_mode():
                out = model(
                    batch["reference"].to(device),
                    batch["geometry"].to(device),
                    batch["pose"].to(device),
                )
            save_preview(out_dir / "previews" / f"epoch_{epoch:03d}.jpg", batch, out)


if __name__ == "__main__":
    main()
