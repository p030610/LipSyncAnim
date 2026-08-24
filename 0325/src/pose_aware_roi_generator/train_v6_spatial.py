from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tqdm import tqdm

from .losses_v2 import VggPerceptualLoss, high_frequency_loss, laplacian_pyramid_loss, masked_gradient_loss
from .model_v6_spatial import SpatialGeometryConditionedDINetGenerator, load_v5_weights
from .train_v3 import make_loader, seed_everything
from .train_v5_dinet import TrainV5Config, deformation_regularizer, masked_charbonnier


@dataclass
class TrainV6SpatialConfig(TrainV5Config):
    out_dir: str = "/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v6_spatial"
    epochs: int = 30
    geometry_sigma: float = 2.4
    geometry_scale: float = 0.92
    spatial_gain_init: float = 0.15
    geometry_noise_std: float = 0.01
    teeth_noise_std: float = 0.03
    lambda_geometry_bce: float = 0.8
    lambda_geometry_dice: float = 1.0
    lambda_geometry_rgb: float = 1.0
    geometry_support_dilate: int = 5
    init_v5_checkpoint: str = ""
    best_metric: str = "loss"
    best_mode: str = "min"


def autocast_context(device: torch.device, cfg: TrainV6SpatialConfig):
    if not cfg.amp or device.type != "cuda":
        return nullcontext()
    dtype = torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    intersection = (probability * target).sum(dim=(1, 2, 3))
    denominator = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)).mean()


def balanced_geometry_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    positive = target.sum().clamp_min(1.0)
    negative = (1.0 - target).sum().clamp_min(1.0)
    positive_weight = (negative / positive).clamp(1.0, 20.0).detach()
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=positive_weight)


def lip_iou(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = torch.sigmoid(logits) >= 0.5
    truth = target >= 0.5
    intersection = (prediction & truth).sum(dim=(1, 2, 3)).float()
    union = (prediction | truth).sum(dim=(1, 2, 3)).float().clamp_min(1.0)
    return (intersection / union).mean()


def perturb_geometry(geometry: torch.Tensor, cfg: TrainV6SpatialConfig) -> torch.Tensor:
    if cfg.geometry_noise_std <= 0 and cfg.teeth_noise_std <= 0:
        return geometry
    noisy = geometry.clone()
    if cfg.geometry_noise_std > 0:
        noisy[:, :80] += torch.randn_like(noisy[:, :80]) * float(cfg.geometry_noise_std)
    if cfg.teeth_noise_std > 0:
        noisy[:, 80:81] += torch.randn_like(noisy[:, 80:81]) * float(cfg.teeth_noise_std)
        noisy[:, 80:81].clamp_(0.0, 1.0)
    return noisy


def save_preview(path: Path, batch: dict[str, torch.Tensor], out: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    target_mask = out["target_geometry_lip_mask"]
    tensors = [
        out["masked_source"],
        batch["reference"],
        out["geometry_outer_heat"].repeat(1, 3, 1, 1),
        target_mask.repeat(1, 3, 1, 1),
        out["predicted_lip_mask"].repeat(1, 3, 1, 1),
        out["synthesis_rgb"],
        out["rgb"],
        batch["target"],
    ]
    labels = "masked source | reference | geometry edges | geometry lip target | predicted lip | synthesis | V6 ROI | target"
    rows: list[Image.Image] = []
    for index in range(min(4, out["rgb"].shape[0])):
        tiles = []
        for tensor in tensors:
            value = tensor[index].detach().float().cpu().clamp(0, 1)
            value = F.interpolate(value[None], size=batch["target"].shape[-2:], mode="bilinear", align_corners=False)[0]
            tiles.append(Image.fromarray(np.uint8(value.permute(1, 2, 0).numpy() * 255)))
        row = Image.new("RGB", (tiles[0].width * len(tiles), tiles[0].height), "black")
        for tile_index, value in enumerate(tiles):
            row.paste(value, (tile_index * value.width, 0))
        rows.append(row)
    canvas = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)), "black")
    for row_index, row in enumerate(rows):
        canvas.paste(row, (0, row_index * row.height))
    ImageDraw.Draw(canvas).text((8, 8), labels, fill=(255, 255, 255))
    canvas.save(path)


def run_epoch(
    model: SpatialGeometryConditionedDINetGenerator,
    loader,
    optimizer,
    device: torch.device,
    cfg: TrainV6SpatialConfig,
    perceptual: VggPerceptualLoss | None,
    scaler: torch.amp.GradScaler | None,
) -> tuple[dict[str, float], tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None]:
    training = optimizer is not None
    model.train(training)
    if perceptual is not None:
        perceptual.eval()
    names = [
        "loss", "recon", "hole", "edge", "laplacian", "high_frequency", "perceptual",
        "outside", "alpha_sparse", "confidence_sparse", "deformation", "geometry_bce",
        "geometry_dice", "geometry_rgb", "lip_iou", "mse",
    ]
    totals = {name: 0.0 for name in names}
    total_count = 0
    preview = None

    for batch in tqdm(loader, desc="train_v6" if training else "val_v6", leave=False):
        target = batch["target"].to(device, non_blocking=True)
        reference = batch["reference"].to(device, non_blocking=True)
        geometry = batch["geometry"].to(device, non_blocking=True)
        pose = batch["pose"].to(device, non_blocking=True)
        if cfg.channels_last and device.type == "cuda":
            target = target.contiguous(memory_format=torch.channels_last)
            reference = reference.contiguous(memory_format=torch.channels_last)
        geometry_input = perturb_geometry(geometry, cfg) if training else geometry

        with torch.set_grad_enabled(training):
            with autocast_context(device, cfg):
                out = model(target, reference, geometry_input, pose)
                with torch.no_grad():
                    target_raster = model.rasterizer(geometry.float(), pose.float())
                target_lip = target_raster["lip_mask"].to(dtype=out["rgb"].dtype)
                out["target_geometry_lip_mask"] = target_lip

            pred = out["rgb"].float()
            synthesis = out["synthesis_rgb"].float()
            target_f = target.float()
            hole = out["hole_mask"].float()
            outer = F.max_pool2d(hole, kernel_size=cfg.feather_radius * 2 + 1, stride=1, padding=cfg.feather_radius)
            outside = 1.0 - outer
            target_lip_f = target_lip.float()
            geometry_support = F.max_pool2d(
                target_lip_f,
                kernel_size=cfg.geometry_support_dilate * 2 + 1,
                stride=1,
                padding=cfg.geometry_support_dilate,
            )

            loss_recon = masked_charbonnier(pred, target_f, torch.ones_like(hole))
            loss_hole = masked_charbonnier(synthesis, target_f, hole)
            loss_edge = masked_gradient_loss(pred, target_f, outer)
            loss_lap = laplacian_pyramid_loss(
                pred, target_f, mask=outer, levels=cfg.laplacian_levels, high_weight=cfg.laplacian_high_weight
            )
            loss_hf = high_frequency_loss(pred, target_f, mask=outer)
            loss_perc = pred.new_tensor(0.0)
            if perceptual is not None and cfg.lambda_perceptual > 0:
                with autocast_context(device, cfg):
                    loss_perc = perceptual(pred, target_f).float()
            loss_outside = masked_charbonnier(pred, target_f, outside)
            loss_alpha_sparse = (out["learned_alpha"].float() * outside).mean()
            confidence_outside = F.interpolate(outside, size=out["feature_confidence"].shape[-2:], mode="nearest")
            loss_confidence_sparse = (out["feature_confidence"].float() * confidence_outside).mean()
            loss_deformation = deformation_regularizer(out)
            loss_geometry_bce = balanced_geometry_bce(out["predicted_lip_logits"].float(), target_lip_f)
            loss_geometry_dice = dice_loss(out["predicted_lip_logits"].float(), target_lip_f)
            loss_geometry_rgb = masked_charbonnier(synthesis, target_f, geometry_support)
            current_iou = lip_iou(out["predicted_lip_logits"].detach().float(), target_lip_f)

            loss = (
                cfg.lambda_recon * loss_recon
                + cfg.lambda_hole * loss_hole
                + cfg.lambda_edge * loss_edge
                + cfg.lambda_laplacian * loss_lap
                + cfg.lambda_high_frequency * loss_hf
                + cfg.lambda_perceptual * loss_perc
                + cfg.lambda_outside * loss_outside
                + cfg.lambda_alpha_sparse * loss_alpha_sparse
                + cfg.lambda_confidence_sparse * loss_confidence_sparse
                + cfg.lambda_deformation * loss_deformation
                + cfg.lambda_geometry_bce * loss_geometry_bce
                + cfg.lambda_geometry_dice * loss_geometry_dice
                + cfg.lambda_geometry_rgb * loss_geometry_rgb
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

        values = {
            "loss": loss, "recon": loss_recon, "hole": loss_hole, "edge": loss_edge,
            "laplacian": loss_lap, "high_frequency": loss_hf, "perceptual": loss_perc,
            "outside": loss_outside, "alpha_sparse": loss_alpha_sparse,
            "confidence_sparse": loss_confidence_sparse, "deformation": loss_deformation,
            "geometry_bce": loss_geometry_bce, "geometry_dice": loss_geometry_dice,
            "geometry_rgb": loss_geometry_rgb, "lip_iou": current_iou,
            "mse": F.mse_loss(pred.detach(), target_f),
        }
        batch_size = target.shape[0]
        for name, value in values.items():
            totals[name] += float(value.detach()) * batch_size
        total_count += batch_size
        if preview is None:
            preview_out = {key: value.detach().cpu() for key, value in out.items() if torch.is_tensor(value)}
            preview = (batch, preview_out)

    metrics = {name: value / max(1, total_count) for name, value in totals.items()}
    metrics["psnr"] = -10.0 * float(np.log10(max(metrics["mse"], 1e-12)))
    return metrics, preview


def save_checkpoint(path: Path, model, optimizer, scaler, cfg, epoch: int, metrics: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": asdict(cfg),
            "epoch": epoch,
            "metrics": metrics,
            "stage": "pose_aware_roi_generator_v6_spatial",
        },
        path,
    )


def parse_args() -> TrainV6SpatialConfig:
    parser = argparse.ArgumentParser(description="Train V6 DINet with explicit spatial geometry conditioning.")
    for field, value in asdict(TrainV6SpatialConfig()).items():
        argument = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(argument, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(argument, type=type(value), default=value)
    return TrainV6SpatialConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    output_dir = Path(cfg.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(cfg, "train")
    val_loader = make_loader(cfg, "val")
    model = SpatialGeometryConditionedDINetGenerator(
        image_size=cfg.image_size,
        base_channels=cfg.base_channels,
        hole_width_ratio=cfg.hole_width_ratio,
        hole_height_ratio=cfg.hole_height_ratio,
        hole_center_y_ratio=cfg.hole_center_y_ratio,
        feather_radius=cfg.feather_radius,
        geometry_sigma=cfg.geometry_sigma,
        geometry_scale=cfg.geometry_scale,
        spatial_gain_init=cfg.spatial_gain_init,
    ).to(device)
    if cfg.init_v5_checkpoint:
        missing, unexpected = load_v5_weights(model, cfg.init_v5_checkpoint, device)
        print(f"initialized_from_v5={cfg.init_v5_checkpoint}")
        print(f"v5_missing_keys={len(missing)} v5_unexpected_keys={len(unexpected)}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(cfg.amp and cfg.amp_dtype == "fp16" and device.type == "cuda")
    )
    start_epoch = 1
    if cfg.resume_checkpoint:
        payload = torch.load(cfg.resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        if "scaler" in payload:
            scaler.load_state_dict(payload["scaler"])
        start_epoch = int(payload.get("epoch", 0)) + 1
    if cfg.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    perceptual = VggPerceptualLoss().to(device).eval() if cfg.lambda_perceptual > 0 else None
    history_path = output_dir / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    prior = [float(row["val"][cfg.best_metric]) for row in history if cfg.best_metric in row.get("val", {})]
    best = (min(prior) if cfg.best_mode == "min" else max(prior)) if prior else (
        float("inf") if cfg.best_mode == "min" else -float("inf")
    )
    print(f"device={device} train_samples={len(train_loader.dataset)} val_samples={len(val_loader.dataset)}")

    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics, _ = run_epoch(model, train_loader, optimizer, device, cfg, perceptual, scaler)
        val_metrics, preview = run_epoch(model, val_loader, None, device, cfg, perceptual, None)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        score = float(val_metrics[cfg.best_metric])
        improved = score < best if cfg.best_mode == "min" else score > best
        if improved:
            best = score
            save_checkpoint(output_dir / "checkpoint_best.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        save_checkpoint(output_dir / "checkpoint_last.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        if epoch % max(1, cfg.save_every) == 0 or epoch == cfg.epochs:
            save_checkpoint(output_dir / f"checkpoint_epoch_{epoch:03d}.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
            if preview is not None:
                save_preview(output_dir / "previews" / f"epoch_{epoch:03d}.jpg", preview[0], preview[1])
        print(
            f"epoch={epoch:03d} val_loss={val_metrics['loss']:.5f} "
            f"val_psnr={val_metrics['psnr']:.2f} val_lip_iou={val_metrics['lip_iou']:.4f}"
        )


if __name__ == "__main__":
    main()
