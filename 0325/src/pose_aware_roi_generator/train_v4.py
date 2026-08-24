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
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses_v2 import VggPerceptualLoss, high_frequency_loss, laplacian_pyramid_loss, masked_gradient_loss
from .model_v4 import PoseAwareRoiGeneratorV4
from .train_v3 import TrainV3Config, make_loader, seed_everything, skin_preservation_losses


@dataclass
class TrainV4Config(TrainV3Config):
    out_dir: str = "/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v4_semantic_raw"
    epochs: int = 24
    batch_size: int = 8
    lr: float = 1e-5
    detail_lr_multiplier: float = 1.0
    alpha_lr: float = 1e-4
    alpha_channels: int = 48
    alpha_blocks: int = 4
    alpha_dilate: int = 3
    alpha_feather: int = 3
    lambda_recon: float = 1.0
    lambda_candidate: float = 0.65
    lambda_edge: float = 0.45
    lambda_laplacian: float = 0.8
    lambda_high_frequency: float = 0.8
    lambda_perceptual: float = 0.025
    lambda_alpha_bce: float = 2.0
    lambda_alpha_dice: float = 1.0
    lambda_alpha_outside: float = 1.5
    lambda_skin: float = 2.0
    lambda_candidate_skin: float = 1.5
    lambda_chroma_spill: float = 5.0
    lambda_candidate_chroma_spill: float = 4.0
    lambda_chroma_match: float = 3.0
    lambda_candidate_chroma_match: float = 4.0
    lambda_candidate_ring: float = 3.0
    ring_radius: int = 8
    v3_init_checkpoint: str = ""
    v4_init_checkpoint: str = ""
    resume_checkpoint: str = ""
    freeze_coarse: bool = False
    include_color_lip_masks: bool = False
    include_geometry_lip_masks: bool = False
    include_reference_geometry: bool = True
    best_metric: str = "semantic_score"
    best_mode: str = "max"


def autocast_context(device: torch.device, cfg: TrainV4Config):
    if not cfg.amp or device.type != "cuda":
        return nullcontext()
    dtype = torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def masked_charbonnier(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    error = torch.sqrt((pred - target).square() + eps * eps)
    return (error * mask).sum() / mask.expand_as(error).sum().clamp_min(1.0)


def build_alpha_targets(
    reference_lip: torch.Tensor,
    target_lip: torch.Tensor,
    dilate: int,
    feather: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    union = torch.maximum(reference_lip, target_lip)
    if dilate > 0:
        union = F.max_pool2d(union, kernel_size=dilate * 2 + 1, stride=1, padding=dilate)
    hard = (union > 0.5).float()
    if feather > 0:
        soft = F.avg_pool2d(hard, kernel_size=feather * 2 + 1, stride=1, padding=feather)
    else:
        soft = hard
    return hard, soft.clamp(0.0, 1.0)


def alpha_losses(alpha: torch.Tensor, hard: torch.Tensor, soft: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bce = F.binary_cross_entropy(alpha.clamp(1e-5, 1.0 - 1e-5), soft)
    intersection = (alpha * hard).sum(dim=(1, 2, 3))
    denominator = alpha.sum(dim=(1, 2, 3)) + hard.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
    outside = (alpha * (1.0 - hard)).mean()
    return bce, dice, outside


def opponent_chroma_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_chroma = torch.cat([pred[:, 0:1] - pred[:, 1:2], pred[:, 2:3] - pred[:, 1:2]], dim=1)
    target_chroma = torch.cat([target[:, 0:1] - target[:, 1:2], target[:, 2:3] - target[:, 1:2]], dim=1)
    return masked_charbonnier(pred_chroma, target_chroma, mask)


def save_preview(path: Path, batch: dict[str, torch.Tensor], out: dict[str, torch.Tensor], hard: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = [
        batch["reference"], out["candidate_rgb"], hard.repeat(1, 3, 1, 1),
        out["replace_alpha"].repeat(1, 3, 1, 1), out["rgb"], batch["target"],
    ]
    labels = "reference | candidate | GT union | learned alpha | V4 raw ROI | target"
    rows: list[Image.Image] = []
    count = min(4, out["rgb"].shape[0])
    for i in range(count):
        tiles = []
        for tensor in tensors:
            arr = tensor[i].detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            tiles.append(Image.fromarray(np.uint8(arr * 255)))
        row = Image.new("RGB", (tiles[0].width * len(tiles), tiles[0].height), "white")
        for j, tile in enumerate(tiles):
            row.paste(tile, (j * tile.width, 0))
        rows.append(row)
    canvas = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)), "white")
    for i, row in enumerate(rows):
        canvas.paste(row, (0, i * row.height))
    ImageDraw.Draw(canvas).text((8, 8), labels, fill=(255, 255, 255))
    canvas.save(path)


def run_epoch(
    model: PoseAwareRoiGeneratorV4,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    cfg: TrainV4Config,
    perceptual: VggPerceptualLoss | None,
    scaler: torch.amp.GradScaler | None,
) -> tuple[dict[str, float], tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor] | None]:
    training = optimizer is not None
    model.train(training)
    if perceptual is not None:
        perceptual.eval()
    keys = [
        "loss", "recon", "candidate", "edge", "laplacian", "high_frequency", "perceptual",
        "alpha_bce", "alpha_dice", "alpha_outside", "skin", "candidate_skin",
        "chroma_spill", "candidate_chroma_spill", "mse", "alpha_iou",
        "chroma_match", "candidate_chroma_match", "candidate_ring",
    ]
    totals = {key: 0.0 for key in keys}
    total_count = 0
    preview = None

    for batch in tqdm(loader, desc="train_v4" if training else "val_v4", leave=False):
        reference = batch["reference"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        geometry = batch["geometry"].to(device, non_blocking=True)
        pose = batch["pose"].to(device, non_blocking=True)
        reference_geometry = batch["reference_geometry"].to(device, non_blocking=True)
        reference_pose = batch["reference_pose"].to(device, non_blocking=True)
        if cfg.channels_last and device.type == "cuda":
            reference = reference.contiguous(memory_format=torch.channels_last)
            target = target.contiguous(memory_format=torch.channels_last)

        with torch.set_grad_enabled(training):
            with autocast_context(device, cfg):
                out = model(reference, geometry, pose)
            with torch.no_grad():
                reference_lip = model.renderer.coarse.rasterizer(reference_geometry, reference_pose)["lip_mask"].float()
            target_lip = out["lip_mask"].detach().float()
            hard, soft = build_alpha_targets(reference_lip, target_lip, cfg.alpha_dilate, cfg.alpha_feather)
            pred = out["rgb"].float()
            candidate = out["candidate_rgb"].float()
            alpha = out["replace_alpha"].float()
            target_f = target.float()
            reference_f = reference.float()

            loss_recon = masked_charbonnier(pred, target_f, torch.ones_like(hard))
            loss_candidate = masked_charbonnier(candidate, target_f, soft)
            loss_edge = masked_gradient_loss(pred, target_f, soft)
            loss_lap = laplacian_pyramid_loss(pred, target_f, mask=soft, levels=cfg.laplacian_levels, high_weight=cfg.laplacian_high_weight)
            loss_hf = high_frequency_loss(pred, target_f, mask=soft)
            loss_perc = pred.new_tensor(0.0)
            if perceptual is not None and cfg.lambda_perceptual > 0:
                with autocast_context(device, cfg):
                    loss_perc = perceptual(pred, target_f).float()
            loss_alpha_bce, loss_alpha_dice, loss_alpha_outside = alpha_losses(alpha, hard, soft)
            skin_mask = 1.0 - hard
            radius = max(1, int(cfg.ring_radius))
            outer = F.max_pool2d(hard, kernel_size=radius * 2 + 1, stride=1, padding=radius)
            perioral_ring = (outer - hard).clamp(0.0, 1.0)
            loss_skin, loss_spill, _ = skin_preservation_losses(pred, reference_f, target_f, skin_mask)
            loss_candidate_skin, loss_candidate_spill, _ = skin_preservation_losses(candidate, reference_f, target_f, skin_mask)
            loss_chroma_match = opponent_chroma_loss(pred, target_f, skin_mask)
            loss_candidate_chroma_match = opponent_chroma_loss(candidate, target_f, skin_mask)
            loss_candidate_ring = masked_charbonnier(candidate, target_f, perioral_ring)

            loss = (
                cfg.lambda_recon * loss_recon
                + cfg.lambda_candidate * loss_candidate
                + cfg.lambda_edge * loss_edge
                + cfg.lambda_laplacian * loss_lap
                + cfg.lambda_high_frequency * loss_hf
                + cfg.lambda_perceptual * loss_perc
                + cfg.lambda_alpha_bce * loss_alpha_bce
                + cfg.lambda_alpha_dice * loss_alpha_dice
                + cfg.lambda_alpha_outside * loss_alpha_outside
                + cfg.lambda_skin * loss_skin
                + cfg.lambda_candidate_skin * loss_candidate_skin
                + cfg.lambda_chroma_spill * loss_spill
                + cfg.lambda_candidate_chroma_spill * loss_candidate_spill
                + cfg.lambda_chroma_match * loss_chroma_match
                + cfg.lambda_candidate_chroma_match * loss_candidate_chroma_match
                + cfg.lambda_candidate_ring * loss_candidate_ring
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

        pred_hard = alpha.detach() > 0.5
        target_hard = hard > 0.5
        intersection = (pred_hard & target_hard).float().sum()
        union = (pred_hard | target_hard).float().sum().clamp_min(1.0)
        values = {
            "loss": loss, "recon": loss_recon, "candidate": loss_candidate, "edge": loss_edge,
            "laplacian": loss_lap, "high_frequency": loss_hf, "perceptual": loss_perc,
            "alpha_bce": loss_alpha_bce, "alpha_dice": loss_alpha_dice,
            "alpha_outside": loss_alpha_outside, "skin": loss_skin,
            "candidate_skin": loss_candidate_skin, "chroma_spill": loss_spill,
            "candidate_chroma_spill": loss_candidate_spill,
            "chroma_match": loss_chroma_match,
            "candidate_chroma_match": loss_candidate_chroma_match,
            "candidate_ring": loss_candidate_ring,
            "mse": F.mse_loss(pred.detach(), target_f), "alpha_iou": intersection / union,
        }
        bsz = target.shape[0]
        for key, value in values.items():
            totals[key] += float(value.detach()) * bsz
        total_count += bsz
        if preview is None:
            preview = (batch, {key: value.detach().cpu() if torch.is_tensor(value) else value for key, value in out.items()}, hard.detach().cpu())

    metrics = {key: value / max(1, total_count) for key, value in totals.items()}
    metrics["psnr"] = -10.0 * float(np.log10(max(metrics["mse"], 1e-12)))
    metrics["semantic_score"] = (
        metrics["psnr"]
        + 3.0 * metrics["alpha_iou"]
        - 20.0 * metrics["chroma_spill"]
        - 10.0 * metrics["candidate_chroma_spill"]
        - 8.0 * metrics["skin"]
        - 4.0 * metrics["candidate_skin"]
        - 4.0 * metrics["chroma_match"]
        - 3.0 * metrics["candidate_chroma_match"]
        - 3.0 * metrics["candidate_ring"]
    )
    return metrics, preview


def load_initial_weights(model: PoseAwareRoiGeneratorV4, cfg: TrainV4Config, device: torch.device) -> dict | None:
    if cfg.resume_checkpoint:
        payload = torch.load(cfg.resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"], strict=True)
        print(f"resumed_model={cfg.resume_checkpoint} epoch={payload.get('epoch', 0)}")
        return payload
    if cfg.v4_init_checkpoint:
        payload = torch.load(cfg.v4_init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload.get("model", payload), strict=True)
        print(f"loaded_v4={cfg.v4_init_checkpoint}")
    elif cfg.v3_init_checkpoint:
        payload = torch.load(cfg.v3_init_checkpoint, map_location=device, weights_only=False)
        model.renderer.load_state_dict(payload.get("model", payload), strict=True)
        print(f"loaded_v3_renderer={cfg.v3_init_checkpoint}")
    return None


def save_checkpoint(
    path: Path,
    model: PoseAwareRoiGeneratorV4,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg: TrainV4Config,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": asdict(cfg),
            "epoch": epoch,
            "metrics": metrics,
            "stage": "pose_aware_roi_generator_v4_semantic_raw",
        },
        path,
    )


def parse_args() -> TrainV4Config:
    parser = argparse.ArgumentParser(description="Train semantic V4 raw ROI generator.")
    for field, value in asdict(TrainV4Config()).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(arg, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(arg, type=type(value), default=value)
    return TrainV4Config(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(cfg, "train")
    val_loader = make_loader(cfg, "val")
    model = PoseAwareRoiGeneratorV4(
        image_size=cfg.image_size, base_channels=cfg.base_channels,
        detail_channels=cfg.detail_channels, detail_blocks=cfg.detail_blocks,
        residual_scale=cfg.residual_scale, texture_scale=cfg.texture_scale,
        alpha_channels=cfg.alpha_channels, alpha_blocks=cfg.alpha_blocks,
    ).to(device)
    resume_payload = load_initial_weights(model, cfg, device)
    if cfg.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.renderer.parameters(), "lr": cfg.lr},
            {"params": model.alpha_head.parameters(), "lr": cfg.alpha_lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    perceptual = VggPerceptualLoss().to(device).eval() if cfg.lambda_perceptual > 0 else None
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg.amp and cfg.amp_dtype == "fp16" and device.type == "cuda"))
    if resume_payload is not None and "optimizer" in resume_payload:
        optimizer.load_state_dict(resume_payload["optimizer"])
        if "scaler" in resume_payload:
            scaler.load_state_dict(resume_payload["scaler"])
        print("resumed_optimizer_and_scaler=true")
    history_path = out_dir / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    previous_scores = [float(row["val"][cfg.best_metric]) for row in history if cfg.best_metric in row.get("val", {})]
    if previous_scores:
        best = max(previous_scores) if cfg.best_mode == "max" else min(previous_scores)
    else:
        best = -float("inf") if cfg.best_mode == "max" else float("inf")
    start_epoch = int(resume_payload.get("epoch", 0)) + 1 if resume_payload is not None else 1
    print(f"device={device} train_samples={len(train_loader.dataset)} val_samples={len(val_loader.dataset)}")
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics, _ = run_epoch(model, train_loader, optimizer, device, cfg, perceptual, scaler)
        val_metrics, preview = run_epoch(model, val_loader, None, device, cfg, perceptual, None)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        score = float(val_metrics[cfg.best_metric])
        improved = score > best if cfg.best_mode == "max" else score < best
        if improved:
            best = score
            save_checkpoint(out_dir / "checkpoint_best.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        save_checkpoint(out_dir / "checkpoint_last.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        if epoch % max(1, cfg.save_every) == 0 or epoch == cfg.epochs:
            save_checkpoint(out_dir / f"checkpoint_epoch_{epoch:03d}.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
            if preview is not None:
                save_preview(out_dir / "previews" / f"epoch_{epoch:03d}.jpg", preview[0], preview[1], preview[2])
        print(
            f"epoch={epoch:03d} val_loss={val_metrics['loss']:.5f} val_psnr={val_metrics['psnr']:.2f} "
            f"alpha_iou={val_metrics['alpha_iou']:.3f} skin={val_metrics['skin']:.5f} "
            f"spill={val_metrics['chroma_spill']:.5f} semantic={val_metrics['semantic_score']:.3f}"
        )


if __name__ == "__main__":
    main()
