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

from .dataset import PoseAwareRoiClipDataset
from .losses_v2 import VggPerceptualLoss, high_frequency_loss, laplacian_pyramid_loss, masked_gradient_loss
from .model_v5_dinet import GeometryConditionedDINetGenerator
from .stable_syncnet_loss import StableSyncNetLoss, composite_generated_rois
from .train_v3 import TrainV3Config, make_loader, seed_everything


@dataclass
class TrainV5Config(TrainV3Config):
    out_dir: str = "/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v5_dinet"
    epochs: int = 40
    batch_size: int = 8
    lr: float = 1e-4
    base_channels: int = 48
    hole_width_ratio: float = 0.72
    hole_height_ratio: float = 0.66
    hole_center_y_ratio: float = 0.52
    feather_radius: int = 5
    lambda_recon: float = 1.0
    lambda_hole: float = 2.0
    lambda_edge: float = 0.5
    lambda_laplacian: float = 0.8
    lambda_high_frequency: float = 0.8
    lambda_perceptual: float = 0.03
    lambda_outside: float = 2.0
    lambda_alpha_sparse: float = 0.25
    lambda_confidence_sparse: float = 0.1
    lambda_deformation: float = 0.02
    lambda_sync: float = 0.0
    sync_warmup_epochs: int = 3
    sync_checkpoint: str = "0325/checkpoints/latentsync/stable_syncnet.pt"
    sync_face_root: str = ""
    sync_roi_metadata_root: str = ""
    sync_audio_root: str = ""
    sync_mel_cache_dir: str = "0325/runs/latentsync_mel_cache"
    sync_num_frames: int = 16
    sync_source_fps: float = 29.97
    sync_fps: float = 25.0
    sync_clip_stride: int = 8
    sync_gradient_checkpointing: bool = True
    gradient_accumulation_steps: int = 1
    init_checkpoint: str = ""
    resume_checkpoint: str = ""
    include_color_lip_masks: bool = False
    include_geometry_lip_masks: bool = False
    include_reference_geometry: bool = False
    best_metric: str = "psnr"
    best_mode: str = "max"


def make_v5_loader(cfg: TrainV5Config, split_name: str) -> DataLoader:
    if cfg.lambda_sync <= 0:
        return make_loader(cfg, split_name)
    required_paths = {
        "sync_face_root": cfg.sync_face_root,
        "sync_roi_metadata_root": cfg.sync_roi_metadata_root,
        "sync_audio_root": cfg.sync_audio_root,
    }
    missing = [name for name, value in required_paths.items() if not value or not Path(value).exists()]
    if missing:
        raise FileNotFoundError(f"Stable SyncNet clip training requires valid paths: {', '.join(missing)}")
    max_samples = cfg.max_train_samples if split_name == "train" else cfg.max_val_samples
    dataset = PoseAwareRoiClipDataset(
        roi_root=cfg.roi_root,
        geometry_root=cfg.geometry_root,
        pose_root=cfg.pose_root,
        split_path=cfg.split_path,
        split_name=split_name,
        face_root=cfg.sync_face_root,
        roi_metadata_root=cfg.sync_roi_metadata_root,
        audio_root=cfg.sync_audio_root,
        audio_mel_cache_dir=cfg.sync_mel_cache_dir,
        image_size=cfg.image_size,
        num_frames=cfg.sync_num_frames,
        source_fps=cfg.sync_source_fps,
        sync_fps=cfg.sync_fps,
        clip_stride=cfg.sync_clip_stride,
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
    return DataLoader(dataset, **loader_kwargs)


def autocast_context(device: torch.device, cfg: TrainV5Config):
    if not cfg.amp or device.type != "cuda":
        return nullcontext()
    dtype = torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def masked_charbonnier(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    error = torch.sqrt((pred - target).square() + eps * eps)
    return (error * mask).sum() / mask.expand_as(error).sum().clamp_min(1.0)


def deformation_regularizer(out: dict[str, torch.Tensor]) -> torch.Tensor:
    return (
        (out["transform_scale"] - 1.0).square().mean()
        + out["transform_angle"].square().mean()
        + out["transform_translation"].square().mean()
    )


def save_preview(path: Path, batch: dict[str, torch.Tensor], out: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = [
        out["masked_source"], batch["reference"],
        out["feature_confidence"].repeat(1, 3, 1, 1),
        out["synthesis_rgb"], out["replace_alpha"].repeat(1, 3, 1, 1),
        out["rgb"], batch["target"],
    ]
    labels = "masked source | reference | feature confidence | synthesis | alpha | V5 ROI | target"
    rows: list[Image.Image] = []
    for index in range(min(4, out["rgb"].shape[0])):
        tiles = []
        for tensor in tensors:
            tile = tensor[index].detach().float().cpu().clamp(0, 1)
            tile = F.interpolate(tile[None], size=batch["target"].shape[-2:], mode="bilinear", align_corners=False)[0]
            tiles.append(Image.fromarray(np.uint8(tile.permute(1, 2, 0).numpy() * 255)))
        row = Image.new("RGB", (tiles[0].width * len(tiles), tiles[0].height), "black")
        for tile_index, tile in enumerate(tiles):
            row.paste(tile, (tile_index * tile.width, 0))
        rows.append(row)
    canvas = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)), "black")
    for row_index, row in enumerate(rows):
        canvas.paste(row, (0, row_index * row.height))
    ImageDraw.Draw(canvas).text((8, 8), labels, fill=(255, 255, 255))
    canvas.save(path)


def run_epoch(
    model: GeometryConditionedDINetGenerator,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    cfg: TrainV5Config,
    perceptual: VggPerceptualLoss | None,
    stable_syncnet: StableSyncNetLoss | None,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
) -> tuple[dict[str, float], tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None]:
    training = optimizer is not None
    model.train(training)
    if perceptual is not None:
        perceptual.eval()
    if stable_syncnet is not None:
        stable_syncnet.eval()
    names = ["loss", "recon", "hole", "edge", "laplacian", "high_frequency", "perceptual",
             "outside", "alpha_sparse", "confidence_sparse", "deformation", "sync",
             "sync_similarity", "mse"]
    totals = {name: 0.0 for name in names}
    total_count = 0
    preview = None
    accumulation_steps = max(1, int(cfg.gradient_accumulation_steps))
    if training:
        optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(tqdm(loader, desc="train_v5" if training else "val_v5", leave=False)):
        target = batch["target"].to(device, non_blocking=True)
        reference = batch["reference"].to(device, non_blocking=True)
        geometry = batch["geometry"].to(device, non_blocking=True)
        pose = batch["pose"].to(device, non_blocking=True)
        clip_shape: tuple[int, int] | None = None
        if target.ndim == 5:
            clip_shape = (target.shape[0], target.shape[1])
            target = target.flatten(0, 1)
            reference = reference.flatten(0, 1)
            geometry = geometry.flatten(0, 1)
            pose = pose.flatten(0, 1)
        if cfg.channels_last and device.type == "cuda":
            target = target.contiguous(memory_format=torch.channels_last)
            reference = reference.contiguous(memory_format=torch.channels_last)

        with torch.set_grad_enabled(training):
            with autocast_context(device, cfg):
                out = model(target, reference, geometry, pose)
            pred = out["rgb"].float()
            synthesis = out["synthesis_rgb"].float()
            target_f = target.float()
            hole = out["hole_mask"].float()
            outer = F.max_pool2d(hole, kernel_size=cfg.feather_radius * 2 + 1, stride=1, padding=cfg.feather_radius)
            outside = 1.0 - outer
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
            loss_sync = pred.new_tensor(0.0)
            sync_similarity = pred.new_tensor(0.0)
            if stable_syncnet is not None:
                if clip_shape is None:
                    raise RuntimeError("Stable SyncNet loss requires clip batches")
                clip_batch, clip_frames = clip_shape
                generated_clip = pred.reshape(clip_batch, clip_frames, *pred.shape[1:])
                original_faces = batch["face"].to(device, non_blocking=True)
                composite_faces = composite_generated_rois(
                    generated_clip,
                    original_faces,
                    batch["roi_box"],
                )
                loss_sync, sync_similarity = stable_syncnet(
                    composite_faces,
                    batch["mel"].to(device, non_blocking=True),
                )
            if cfg.sync_warmup_epochs > 0:
                sync_ramp = min(1.0, max(0.0, (epoch - 1) / float(cfg.sync_warmup_epochs)))
            else:
                sync_ramp = 1.0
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
                + cfg.lambda_sync * sync_ramp * loss_sync
            )
            if training:
                backward_loss = loss / accumulation_steps
                should_step = (step + 1) % accumulation_steps == 0 or (step + 1) == len(loader)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(backward_loss).backward()
                    if should_step:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    backward_loss.backward()
                    if should_step:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

        values = {
            "loss": loss, "recon": loss_recon, "hole": loss_hole, "edge": loss_edge,
            "laplacian": loss_lap, "high_frequency": loss_hf, "perceptual": loss_perc,
            "outside": loss_outside, "alpha_sparse": loss_alpha_sparse,
            "confidence_sparse": loss_confidence_sparse, "deformation": loss_deformation,
            "sync": loss_sync, "sync_similarity": sync_similarity,
            "mse": F.mse_loss(pred.detach(), target_f),
        }
        batch_size = target.shape[0]
        for name, value in values.items():
            totals[name] += float(value.detach()) * batch_size
        total_count += batch_size
        if preview is None:
            preview_batch = dict(batch)
            preview_batch["target"] = target.detach().cpu()
            preview_batch["reference"] = reference.detach().cpu()
            preview = (preview_batch, {key: value.detach().cpu() for key, value in out.items()})

    metrics = {name: value / max(1, total_count) for name, value in totals.items()}
    metrics["psnr"] = -10.0 * float(np.log10(max(metrics["mse"], 1e-12)))
    return metrics, preview


def save_checkpoint(path: Path, model, optimizer, scaler, cfg, epoch: int, metrics: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        "config": asdict(cfg), "epoch": epoch, "metrics": metrics,
        "stage": "pose_aware_roi_generator_v5_dinet",
    }, path)


def parse_args() -> TrainV5Config:
    parser = argparse.ArgumentParser(description="Train geometry-conditioned DINet-style raw ROI generator.")
    for field, value in asdict(TrainV5Config()).items():
        argument = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(argument, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(argument, type=type(value), default=value)
    return TrainV5Config(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    output_dir = Path(cfg.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_v5_loader(cfg, "train")
    val_loader = make_v5_loader(cfg, "val")
    model = GeometryConditionedDINetGenerator(
        image_size=cfg.image_size, base_channels=cfg.base_channels,
        hole_width_ratio=cfg.hole_width_ratio, hole_height_ratio=cfg.hole_height_ratio,
        hole_center_y_ratio=cfg.hole_center_y_ratio, feather_radius=cfg.feather_radius,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg.amp and cfg.amp_dtype == "fp16" and device.type == "cuda"))
    start_epoch = 1
    if cfg.init_checkpoint and cfg.resume_checkpoint:
        raise ValueError("Use only one of --init-checkpoint and --resume-checkpoint")
    if cfg.init_checkpoint:
        payload = torch.load(cfg.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload.get("model", payload), strict=True)
        print(f"initialized_model={cfg.init_checkpoint}")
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
    stable_syncnet = None
    if cfg.lambda_sync > 0:
        if cfg.sync_num_frames != StableSyncNetLoss.num_frames or cfg.sync_fps != 25.0:
            raise ValueError("The released Stable SyncNet requires exactly 16 frames sampled at 25 fps")
        sync_checkpoint = Path(cfg.sync_checkpoint)
        if not sync_checkpoint.exists():
            raise FileNotFoundError(f"Stable SyncNet checkpoint is missing: {sync_checkpoint}")
        sync_dtype = torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
        stable_syncnet = StableSyncNetLoss(
            checkpoint_path=sync_checkpoint,
            device=device,
            dtype=sync_dtype,
            gradient_checkpointing=cfg.sync_gradient_checkpointing,
        ).eval()
    history_path = output_dir / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    prior_scores = [float(row["val"][cfg.best_metric]) for row in history if cfg.best_metric in row.get("val", {})]
    best = max(prior_scores) if prior_scores else -float("inf")
    print(
        f"device={device} train_samples={len(train_loader.dataset)} val_samples={len(val_loader.dataset)} "
        f"sync_weight={cfg.lambda_sync} accumulation={cfg.gradient_accumulation_steps}"
    )

    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics, _ = run_epoch(
            model, train_loader, optimizer, device, cfg, perceptual, stable_syncnet, scaler, epoch
        )
        val_metrics, preview = run_epoch(
            model, val_loader, None, device, cfg, perceptual, stable_syncnet, None, epoch
        )
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        if float(val_metrics[cfg.best_metric]) > best:
            best = float(val_metrics[cfg.best_metric])
            save_checkpoint(output_dir / "checkpoint_best.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        save_checkpoint(output_dir / "checkpoint_last.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        if epoch % max(1, cfg.save_every) == 0 or epoch == cfg.epochs:
            save_checkpoint(output_dir / f"checkpoint_epoch_{epoch:03d}.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
            if preview is not None:
                save_preview(output_dir / "previews" / f"epoch_{epoch:03d}.jpg", preview[0], preview[1])
        print(
            f"epoch={epoch:03d} val_loss={val_metrics['loss']:.5f} "
            f"val_psnr={val_metrics['psnr']:.2f} val_sync={val_metrics['sync']:.5f} "
            f"val_sync_similarity={val_metrics['sync_similarity']:.5f}"
        )


if __name__ == "__main__":
    main()
