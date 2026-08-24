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
from torch.utils.data import DataLoader, RandomSampler, Subset
from tqdm import tqdm

from .dataset import PoseAwareRoiDataset
from .losses import psnr_from_mse, weighted_charbonnier_loss
from .losses_v2 import VggPerceptualLoss, high_frequency_loss, laplacian_pyramid_loss, masked_gradient_loss
from .model_v3 import PatchDiscriminator, PoseAwareRoiGeneratorV3


@dataclass
class TrainV3Config:
    roi_root: str = "/home/ubuntu/data/lipsync/processed/Image"
    geometry_root: str = "/home/ubuntu/data/lipsync/processed/frontalized_facial81_with_only_trainsets"
    pose_root: str = "/home/ubuntu/data/lipsync/processed/pose"
    split_path: str = "/home/ubuntu/LipSyncAnim/0325/runs/roi_train_a3_arch_plus_independent_teeth_scalar/roi_av_clip_split_v1.json"
    out_dir: str = "/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v22_gan_texture"
    image_size: int = 192
    base_channels: int = 64
    detail_channels: int = 64
    detail_blocks: int = 6
    residual_scale: float = 0.42
    texture_scale: float = 0.16
    disc_channels: int = 48
    batch_size: int = 24
    num_workers: int = 8
    prefetch_factor: int = 4
    epochs: int = 45
    lr: float = 1e-4
    detail_lr_multiplier: float = 2.0
    disc_lr: float = 1e-4
    weight_decay: float = 1e-2
    lambda_recon: float = 0.12
    lambda_coarse: float = 0.0
    lambda_edge: float = 0.55
    lambda_laplacian: float = 1.55
    lambda_high_frequency: float = 1.55
    lambda_perceptual: float = 0.05
    lambda_adv: float = 0.015
    lambda_feature_matching: float = 0.12
    lambda_skin: float = 0.0
    lambda_chroma_spill: float = 0.0
    lambda_detail_outside: float = 0.0
    lip_support_dilate: int = 5
    use_target_lip_mask: bool = True
    gan_warmup_epochs: int = 1
    laplacian_levels: int = 3
    laplacian_high_weight: float = 2.2
    mouth_weight: float = 3.0
    teeth_weight: float = 3.0
    seed: int = 42
    max_train_samples: int = 0
    max_val_samples: int = 0
    allow_missing_pose: bool = False
    save_every: int = 5
    v1_init_checkpoint: str = ""
    v3_init_checkpoint: str = ""
    freeze_coarse: bool = True
    best_metric: str = "visual_score"
    best_mode: str = "max"
    amp: bool = True
    amp_dtype: str = "fp16"
    channels_last: bool = True
    matmul_precision: str = "high"
    train_samples_per_epoch: int = 0
    val_samples_per_epoch: int = 0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(cfg: TrainV3Config, split_name: str) -> DataLoader:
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
        include_color_lip_masks=getattr(cfg, "include_color_lip_masks", True),
        include_geometry_lip_masks=getattr(cfg, "include_geometry_lip_masks", False),
        include_reference_geometry=getattr(cfg, "include_reference_geometry", False),
    )
    sampler = None
    samples_per_epoch = (
        cfg.train_samples_per_epoch
        if split_name == "train"
        else cfg.val_samples_per_epoch
    )
    if samples_per_epoch > 0:
        sample_count = min(int(samples_per_epoch), len(ds))
        if split_name == "train":
            sampler = RandomSampler(
                ds,
                replacement=False,
                num_samples=sample_count,
            )
        else:
            indices = np.linspace(
                0,
                len(ds) - 1,
                sample_count,
                dtype=np.int64,
            ).tolist()
            ds = Subset(ds, indices)
    loader_kwargs = {
        "batch_size": cfg.batch_size,
        "shuffle": split_name == "train" and sampler is None,
        "sampler": sampler,
        "num_workers": cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": split_name == "train",
    }
    if cfg.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = cfg.prefetch_factor
    return DataLoader(ds, **loader_kwargs)


def set_requires_grad(module: torch.nn.Module, trainable: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(trainable)


def set_coarse_trainable(model: PoseAwareRoiGeneratorV3, trainable: bool) -> None:
    set_requires_grad(model.coarse, trainable)


def load_v1_into_coarse(model: PoseAwareRoiGeneratorV3, checkpoint_path: str, device: torch.device) -> None:
    if not checkpoint_path:
        return
    path = Path(checkpoint_path)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.coarse.load_state_dict(state, strict=False)
    print(f"loaded_v1_coarse={path}")
    print(f"coarse_missing_keys={len(missing)} coarse_unexpected_keys={len(unexpected)}")


def build_detail_mask(out: dict[str, torch.Tensor]) -> torch.Tensor:
    return (out["mouth_mask"] * 1.35 + out["teeth_map"] * 1.90).clamp(0.0, 1.0)


def gradient_metrics(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    pred_grad = pred_dx.abs().mean() + pred_dy.abs().mean()
    target_grad = target_dx.abs().mean() + target_dy.abs().mean()
    grad_l1 = (pred_dx - target_dx).abs().mean() + (pred_dy - target_dy).abs().mean()
    return pred_grad, target_grad, grad_l1


def autocast_context(device: torch.device, cfg: TrainV3Config):
    if not cfg.amp or device.type != "cuda":
        return nullcontext()
    dtype = torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def build_disc_input(image: torch.Tensor, reference: torch.Tensor, out: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat(
        [
            image,
            reference,
            out["condition"].float(),
            out["mouth_mask"].float(),
            out["teeth_map"].float(),
        ],
        dim=1,
    )


def d_hinge_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()


def g_hinge_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


def feature_matching_loss(real_feats: list[torch.Tensor], fake_feats: list[torch.Tensor]) -> torch.Tensor:
    total = fake_feats[0].new_tensor(0.0)
    for real, fake in zip(real_feats, fake_feats):
        total = total + F.l1_loss(fake, real.detach())
    return total / float(max(1, len(fake_feats)))


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (value * mask).sum() / mask.expand_as(value).sum().clamp_min(1.0)


def skin_preservation_losses(
    pred: torch.Tensor,
    coarse: torch.Tensor,
    target: torch.Tensor,
    skin_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    skin = masked_mean((pred - target).abs(), skin_mask)
    pred_red = pred[:, 0:1] - 0.5 * (pred[:, 1:2] + pred[:, 2:3])
    target_red = target[:, 0:1] - 0.5 * (target[:, 1:2] + target[:, 2:3])
    spill = masked_mean(F.relu(pred_red - target_red), skin_mask)
    detail_outside = masked_mean((pred - coarse).abs(), skin_mask)
    return skin, spill, detail_outside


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
    draw.text((8, 8), "reference | coarse | v3 texture+gan | target", fill=(255, 255, 255))
    canvas.save(path)


def run_epoch(
    model: PoseAwareRoiGeneratorV3,
    discriminator: PatchDiscriminator | None,
    loader: DataLoader,
    g_optimizer: torch.optim.Optimizer | None,
    d_optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    cfg: TrainV3Config,
    perceptual: VggPerceptualLoss | None,
    g_scaler: torch.amp.GradScaler | None,
    d_scaler: torch.amp.GradScaler | None,
    epoch: int,
) -> dict[str, float]:
    training = g_optimizer is not None
    gan_active = discriminator is not None and cfg.lambda_adv > 0 and epoch > cfg.gan_warmup_epochs
    model.train(training)
    if discriminator is not None:
        discriminator.train(training)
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
        "adv": 0.0,
        "feature_matching": 0.0,
        "d_loss": 0.0,
        "skin": 0.0,
        "chroma_spill": 0.0,
        "detail_outside": 0.0,
        "mse": 0.0,
        "pred_gradient": 0.0,
        "gt_gradient": 0.0,
        "gradient_l1": 0.0,
    }
    total_count = 0

    desc = "train_v3" if training else "val_v3"
    for batch in tqdm(loader, desc=desc, leave=False):
        reference = batch["reference"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        if cfg.channels_last and device.type == "cuda":
            reference = reference.contiguous(memory_format=torch.channels_last)
            target = target.contiguous(memory_format=torch.channels_last)
        geometry = batch["geometry"].to(device, non_blocking=True)
        pose = batch["pose"].to(device, non_blocking=True)
        target_lip = batch["target_lip_mask"].to(device, non_blocking=True).float()

        with torch.set_grad_enabled(training):
            with autocast_context(device, cfg):
                out = model(reference, geometry, pose)

            pred = out["rgb"].float()
            coarse = out["coarse_rgb"].float()
            target_f = target.float()
            out["mouth_mask"] = out["mouth_mask"].float()
            out["teeth_map"] = out["teeth_map"].float()
            radius = max(0, int(cfg.lip_support_dilate))
            target_lip_support = F.max_pool2d(
                target_lip,
                kernel_size=radius * 2 + 1,
                stride=1,
                padding=radius,
            ).clamp(0.0, 1.0)
            skin_mask = 1.0 - target_lip_support
            detail_mask = target_lip_support if cfg.use_target_lip_mask else build_detail_mask(out).float()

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
            loss_skin, loss_spill, loss_detail_outside = skin_preservation_losses(
                pred,
                coarse,
                target_f,
                skin_mask,
            )

            loss_adv = pred.new_tensor(0.0)
            loss_fm = pred.new_tensor(0.0)
            loss_d = pred.new_tensor(0.0)
            if gan_active and discriminator is not None:
                real_in = build_disc_input(target_f, reference.float(), out)
                fake_disc = pred * target_lip_support + target_f * (1.0 - target_lip_support)
                fake_in_detached = build_disc_input(fake_disc.detach(), reference.float(), out)
                if training and d_optimizer is not None:
                    set_requires_grad(discriminator, True)
                    d_optimizer.zero_grad(set_to_none=True)
                    with autocast_context(device, cfg):
                        real_logits, _ = discriminator(real_in)
                        fake_logits, _ = discriminator(fake_in_detached)
                        loss_d = d_hinge_loss(real_logits.float(), fake_logits.float())
                    if d_scaler is not None and d_scaler.is_enabled():
                        d_scaler.scale(loss_d).backward()
                        d_scaler.unscale_(d_optimizer)
                        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
                        d_scaler.step(d_optimizer)
                        d_scaler.update()
                    else:
                        loss_d.backward()
                        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
                        d_optimizer.step()

                set_requires_grad(discriminator, False)
                fake_in = build_disc_input(fake_disc, reference.float(), out)
                with autocast_context(device, cfg):
                    fake_logits_for_g, fake_feats = discriminator(fake_in)
                with torch.no_grad():
                    real_logits_for_g, real_feats = discriminator(real_in)
                loss_adv = g_hinge_loss(fake_logits_for_g.float())
                loss_fm = feature_matching_loss(real_feats, fake_feats).float()
                if training:
                    set_requires_grad(discriminator, True)

            pred_grad, target_grad, grad_l1 = gradient_metrics(pred, target_f)
            loss = (
                cfg.lambda_recon * loss_recon
                + cfg.lambda_coarse * loss_coarse
                + cfg.lambda_edge * loss_edge
                + cfg.lambda_laplacian * loss_lap
                + cfg.lambda_high_frequency * loss_hf
                + cfg.lambda_perceptual * loss_perc
                + (cfg.lambda_adv * loss_adv if gan_active else 0.0)
                + (cfg.lambda_feature_matching * loss_fm if gan_active else 0.0)
                + cfg.lambda_skin * loss_skin
                + cfg.lambda_chroma_spill * loss_spill
                + cfg.lambda_detail_outside * loss_detail_outside
            )

            if training and g_optimizer is not None:
                g_optimizer.zero_grad(set_to_none=True)
                if g_scaler is not None and g_scaler.is_enabled():
                    g_scaler.scale(loss).backward()
                    g_scaler.unscale_(g_optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    g_scaler.step(g_optimizer)
                    g_scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    g_optimizer.step()

        bsz = target.shape[0]
        totals["loss"] += float(loss.detach()) * bsz
        totals["recon"] += float(loss_recon.detach()) * bsz
        totals["coarse"] += float(loss_coarse.detach()) * bsz
        totals["edge"] += float(loss_edge.detach()) * bsz
        totals["laplacian"] += float(loss_lap.detach()) * bsz
        totals["high_frequency"] += float(loss_hf.detach()) * bsz
        totals["perceptual"] += float(loss_perc.detach()) * bsz
        totals["adv"] += float(loss_adv.detach()) * bsz
        totals["feature_matching"] += float(loss_fm.detach()) * bsz
        totals["d_loss"] += float(loss_d.detach()) * bsz
        totals["skin"] += float(loss_skin.detach()) * bsz
        totals["chroma_spill"] += float(loss_spill.detach()) * bsz
        totals["detail_outside"] += float(loss_detail_outside.detach()) * bsz
        totals["mse"] += float(F.mse_loss(pred.detach(), target_f, reduction="mean")) * bsz
        totals["pred_gradient"] += float(pred_grad.detach()) * bsz
        totals["gt_gradient"] += float(target_grad.detach()) * bsz
        totals["gradient_l1"] += float(grad_l1.detach()) * bsz
        total_count += bsz

    metrics = {key: value / max(total_count, 1) for key, value in totals.items()}
    metrics["psnr"] = psnr_from_mse(metrics["mse"])
    metrics["gradient_ratio"] = metrics["pred_gradient"] / max(metrics["gt_gradient"], 1e-12)
    metrics["visual_score"] = (
        metrics["gradient_ratio"]
        - 8.0 * metrics["gradient_l1"]
        - 0.02 * metrics["loss"]
        - 2.0 * metrics["skin"]
        - 4.0 * metrics["chroma_spill"]
    )
    metrics["gan_active"] = float(gan_active)
    return metrics


def save_checkpoint(
    path: Path,
    model: PoseAwareRoiGeneratorV3,
    discriminator: PatchDiscriminator | None,
    cfg: TrainV3Config,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "config": asdict(cfg),
        "epoch": int(epoch),
        "metrics": metrics,
        "stage": "pose_aware_roi_generator_v3_gan_texture",
    }
    if discriminator is not None:
        payload["discriminator"] = discriminator.state_dict()
    torch.save(payload, path)


def parse_args() -> TrainV3Config:
    parser = argparse.ArgumentParser(description="Train V3 pose-aware ROI generator with texture gate and PatchGAN.")
    for field, value in asdict(TrainV3Config()).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(arg, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(arg, type=type(value), default=value)
    args = parser.parse_args()
    return TrainV3Config(**vars(args))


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

    model = PoseAwareRoiGeneratorV3(
        image_size=cfg.image_size,
        base_channels=cfg.base_channels,
        detail_channels=cfg.detail_channels,
        detail_blocks=cfg.detail_blocks,
        residual_scale=cfg.residual_scale,
        texture_scale=cfg.texture_scale,
    ).to(device)
    if cfg.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    init_payload = None
    if cfg.v3_init_checkpoint:
        init_path = Path(cfg.v3_init_checkpoint)
        init_payload = torch.load(init_path, map_location=device, weights_only=False)
        model.load_state_dict(init_payload.get("model", init_payload), strict=True)
        print(f"loaded_v3={init_path}")
    else:
        load_v1_into_coarse(model, cfg.v1_init_checkpoint, device)

    if cfg.freeze_coarse:
        set_coarse_trainable(model, False)
        g_params = [{"params": model.detail.parameters(), "lr": cfg.lr * cfg.detail_lr_multiplier}]
    else:
        g_params = [
            {"params": model.coarse.parameters(), "lr": cfg.lr},
            {"params": model.detail.parameters(), "lr": cfg.lr * cfg.detail_lr_multiplier},
        ]
    g_optimizer = torch.optim.AdamW(g_params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    disc_in_channels = 3 + 3 + model.coarse.rasterizer.condition_channels + 2
    discriminator = None
    d_optimizer = None
    if cfg.lambda_adv > 0:
        discriminator = PatchDiscriminator(disc_in_channels, base_channels=cfg.disc_channels).to(device)
        if init_payload is not None and "discriminator" in init_payload:
            discriminator.load_state_dict(init_payload["discriminator"], strict=True)
            print(f"loaded_v3_discriminator={cfg.v3_init_checkpoint}")
        if cfg.channels_last and device.type == "cuda":
            discriminator = discriminator.to(memory_format=torch.channels_last)
        d_optimizer = torch.optim.AdamW(discriminator.parameters(), lr=cfg.disc_lr, betas=(0.0, 0.99), weight_decay=0.0)

    perceptual = VggPerceptualLoss().to(device) if cfg.lambda_perceptual > 0 else None
    if perceptual is not None and cfg.channels_last and device.type == "cuda":
        perceptual = perceptual.to(memory_format=torch.channels_last)

    scaler_enabled = bool(cfg.amp and cfg.amp_dtype == "fp16" and device.type == "cuda")
    g_scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    d_scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    best_score = -float("inf") if cfg.best_mode == "max" else float("inf")
    best_loss = float("inf")
    history: list[dict[str, object]] = []

    print(
        f"device={device} train_samples={len(train_loader.dataset)} val_samples={len(val_loader.dataset)} "
        f"gan={discriminator is not None} disc_in_channels={disc_in_channels}"
    )
    for epoch in range(1, cfg.epochs + 1):
        coarse_trainable = (not cfg.freeze_coarse)
        set_coarse_trainable(model, coarse_trainable)
        train_metrics = run_epoch(
            model,
            discriminator,
            train_loader,
            g_optimizer,
            d_optimizer,
            device,
            cfg,
            perceptual,
            g_scaler,
            d_scaler,
            epoch,
        )
        val_metrics = run_epoch(
            model,
            discriminator,
            val_loader,
            None,
            None,
            device,
            cfg,
            perceptual,
            None,
            None,
            epoch,
        )
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics, "coarse_trainable": coarse_trainable}
        history.append(row)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(
            f"epoch={epoch:03d} train_loss={train_metrics['loss']:.6f} "
            f"val_loss={val_metrics['loss']:.6f} val_psnr={val_metrics['psnr']:.2f} "
            f"val_grad_ratio={val_metrics['gradient_ratio']:.3f} "
            f"val_visual={val_metrics['visual_score']:.3f} val_adv={val_metrics['adv']:.4f}"
        )

        if cfg.best_metric not in val_metrics:
            raise KeyError(f"best_metric={cfg.best_metric!r} is not available. Available: {sorted(val_metrics)}")
        score = float(val_metrics[cfg.best_metric])
        improved = score > best_score if cfg.best_mode == "max" else score < best_score
        if improved:
            best_score = score
            save_checkpoint(out_dir / "checkpoint_best.pth", model, discriminator, cfg, epoch, val_metrics)
        if val_metrics["loss"] < best_loss:
            best_loss = float(val_metrics["loss"])
            save_checkpoint(out_dir / "checkpoint_best_loss.pth", model, discriminator, cfg, epoch, val_metrics)

        if epoch % max(1, cfg.save_every) == 0 or epoch == cfg.epochs:
            save_checkpoint(out_dir / f"checkpoint_epoch_{epoch:03d}.pth", model, discriminator, cfg, epoch, val_metrics)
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
