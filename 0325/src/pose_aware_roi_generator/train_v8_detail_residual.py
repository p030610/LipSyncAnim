from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses_v2 import gaussian_blur, masked_gradient_loss
from .model_v3 import PatchDiscriminator
from .model_v8_detail_residual import (
    DetailResidualConfig,
    V8LipDetailResidualHead,
)
from .train_v5_dinet import autocast_context
from .train_v8_audio_film import (
    TrainV8Config,
    build_model,
    crop_perioral,
    d_hinge_loss,
    feature_matching_loss,
    g_hinge_loss,
    make_v8_loader,
    rgb_quality_weights,
    seed_everything,
    set_requires_grad,
)


@dataclass
class TrainV8DetailConfig(TrainV8Config):
    out_dir: str = "0325/runs/pose_aware_roi_generator_v8_detail_residual"
    base_checkpoint: str = ""
    detail_objective_version: str = "v1"
    detail_channels: int = 32
    detail_blocks: int = 4
    detail_residual_scale: float = 0.12
    detail_support_dilate: int = 7
    detail_support_feather_kernel: int = 9
    detail_highpass_kernel: int = 9
    detail_highpass_sigma: float = 1.6
    detail_support_mode: str = "outer_lip"
    detail_lip_boundary_width: int = 2
    lambda_detail_pixel: float = 0.25
    lambda_detail_highpass: float = 1.0
    lambda_detail_gradient: float = 0.25
    lambda_residual_target: float = 3.0
    lambda_residual_cosine: float = 0.02
    residual_cosine_eps: float = 1e-2
    lambda_low_frequency_preserve: float = 1.0
    lambda_residual_energy: float = 0.02
    residual_disc_scale: float = 20.0
    lambda_adv: float = 0.002
    lambda_feature_matching: float = 0.05
    gan_warmup_epochs: int = 3
    lr: float = 1e-4
    disc_lr: float = 2e-5
    resume_checkpoint: str = ""
    init_checkpoint: str = ""
    use_mouth_gan: bool = True
    best_metric: str = "detail_score"
    best_mode: str = "max"


def build_detail_head(cfg: TrainV8DetailConfig) -> V8LipDetailResidualHead:
    return V8LipDetailResidualHead(
        DetailResidualConfig(
            channels=cfg.detail_channels,
            blocks=cfg.detail_blocks,
            residual_scale=cfg.detail_residual_scale,
            support_dilate=cfg.detail_support_dilate,
            support_feather_kernel=cfg.detail_support_feather_kernel,
            highpass_kernel=cfg.detail_highpass_kernel,
            highpass_sigma=cfg.detail_highpass_sigma,
            support_mode=cfg.detail_support_mode,
            lip_boundary_width=cfg.detail_lip_boundary_width,
        )
    )


def highpass(x: torch.Tensor, cfg: TrainV8DetailConfig) -> torch.Tensor:
    return x - gaussian_blur(
        x,
        kernel_size=cfg.detail_highpass_kernel,
        sigma=cfg.detail_highpass_sigma,
    )


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (value * mask).sum() / mask.expand_as(value).sum().clamp_min(1.0)


def build_residual_disc_input(
    residual: torch.Tensor,
    support: torch.Tensor,
    lip_mask: torch.Tensor,
    inner_mask: torch.Tensor,
    cfg: TrainV8DetailConfig,
) -> torch.Tensor:
    conditioned = torch.cat(
        [residual * cfg.residual_disc_scale, lip_mask, inner_mask],
        dim=1,
    )
    return crop_perioral(
        conditioned,
        support,
        cfg.mouth_gan_crop_size,
        cfg.mouth_gan_crop_expansion,
    )


def build_legacy_highpass_disc_input(
    image: torch.Tensor,
    support: torch.Tensor,
    lip_mask: torch.Tensor,
    inner_mask: torch.Tensor,
    cfg: TrainV8DetailConfig,
) -> torch.Tensor:
    conditioned = torch.cat(
        [highpass(image, cfg) * 4.0, lip_mask, inner_mask],
        dim=1,
    )
    return crop_perioral(
        conditioned,
        support,
        cfg.mouth_gan_crop_size,
        cfg.mouth_gan_crop_expansion,
    )


def residual_cosine_loss(
    residual: torch.Tensor,
    target_residual: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-2,
) -> torch.Tensor:
    x = (residual * mask).flatten(1)
    y = (target_residual * mask).flatten(1)
    # The residual head is exactly zero-initialized. A tiny cosine epsilon makes
    # its first FP16 gradient enormous and causes GradScaler to skip every step.
    cosine = F.cosine_similarity(x, y, dim=1, eps=float(eps))
    return (1.0 - cosine).mean()


def residual_pearson_correlation(
    residual: torch.Tensor,
    target_residual: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    weights = mask.expand_as(residual).flatten(1)
    x = residual.flatten(1)
    y = target_residual.flatten(1)
    denominator = weights.sum(dim=1).clamp_min(1.0)
    x_mean = (x * weights).sum(dim=1) / denominator
    y_mean = (y * weights).sum(dim=1) / denominator
    x_centered = (x - x_mean[:, None]) * weights
    y_centered = (y - y_mean[:, None]) * weights
    covariance = (x_centered * y_centered).sum(dim=1)
    scale = torch.sqrt(
        x_centered.square().sum(dim=1)
        * y_centered.square().sum(dim=1)
    ).clamp_min(1e-8)
    return (covariance / scale).mean()


def save_preview(
    path: Path,
    batch: dict[str, torch.Tensor],
    base_out: dict[str, torch.Tensor],
    detail_out: dict[str, torch.Tensor],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    residual_view = (
        detail_out["detail_residual"] / 0.12 * 0.5 + 0.5
    ).clamp(0.0, 1.0)
    tensors = [
        batch["source"],
        base_out["rgb"],
        detail_out["rgb"],
        residual_view,
        detail_out["detail_support"].repeat(1, 3, 1, 1),
        batch["target"],
    ]
    labels = "source | frozen epoch24 | detail residual | residual x4 | support | target"
    rows: list[Image.Image] = []
    for index in range(min(4, detail_out["rgb"].shape[0])):
        tiles: list[Image.Image] = []
        for tensor in tensors:
            tile = tensor[index].detach().float().cpu().clamp(0.0, 1.0)
            tiles.append(
                Image.fromarray(
                    np.uint8(tile.permute(1, 2, 0).numpy() * 255.0)
                )
            )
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
    base_model: torch.nn.Module,
    detail_head: V8LipDetailResidualHead,
    discriminator: PatchDiscriminator | None,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    d_optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    d_scaler: torch.amp.GradScaler | None,
    device: torch.device,
    cfg: TrainV8DetailConfig,
    epoch: int,
) -> tuple[dict[str, float], tuple[dict, dict, dict] | None]:
    training = optimizer is not None
    base_model.eval()
    detail_head.train(training)
    if discriminator is not None:
        discriminator.train(training)
    gan_active = bool(
        discriminator is not None
        and cfg.use_mouth_gan
        and epoch > cfg.gan_warmup_epochs
    )
    names = [
        "loss",
        "pixel",
        "highpass",
        "correction_l1",
        "base_correction_l1",
        "residual_cosine",
        "residual_correlation",
        "gradient",
        "low_frequency",
        "residual_energy",
        "adv",
        "feature_matching",
        "d_loss",
        "mse",
        "base_mse",
        "mouth_mse",
        "base_mouth_mse",
        "hf_energy",
        "base_hf_energy",
        "target_hf_energy",
        "support_fraction",
        "hq_fraction",
    ]
    totals = {name: 0.0 for name in names}
    domain_sums: dict[str, dict[str, float]] = {}
    count = 0
    preview = None
    accumulation = max(1, cfg.gradient_accumulation_steps)
    if training:
        optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(
        tqdm(loader, desc="train_v8_detail" if training else "val_v8_detail", leave=False)
    ):
        source = batch["source"].to(device, non_blocking=True)
        reference = batch["reference"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        geometry = batch["geometry"].to(device, non_blocking=True)
        pose = batch["pose"].to(device, non_blocking=True)
        audio = batch["audio_window"].to(device, non_blocking=True)
        alignment = batch.get("mouth_alignment5")
        projection = batch.get("mouth_projection63")
        if alignment is not None:
            alignment = alignment.to(device, non_blocking=True)
        if projection is not None:
            projection = projection.to(device, non_blocking=True)
        if reference.ndim == 5:
            reference = reference.flatten(1, 2)
        if cfg.channels_last and device.type == "cuda":
            source = source.contiguous(memory_format=torch.channels_last)
            reference = reference.contiguous(memory_format=torch.channels_last)
            target = target.contiguous(memory_format=torch.channels_last)

        with torch.no_grad(), autocast_context(device, cfg):
            base_out = base_model(
                source,
                reference,
                geometry,
                pose,
                audio,
                mouth_alignment5=alignment,
                mouth_projection63=projection,
            )
        base_out = {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in base_out.items()
        }
        with torch.set_grad_enabled(training), autocast_context(device, cfg):
            detail_out = detail_head(
                base_out["rgb"],
                base_out["synthesis_rgb"],
                base_out["masked_source"],
                base_out["geometry_lip_mask"],
                base_out["geometry_inner_mouth_mask"],
            )
        pred = detail_out["rgb"].float()
        base_rgb = base_out["rgb"].float()
        target_f = target.float()
        support = detail_out["detail_support"].float()
        quality, secondary = rgb_quality_weights(
            batch, cfg, device, target.shape[0]
        )
        hq = (~secondary) | (quality >= cfg.secondary_hq_threshold)
        hq_indices = torch.nonzero(hq, as_tuple=False).flatten()

        zero = pred.new_tensor(0.0)
        loss_pixel = zero
        loss_highpass = zero
        loss_correction = zero
        loss_cosine = zero
        loss_gradient = zero
        loss_low = zero
        loss_residual = zero
        loss_adv = zero
        loss_fm = zero
        loss_d = zero
        if hq_indices.numel() > 0:
            p = pred.index_select(0, hq_indices)
            b = base_rgb.index_select(0, hq_indices)
            t = target_f.index_select(0, hq_indices)
            m = support.index_select(0, hq_indices)
            lip = base_out["geometry_lip_mask"].float().index_select(0, hq_indices)
            inner = base_out["geometry_inner_mouth_mask"].float().index_select(0, hq_indices)
            ideal_correction = highpass(t, cfg) - highpass(b, cfg)
            predicted_residual = detail_out["detail_residual"].index_select(
                0, hq_indices
            )
            loss_pixel = masked_mean((p - t).abs(), m)
            loss_highpass = masked_mean(
                (highpass(p, cfg) - highpass(t, cfg)).abs(), m
            )
            if cfg.detail_objective_version == "paired_v2":
                loss_correction = masked_mean(
                    (predicted_residual - ideal_correction).abs(), m
                )
                loss_cosine = residual_cosine_loss(
                    predicted_residual,
                    ideal_correction,
                    m,
                    cfg.residual_cosine_eps,
                )
            loss_gradient = masked_gradient_loss(p, t, m)
            lowpass_kernel = cfg.detail_highpass_kernel
            loss_low = masked_mean(
                (
                    gaussian_blur(
                        p,
                        lowpass_kernel,
                        cfg.detail_highpass_sigma,
                    )
                    - gaussian_blur(
                        b,
                        lowpass_kernel,
                        cfg.detail_highpass_sigma,
                    )
                ).abs(),
                m,
            )
            loss_residual = masked_mean(
                predicted_residual.abs(),
                m,
            )
            if gan_active and discriminator is not None:
                if cfg.detail_objective_version == "paired_v2":
                    real_input = build_residual_disc_input(
                        ideal_correction * m,
                        m,
                        lip,
                        inner,
                        cfg,
                    )
                    fake_input = build_residual_disc_input(
                        predicted_residual,
                        m,
                        lip,
                        inner,
                        cfg,
                    )
                else:
                    real_input = build_legacy_highpass_disc_input(
                        t, m, lip, inner, cfg
                    )
                    fake_input = build_legacy_highpass_disc_input(
                        p, m, lip, inner, cfg
                    )
                if training and d_optimizer is not None:
                    set_requires_grad(discriminator, True)
                    d_optimizer.zero_grad(set_to_none=True)
                    with autocast_context(device, cfg):
                        real_logits, _ = discriminator(real_input.detach())
                        fake_logits, _ = discriminator(fake_input.detach())
                        loss_d = d_hinge_loss(real_logits.float(), fake_logits.float())
                    if d_scaler is not None and d_scaler.is_enabled():
                        d_scaler.scale(loss_d).backward()
                        d_scaler.unscale_(d_optimizer)
                        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
                        d_scaler.step(d_optimizer)
                        d_scaler.update()
                    else:
                        loss_d.backward()
                        d_optimizer.step()
                set_requires_grad(discriminator, False)
                with autocast_context(device, cfg):
                    fake_logits, fake_features = discriminator(fake_input)
                with torch.no_grad():
                    _, real_features = discriminator(real_input)
                loss_adv = g_hinge_loss(fake_logits.float())
                loss_fm = feature_matching_loss(real_features, fake_features).float()

        loss = (
            cfg.lambda_detail_pixel * loss_pixel
            + cfg.lambda_detail_highpass * loss_highpass
            + (
                cfg.lambda_residual_target * loss_correction
                if cfg.detail_objective_version == "paired_v2"
                else 0.0
            )
            + (
                cfg.lambda_residual_cosine * loss_cosine
                if cfg.detail_objective_version == "paired_v2"
                else 0.0
            )
            + cfg.lambda_detail_gradient * loss_gradient
            + cfg.lambda_low_frequency_preserve * loss_low
            + cfg.lambda_residual_energy * loss_residual
            + (cfg.lambda_adv * loss_adv if gan_active else 0.0)
            + (cfg.lambda_feature_matching * loss_fm if gan_active else 0.0)
        )
        if training and hq_indices.numel() > 0:
            should_step = (step + 1) % accumulation == 0 or step + 1 == len(loader)
            backward_loss = loss / accumulation
            if scaler is not None and scaler.is_enabled():
                scaler.scale(backward_loss).backward()
                if should_step:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(detail_head.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            else:
                backward_loss.backward()
                if should_step:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

        error = (pred.detach() - target_f).square()
        base_error = (base_rgb - target_f).square()
        mouth_mse = masked_mean(error, support)
        base_mouth_mse = masked_mean(base_error, support)
        pred_hf = highpass(pred.detach(), cfg).abs()
        base_hf = highpass(base_rgb, cfg).abs()
        target_hf = highpass(target_f, cfg).abs()
        ideal_all = highpass(target_f, cfg) - highpass(base_rgb, cfg)
        predicted_all = detail_out["detail_residual"].float()
        correction_l1 = masked_mean((predicted_all - ideal_all).abs(), support)
        base_correction_l1 = masked_mean(ideal_all.abs(), support)
        cosine_all = residual_cosine_loss(
            predicted_all,
            ideal_all,
            support,
            cfg.residual_cosine_eps,
        )
        correlation_all = residual_pearson_correlation(
            predicted_all,
            ideal_all,
            support,
        )
        values = {
            "loss": loss,
            "pixel": loss_pixel,
            "highpass": loss_highpass,
            "correction_l1": correction_l1,
            "base_correction_l1": base_correction_l1,
            "residual_cosine": cosine_all,
            "residual_correlation": correlation_all,
            "gradient": loss_gradient,
            "low_frequency": loss_low,
            "residual_energy": loss_residual,
            "adv": loss_adv,
            "feature_matching": loss_fm,
            "d_loss": loss_d,
            "mse": error.mean(),
            "base_mse": base_error.mean(),
            "mouth_mse": mouth_mse,
            "base_mouth_mse": base_mouth_mse,
            "hf_energy": masked_mean(pred_hf, support),
            "base_hf_energy": masked_mean(base_hf, support),
            "target_hf_energy": masked_mean(target_hf, support),
            "support_fraction": support.mean(),
            "hq_fraction": hq.float().mean(),
        }
        batch_size = target.shape[0]
        for name, value in values.items():
            totals[name] += float(value.detach()) * batch_size
        count += batch_size

        sample_mse = error.flatten(1).mean(1)
        sample_base_mse = base_error.flatten(1).mean(1)
        domain_names = [str(name) for name in batch.get("dataset_name", [])]
        if len(domain_names) != batch_size:
            domain_names = ["all"] * batch_size
        for index, domain_name in enumerate(domain_names):
            domain = domain_sums.setdefault(
                domain_name,
                {"count": 0.0, "mse": 0.0, "base_mse": 0.0},
            )
            domain["count"] += 1.0
            domain["mse"] += float(sample_mse[index])
            domain["base_mse"] += float(sample_base_mse[index])

        if preview is None:
            preview_batch = {
                key: value.detach().cpu() if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            preview_batch["source"] = source.detach().cpu()
            preview_batch["target"] = target.detach().cpu()
            preview = (
                preview_batch,
                {key: value.detach().cpu() for key, value in base_out.items() if torch.is_tensor(value)},
                {key: value.detach().cpu() for key, value in detail_out.items()},
            )

    metrics = {name: value / max(1, count) for name, value in totals.items()}
    metrics["psnr"] = -10.0 * np.log10(max(metrics["mse"], 1e-12))
    metrics["base_psnr"] = -10.0 * np.log10(max(metrics["base_mse"], 1e-12))
    metrics["mouth_psnr"] = -10.0 * np.log10(max(metrics["mouth_mse"], 1e-12))
    metrics["base_mouth_psnr"] = -10.0 * np.log10(
        max(metrics["base_mouth_mse"], 1e-12)
    )
    metrics["hf_ratio"] = metrics["hf_energy"] / max(
        metrics["target_hf_energy"], 1e-12
    )
    metrics["base_hf_ratio"] = metrics["base_hf_energy"] / max(
        metrics["target_hf_energy"], 1e-12
    )
    fidelity_drop = max(0.0, metrics["base_psnr"] - metrics["psnr"])
    if cfg.detail_objective_version == "paired_v2":
        metrics["detail_score"] = (
            -metrics["correction_l1"]
            - 0.02 * metrics["residual_cosine"]
            - 0.5 * fidelity_drop
        )
    else:
        metrics["detail_score"] = (
            -abs(1.0 - metrics["hf_ratio"])
            - 0.5 * fidelity_drop
            - 4.0 * metrics["highpass"]
        )
    metrics["gan_active"] = float(gan_active)
    for domain_name, domain in domain_sums.items():
        n = max(1.0, domain["count"])
        key = domain_name.lower().replace(" ", "_")
        metrics[f"psnr_{key}"] = -10.0 * np.log10(
            max(domain["mse"] / n, 1e-12)
        )
        metrics[f"base_psnr_{key}"] = -10.0 * np.log10(
            max(domain["base_mse"] / n, 1e-12)
        )
    return metrics, preview


def save_checkpoint(
    path: Path,
    detail_head: V8LipDetailResidualHead,
    discriminator: PatchDiscriminator | None,
    optimizer: torch.optim.Optimizer,
    d_optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    d_scaler: torch.amp.GradScaler,
    cfg: TrainV8DetailConfig,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    torch.save(
        {
            "detail_head": detail_head.state_dict(),
            "discriminator": discriminator.state_dict() if discriminator else None,
            "optimizer": optimizer.state_dict(),
            "d_optimizer": d_optimizer.state_dict() if d_optimizer else None,
            "scaler": scaler.state_dict(),
            "d_scaler": d_scaler.state_dict(),
            "config": asdict(cfg),
            "base_checkpoint": cfg.base_checkpoint,
            "epoch": epoch,
            "metrics": metrics,
            "stage": "v8_lip_detail_residual",
        },
        path,
    )


def parse_args() -> TrainV8DetailConfig:
    parser = argparse.ArgumentParser(
        description="Train a lip-confined high-frequency residual over frozen V8."
    )
    for field, value in asdict(TrainV8DetailConfig()).items():
        argument = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(
                argument,
                action=argparse.BooleanOptionalAction,
                default=value,
            )
        else:
            parser.add_argument(argument, type=type(value), default=value)
    return TrainV8DetailConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    if cfg.detail_objective_version not in {"v1", "paired_v2"}:
        raise ValueError(
            "detail_objective_version must be 'v1' or 'paired_v2'"
        )
    if not cfg.base_checkpoint or not Path(cfg.base_checkpoint).exists():
        raise FileNotFoundError(f"Frozen base checkpoint is missing: {cfg.base_checkpoint}")
    seed_everything(cfg.seed)
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2), encoding="utf-8"
    )
    print("building_train_loader...", flush=True)
    train_loader = make_v8_loader(cfg, "train")
    print("building_val_loader...", flush=True)
    val_loader = make_v8_loader(cfg, "val")

    base_model = build_model(cfg).to(device)
    base_payload = torch.load(cfg.base_checkpoint, map_location=device, weights_only=False)
    base_model.load_state_dict(base_payload["model"], strict=True)
    base_model.eval()
    for parameter in base_model.parameters():
        parameter.requires_grad_(False)
    detail_head = build_detail_head(cfg).to(device)
    discriminator = (
        PatchDiscriminator(5, cfg.disc_channels).to(device)
        if cfg.use_mouth_gan
        else None
    )
    optimizer = torch.optim.AdamW(
        detail_head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    d_optimizer = (
        torch.optim.AdamW(
            discriminator.parameters(),
            lr=cfg.disc_lr,
            betas=(0.0, 0.99),
        )
        if discriminator is not None
        else None
    )
    amp_enabled = bool(cfg.amp and cfg.amp_dtype == "fp16" and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    d_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch = 1
    if cfg.resume_checkpoint:
        payload = torch.load(cfg.resume_checkpoint, map_location=device, weights_only=False)
        detail_head.load_state_dict(payload["detail_head"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload.get("scaler", {}))
        if discriminator is not None and payload.get("discriminator") is not None:
            discriminator.load_state_dict(payload["discriminator"], strict=True)
        if d_optimizer is not None and payload.get("d_optimizer") is not None:
            d_optimizer.load_state_dict(payload["d_optimizer"])
        if payload.get("d_scaler"):
            d_scaler.load_state_dict(payload["d_scaler"])
        start_epoch = int(payload.get("epoch", 0)) + 1
    if cfg.channels_last and device.type == "cuda":
        base_model = base_model.to(memory_format=torch.channels_last)
        detail_head = detail_head.to(memory_format=torch.channels_last)
        if discriminator is not None:
            discriminator = discriminator.to(memory_format=torch.channels_last)

    history_path = out_dir / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    prior = [row["val"].get(cfg.best_metric) for row in history]
    prior = [float(value) for value in prior if value is not None]
    best = max(prior) if prior else -float("inf")
    print(
        f"device={device} frozen_base={cfg.base_checkpoint} "
        f"trainable_detail_params={sum(p.numel() for p in detail_head.parameters()):,}",
        flush=True,
    )
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics, _ = run_epoch(
            base_model, detail_head, discriminator, train_loader,
            optimizer, d_optimizer, scaler, d_scaler, device, cfg, epoch,
        )
        val_metrics, preview = run_epoch(
            base_model, detail_head, discriminator, val_loader,
            None, None, None, None, device, cfg, epoch,
        )
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        score = float(val_metrics[cfg.best_metric])
        if score > best:
            best = score
            save_checkpoint(
                out_dir / "checkpoint_best.pth", detail_head, discriminator,
                optimizer, d_optimizer, scaler, d_scaler, cfg, epoch, val_metrics,
            )
        save_checkpoint(
            out_dir / "checkpoint_last.pth", detail_head, discriminator,
            optimizer, d_optimizer, scaler, d_scaler, cfg, epoch, val_metrics,
        )
        if epoch % max(1, cfg.save_every) == 0 or epoch == cfg.epochs:
            save_checkpoint(
                out_dir / f"checkpoint_epoch_{epoch:03d}.pth", detail_head,
                discriminator, optimizer, d_optimizer, scaler, d_scaler,
                cfg, epoch, val_metrics,
            )
            if preview is not None:
                save_preview(
                    out_dir / "previews" / f"epoch_{epoch:03d}.jpg",
                    preview[0], preview[1], preview[2],
                )
        print(
            f"epoch={epoch:03d} psnr={val_metrics['psnr']:.3f} "
            f"base_psnr={val_metrics['base_psnr']:.3f} "
            f"mouth={val_metrics['mouth_psnr']:.3f} "
            f"base_mouth={val_metrics['base_mouth_psnr']:.3f} "
            f"hf_ratio={val_metrics['hf_ratio']:.3f} "
            f"base_hf_ratio={val_metrics['base_hf_ratio']:.3f} "
            f"correction={val_metrics['correction_l1']:.5f} "
            f"base_correction={val_metrics['base_correction_l1']:.5f} "
            f"corr={val_metrics['residual_correlation']:.3f} "
            f"support={val_metrics['support_fraction']:.3f} "
            f"adv={train_metrics['adv']:.4f} d={train_metrics['d_loss']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
