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

from pose_aware_roi_generator.losses_v2 import (
    VggPerceptualLoss,
    high_frequency_loss,
    laplacian_pyramid_loss,
    masked_gradient_loss,
    masked_l1,
)

from .dataset import FaceAiBlenderDataset
from .model import PatchDiscriminator, ResidualFaceBlender, build_blender_input, build_disc_input


@dataclass
class TrainConfig:
    face_root: str = "/home/ubuntu/LipSyncAnim/data/processed/masked_landmark_out"
    roi_root: str = "/home/ubuntu/data/lipsync/processed/Image"
    split_path: str = "/home/ubuntu/LipSyncAnim/0325/runs/roi_train_a3_arch_plus_independent_teeth_scalar/roi_av_clip_split_v1.json"
    out_dir: str = "/home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1"
    image_size: int = 384
    base_channels: int = 48
    residual_scale: float = 0.35
    batch_size: int = 8
    num_workers: int = 8
    prefetch_factor: int = 4
    epochs: int = 40
    lr: float = 1e-4
    disc_lr: float = 1e-4
    weight_decay: float = 1e-2
    lambda_recon: float = 0.7
    lambda_edge: float = 0.35
    lambda_laplacian: float = 0.6
    lambda_high_frequency: float = 0.35
    lambda_perceptual: float = 0.03
    lambda_residual: float = 0.02
    lambda_alpha: float = 0.01
    lambda_adv: float = 0.01
    lambda_feature_matching: float = 0.08
    gan_warmup_epochs: int = 3
    laplacian_levels: int = 3
    laplacian_high_weight: float = 1.8
    max_train_samples: int = 0
    max_val_samples: int = 0
    roi_fit_mode: str = "keep_aspect_crop"
    bbox_expand: float = 1.08
    original_mouth_dropout: float = 0.75
    seed: int = 42
    amp: bool = True
    amp_dtype: str = "fp16"
    channels_last: bool = True
    matmul_precision: str = "high"
    save_every: int = 5
    use_gan: bool = True
    use_perceptual: bool = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(cfg: TrainConfig, split_name: str) -> DataLoader:
    ds = FaceAiBlenderDataset(
        face_root=cfg.face_root,
        roi_root=cfg.roi_root,
        split_path=cfg.split_path,
        split_name=split_name,
        image_size=cfg.image_size,
        max_samples=cfg.max_train_samples if split_name == "train" else cfg.max_val_samples,
        roi_fit_mode=cfg.roi_fit_mode,
        bbox_expand=cfg.bbox_expand,
        original_mouth_dropout=cfg.original_mouth_dropout if split_name == "train" else 1.0,
        seed=cfg.seed,
    )
    kwargs = {
        "batch_size": cfg.batch_size,
        "shuffle": split_name == "train",
        "num_workers": cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": split_name == "train",
    }
    if cfg.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = cfg.prefetch_factor
    return DataLoader(ds, **kwargs)


def autocast_context(device: torch.device, cfg: TrainConfig):
    if not cfg.amp or device.type != "cuda":
        return nullcontext()
    dtype = torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def move_batch(batch: dict, device: torch.device, channels_last: bool) -> dict:
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            value = value.to(device, non_blocking=True)
            if value.ndim == 4 and channels_last:
                value = value.contiguous(memory_format=torch.channels_last)
        out[key] = value
    return out


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = F.mse_loss(pred, target).clamp_min(1e-12)
    return 10.0 * torch.log10(torch.tensor(1.0, device=pred.device) / mse)


def d_hinge_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()


def g_hinge_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


def feature_matching_loss(real_feats: list[torch.Tensor], fake_feats: list[torch.Tensor]) -> torch.Tensor:
    total = fake_feats[0].new_tensor(0.0)
    for real, fake in zip(real_feats, fake_feats):
        total = total + F.l1_loss(fake, real.detach())
    return total / float(max(1, len(fake_feats)))


def save_preview(path: Path, batch: dict[str, torch.Tensor], pred: torch.Tensor, max_items: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = [batch["original_context"], batch["masked"], batch["draft"], pred, batch["target"]]
    labels = ["context", "masked", "draft", "ai_blend", "target"]
    rows = []
    for i in range(min(max_items, pred.shape[0])):
        tiles = []
        for tensor in tensors:
            arr = (tensor[i].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            tiles.append(Image.fromarray(arr))
        row = Image.new("RGB", (tiles[0].width * len(tiles), tiles[0].height), "white")
        for j, tile in enumerate(tiles):
            row.paste(tile, (j * tile.width, 0))
        rows.append(row)
    canvas = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)), "white")
    for i, row in enumerate(rows):
        canvas.paste(row, (0, i * row.height))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), " | ".join(labels), fill=(255, 255, 255))
    canvas.save(path)


def run_epoch(
    model: ResidualFaceBlender,
    discriminator: PatchDiscriminator | None,
    loader: DataLoader,
    g_optimizer: torch.optim.Optimizer | None,
    d_optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    cfg: TrainConfig,
    perceptual: VggPerceptualLoss | None,
    g_scaler: torch.amp.GradScaler | None,
    d_scaler: torch.amp.GradScaler | None,
    epoch: int,
) -> dict[str, float]:
    training = g_optimizer is not None
    gan_active = training and discriminator is not None and cfg.use_gan and cfg.lambda_adv > 0 and epoch > cfg.gan_warmup_epochs
    model.train(training)
    if discriminator is not None:
        discriminator.train(training)
    totals = {k: 0.0 for k in ["loss", "recon", "edge", "lap", "hf", "perc", "residual", "alpha", "adv", "fm", "d", "psnr"]}
    count = 0
    iterator = tqdm(loader, desc=("train" if training else "val"), leave=False)
    for raw_batch in iterator:
        batch = move_batch(raw_batch, device, cfg.channels_last)
        target = batch["target"]
        soft_mask = batch["soft_mask"]
        detail_mask = (batch["soft_mask"] * 1.4 + batch["edge_ring"] * 1.3).clamp(0.0, 1.0)

        if gan_active and d_optimizer is not None and d_scaler is not None:
            d_optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, cfg):
                x = build_blender_input(batch)
                fake = model(x, batch["draft"], soft_mask)["rgb"].detach()
                real_logits, _ = discriminator(build_disc_input(target, batch))
                fake_logits, _ = discriminator(build_disc_input(fake, batch))
                d_loss = d_hinge_loss(real_logits, fake_logits)
            d_scaler.scale(d_loss).backward()
            d_scaler.step(d_optimizer)
            d_scaler.update()
        else:
            d_loss = target.new_tensor(0.0)

        if training and g_optimizer is not None and g_scaler is not None:
            g_optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), autocast_context(device, cfg):
            x = build_blender_input(batch)
            out = model(x, batch["draft"], soft_mask)
            pred = out["rgb"]
            loss_recon = masked_l1(pred, target, detail_mask) * cfg.lambda_recon
            loss_edge = masked_gradient_loss(pred, target, detail_mask) * cfg.lambda_edge
            loss_lap = laplacian_pyramid_loss(
                pred,
                target,
                mask=detail_mask,
                levels=cfg.laplacian_levels,
                high_weight=cfg.laplacian_high_weight,
            ) * cfg.lambda_laplacian
            loss_hf = high_frequency_loss(pred, target, mask=detail_mask) * cfg.lambda_high_frequency
            loss_perc = pred.new_tensor(0.0)
            if perceptual is not None and cfg.lambda_perceptual > 0:
                loss_perc = perceptual(pred, target) * cfg.lambda_perceptual
            loss_residual = out["residual"].abs().mean() * cfg.lambda_residual
            loss_alpha = out["alpha"].mean() * cfg.lambda_alpha
            loss_adv = pred.new_tensor(0.0)
            loss_fm = pred.new_tensor(0.0)
            if gan_active and discriminator is not None:
                fake_logits, fake_feats = discriminator(build_disc_input(pred, batch))
                real_logits, real_feats = discriminator(build_disc_input(target, batch))
                loss_adv = g_hinge_loss(fake_logits) * cfg.lambda_adv
                loss_fm = feature_matching_loss(real_feats, fake_feats) * cfg.lambda_feature_matching
            loss = loss_recon + loss_edge + loss_lap + loss_hf + loss_perc + loss_residual + loss_alpha + loss_adv + loss_fm
        if training and g_optimizer is not None and g_scaler is not None:
            g_scaler.scale(loss).backward()
            g_scaler.unscale_(g_optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            g_scaler.step(g_optimizer)
            g_scaler.update()

        bsz = int(target.shape[0])
        count += bsz
        values = {
            "loss": loss,
            "recon": loss_recon,
            "edge": loss_edge,
            "lap": loss_lap,
            "hf": loss_hf,
            "perc": loss_perc,
            "residual": loss_residual,
            "alpha": loss_alpha,
            "adv": loss_adv,
            "fm": loss_fm,
            "d": d_loss,
            "psnr": psnr(pred, target),
        }
        for key, value in values.items():
            totals[key] += float(value.detach().cpu()) * bsz
        iterator.set_postfix(loss=f"{totals['loss']/max(1,count):.4f}", psnr=f"{totals['psnr']/max(1,count):.2f}")
    return {key: value / max(1, count) for key, value in totals.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train residual AI face blender for generated mouth ROI compositing.")
    for field, value in asdict(TrainConfig()).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(arg, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(arg, type=type(value), default=value)
    return parser.parse_args()


def main() -> None:
    cfg = TrainConfig(**vars(parse_args()))
    seed_everything(cfg.seed)
    if cfg.matmul_precision:
        torch.set_float32_matmul_precision(cfg.matmul_precision)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(cfg, "train")
    val_loader = make_loader(cfg, "val")
    model = ResidualFaceBlender(base_channels=cfg.base_channels, residual_scale=cfg.residual_scale).to(device)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    discriminator = PatchDiscriminator().to(device) if cfg.use_gan else None
    if discriminator is not None and cfg.channels_last:
        discriminator = discriminator.to(memory_format=torch.channels_last)
    perceptual = None
    if cfg.use_perceptual and cfg.lambda_perceptual > 0:
        perceptual = VggPerceptualLoss().to(device).eval()

    g_optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    d_optimizer = torch.optim.AdamW(discriminator.parameters(), lr=cfg.disc_lr, weight_decay=cfg.weight_decay) if discriminator is not None else None
    scaler_enabled = cfg.amp and device.type == "cuda"
    g_scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    d_scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled) if discriminator is not None else None

    best_loss = float("inf")
    history = []
    for epoch in range(1, cfg.epochs + 1):
        train_metrics = run_epoch(model, discriminator, train_loader, g_optimizer, d_optimizer, device, cfg, perceptual, g_scaler, d_scaler, epoch)
        with torch.no_grad():
            val_metrics = run_epoch(model, discriminator, val_loader, None, None, device, cfg, perceptual, None, None, epoch)
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        batch = move_batch(next(iter(val_loader)), device, cfg.channels_last)
        with torch.no_grad(), autocast_context(device, cfg):
            out = model(build_blender_input(batch), batch["draft"], batch["soft_mask"])
        save_preview(out_dir / f"preview_epoch_{epoch:03d}.jpg", batch, out["rgb"])

        ckpt = {
            "model": model.state_dict(),
            "discriminator": None if discriminator is None else discriminator.state_dict(),
            "config": asdict(cfg),
            "epoch": epoch,
            "val": val_metrics,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if epoch % max(1, cfg.save_every) == 0:
            torch.save(ckpt, out_dir / f"epoch_{epoch:03d}.pt")
        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            torch.save(ckpt, out_dir / "best.pt")
        print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
