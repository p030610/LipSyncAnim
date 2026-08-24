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
from torch.utils.data import DataLoader
from tqdm import tqdm

from pose_aware_roi_generator.losses_v2 import VggPerceptualLoss, high_frequency_loss

from .dataset import PerioralCompletionDataset
from .model import PerioralCompletionNet, RegionPreservingPerioralNet, build_perioral_model


@dataclass
class TrainConfig:
    manifest: str = "0325/runs/perioral_completion_dataset/manifest.jsonl"
    out_dir: str = "0325/runs/perioral_completion_v1"
    architecture: str = "direct"
    init_checkpoint: str = ""
    image_size: int = 384
    base_channels: int = 48
    alpha_delta_scale: float = 0.25
    core_dilate: int = 1
    feather_radius: int = 3
    keep_erode: int = 4
    keep_feather: int = 2
    ring_residual_scale: float = 0.08
    batch_size: int = 6
    num_workers: int = 6
    epochs: int = 40
    lr: float = 1e-4
    weight_decay: float = 1e-2
    lambda_core: float = 1.0
    lambda_ring: float = 0.7
    lambda_gradient: float = 0.35
    lambda_high_frequency: float = 0.25
    lambda_perceptual: float = 0.03
    lambda_alpha: float = 0.03
    lambda_ring_residual: float = 0.02
    use_perceptual: bool = False
    max_train_samples: int = 0
    max_val_samples: int = 0
    seed: int = 42
    amp: bool = True
    amp_dtype: str = "fp16"
    channels_last: bool = True
    save_every: int = 5


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(cfg: TrainConfig, split: str) -> DataLoader:
    region_preserve = cfg.architecture.lower() in {"region_preserve", "region_preserve_v2"}
    dataset = PerioralCompletionDataset(
        cfg.manifest,
        split=split,
        image_size=cfg.image_size,
        core_dilate=cfg.core_dilate,
        feather_radius=cfg.feather_radius,
        keep_erode=cfg.keep_erode,
        keep_feather=cfg.keep_feather,
        augment=split == "train",
        max_shift=0.0 if region_preserve else 3.0,
        max_scale=0.0 if region_preserve else 0.04,
        max_samples=cfg.max_train_samples if split == "train" else cfg.max_val_samples,
    )
    kwargs = {
        "batch_size": cfg.batch_size,
        "shuffle": split == "train",
        "num_workers": cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": split == "train",
    }
    if cfg.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 3
    return DataLoader(dataset, **kwargs)


def move_batch(batch: dict, device: torch.device, channels_last: bool) -> dict:
    result = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            value = value.to(device, non_blocking=True)
            if channels_last and value.ndim == 4:
                value = value.contiguous(memory_format=torch.channels_last)
        result[key] = value
    return result


def autocast_context(device: torch.device, cfg: TrainConfig):
    if not cfg.amp or device.type != "cuda":
        return nullcontext()
    dtype = torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def masked_charbonnier(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    error = torch.sqrt((pred - target).square() + 1e-6)
    weight = mask.expand_as(error)
    return (error * weight).sum() / weight.sum().clamp_min(1.0)


def masked_gradient(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    return masked_charbonnier(pred_dx, target_dx, mask[..., :, 1:]) + masked_charbonnier(
        pred_dy, target_dy, mask[..., 1:, :]
    )


def forward_model(model: PerioralCompletionNet, batch: dict) -> dict[str, torch.Tensor]:
    if isinstance(model, RegionPreservingPerioralNet):
        return model(
            original_rgb=batch["original_rgb"],
            context_hole=batch["context_hole"],
            raw_draft=batch["raw_draft"],
            restored_rgb=batch["restored_rgb"],
            restored_detail=batch["restored_detail"],
            original_lip=batch["original_lip"],
            generated_lip=batch["generated_lip"],
            keep_alpha=batch["keep_alpha"],
            inner_ring=batch["inner_ring"],
            core_mask=batch["core_mask"],
            base_alpha=batch["base_alpha"],
            geometry81=batch["geometry81"],
            pose6=batch["pose6"],
            detail_available=batch["detail_available"],
        )
    return model(
        original_rgb=batch["original_rgb"],
        context_hole=batch["context_hole"],
        raw_draft=batch["raw_draft"],
        restored_detail=batch["restored_detail"],
        original_lip=batch["original_lip"],
        generated_lip=batch["generated_lip"],
        core_mask=batch["core_mask"],
        base_alpha=batch["base_alpha"],
        geometry81=batch["geometry81"],
        pose6=batch["pose6"],
        detail_available=batch["detail_available"],
    )


def run_epoch(
    model: PerioralCompletionNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    perceptual: VggPerceptualLoss | None,
    device: torch.device,
    cfg: TrainConfig,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {
        key: 0.0
        for key in ("loss", "core", "ring", "gradient", "hf", "perceptual", "alpha", "residual", "psnr")
    }
    count = 0
    iterator = tqdm(loader, desc="train" if training else "val", leave=False)
    for raw_batch in iterator:
        batch = move_batch(raw_batch, device, cfg.channels_last)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training), autocast_context(device, cfg):
            out = forward_model(model, batch)
            target = batch["target"]
            region_preserve = isinstance(model, RegionPreservingPerioralNet)
            core = batch["completion_mask"] if region_preserve else batch["core_mask"]
            outer_ring = batch["ring"]
            ring = torch.maximum(outer_ring, batch["inner_ring"]) if region_preserve else outer_ring
            support = torch.maximum(core, ring) if region_preserve else batch["base_alpha"]
            loss_core = masked_charbonnier(out["completed_rgb"], target, core) * cfg.lambda_core
            loss_ring = masked_charbonnier(out["rgb"], target, ring) * cfg.lambda_ring
            loss_gradient = masked_gradient(out["rgb"], target, support) * cfg.lambda_gradient
            loss_hf = high_frequency_loss(out["rgb"], target, mask=support) * cfg.lambda_high_frequency
            loss_perceptual = target.new_tensor(0.0)
            if perceptual is not None and cfg.lambda_perceptual > 0:
                loss_perceptual = perceptual(out["rgb"] * support + target * (1.0 - support), target) * cfg.lambda_perceptual
            alpha_weight = (ring > 0.0).float()
            loss_alpha = (
                ((out["alpha"] - batch["base_alpha"]).abs() * alpha_weight).sum()
                / alpha_weight.sum().clamp_min(1.0)
            ) * cfg.lambda_alpha
            loss_residual = target.new_tensor(0.0)
            if region_preserve:
                ring_weight = ring.expand_as(out["ring_residual"])
                loss_residual = (
                    (out["ring_residual"].abs() * ring_weight).sum() / ring_weight.sum().clamp_min(1.0)
                ) * cfg.lambda_ring_residual
            loss = loss_core + loss_ring + loss_gradient + loss_hf + loss_perceptual + loss_alpha + loss_residual

        if training and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

        batch_size = int(target.shape[0])
        count += batch_size
        mse = F.mse_loss(out["rgb"], target).clamp_min(1e-12)
        values = {
            "loss": loss,
            "core": loss_core,
            "ring": loss_ring,
            "gradient": loss_gradient,
            "hf": loss_hf,
            "perceptual": loss_perceptual,
            "alpha": loss_alpha,
            "residual": loss_residual,
            "psnr": 10.0 * torch.log10(target.new_tensor(1.0) / mse),
        }
        for key, value in values.items():
            totals[key] += float(value.detach().cpu()) * batch_size
        iterator.set_postfix(loss=f"{totals['loss']/count:.4f}", psnr=f"{totals['psnr']/count:.2f}")
    return {key: value / max(1, count) for key, value in totals.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train geometry-conditioned direct perioral completion.")
    for field, value in asdict(TrainConfig()).items():
        name = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(name, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(name, type=type(value), default=value)
    return parser.parse_args()


def main() -> None:
    cfg = TrainConfig(**vars(parse_args()))
    seed_everything(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(cfg, "train")
    val_loader = make_loader(cfg, "val")
    model = build_perioral_model(asdict(cfg)).to(device)
    if cfg.init_checkpoint:
        initial = torch.load(cfg.init_checkpoint, map_location=device, weights_only=False)
        incompatible = model.load_state_dict(initial["model"], strict=False)
        unexpected = list(incompatible.unexpected_keys)
        missing = [key for key in incompatible.missing_keys if not key.startswith("ring_residual_head.")]
        if unexpected or missing:
            raise RuntimeError(f"Incompatible init checkpoint: missing={missing}, unexpected={unexpected}")
        print(json.dumps({"initialized_from": cfg.init_checkpoint, "new_parameters": incompatible.missing_keys}))
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    perceptual = VggPerceptualLoss().to(device).eval() if cfg.use_perceptual and cfg.lambda_perceptual > 0 else None

    history = []
    best_loss = float("inf")
    for epoch in range(1, cfg.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, scaler, perceptual, device, cfg)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, None, None, perceptual, device, cfg)
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        checkpoint = {"model": model.state_dict(), "config": asdict(cfg), "epoch": epoch, "val": val_metrics}
        torch.save(checkpoint, out_dir / "last.pt")
        if epoch % max(1, cfg.save_every) == 0:
            torch.save(checkpoint, out_dir / f"epoch_{epoch:03d}.pt")
        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            torch.save(checkpoint, out_dir / "best.pt")
        print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
