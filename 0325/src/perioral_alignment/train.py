from __future__ import annotations

import argparse
import json
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler, Subset
from tqdm import tqdm

from conditional_gfpgan.losses import charbonnier, edge_loss, laplacian_loss, masked_mean
from conditional_gfpgan.train import load_probe
from pose_aware_roi_generator.losses_v2 import VggPerceptualLoss

from .dataset import PerioralAlignmentDataset
from .model import GeometryAnchoredAlignNet


@dataclass
class TrainConfig:
    train_manifest: str
    val_manifest: str
    out_dir: str
    geometry_probe_checkpoint: str = ""
    epochs: int = 10
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    num_workers: int = 2
    prefetch_factor: int = 3
    train_samples_per_epoch: int = 20000
    val_samples: int = 1000
    base_channels: int = 40
    max_flow_pixels: float = 6.0
    lr: float = 2e-4
    weight_decay: float = 1e-4
    amp: bool = True
    seed: int = 325
    resume_checkpoint: str = ""
    lambda_recon: float = 1.0
    lambda_hole: float = 3.0
    lambda_ring: float = 4.0
    lambda_edge: float = 1.0
    lambda_laplacian: float = 0.5
    lambda_perceptual: float = 0.02
    lambda_outside: float = 5.0
    lambda_flow: float = 1.0
    lambda_flow_smooth: float = 0.05
    lambda_flow_anchor: float = 0.25
    lambda_confidence: float = 0.10
    lambda_geometry: float = 1.0
    lambda_alpha: float = 0.05
    use_perceptual: bool = True


def make_loader(path: str, cfg: TrainConfig, training: bool) -> DataLoader:
    dataset = PerioralAlignmentDataset(path, training=training, seed=cfg.seed)
    sampler = None
    shuffle = training
    if training and 0 < cfg.train_samples_per_epoch < len(dataset):
        sampler = RandomSampler(
            dataset,
            replacement=False,
            num_samples=cfg.train_samples_per_epoch,
            generator=torch.Generator().manual_seed(cfg.seed),
        )
        shuffle = False
    elif not training and 0 < cfg.val_samples < len(dataset):
        indices = np.linspace(0, len(dataset) - 1, cfg.val_samples, dtype=np.int64)
        dataset = Subset(dataset, indices.tolist())
    kwargs = {}
    if cfg.num_workers > 0:
        kwargs["prefetch_factor"] = cfg.prefetch_factor
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        drop_last=training,
        **kwargs,
    )


def flow_smoothness(flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dx = flow[..., :, 1:] - flow[..., :, :-1]
    dy = flow[..., 1:, :] - flow[..., :-1, :]
    return 0.5 * (
        masked_mean(dx.abs(), mask[..., :, 1:])
        + masked_mean(dy.abs(), mask[..., 1:, :])
    )


def compute_losses(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    probe: torch.nn.Module | None,
    perceptual: torch.nn.Module | None,
    cfg: TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    prediction = output["output"].float()
    target = batch["target_face"].float()
    union = output["union"].float()
    hole = output["hole"].float()
    ring = output["ring"].float()
    outside = (1.0 - union).clamp(0.0, 1.0)
    flow_mask = batch["flow_valid"].float() * union
    losses = {
        "recon": charbonnier(prediction, target),
        "hole": charbonnier(prediction, target, hole),
        "ring": charbonnier(prediction, target, ring),
        "edge": edge_loss(prediction, target, union),
        "laplacian": laplacian_loss(prediction, target, union),
        "outside": charbonnier(prediction, target, outside),
        "flow": masked_mean((output["flow"].float() - batch["synthetic_flow"].float()).abs(), flow_mask),
        "flow_smooth": flow_smoothness(output["flow"].float(), union),
        "flow_anchor": masked_mean(output["flow"].float().abs(), output["core"].float()),
        "alpha": masked_mean(output["ring_alpha"].float(), ring),
    }
    losses["perceptual"] = (
        perceptual(prediction, target).float()
        if perceptual is not None and cfg.lambda_perceptual > 0
        else prediction.new_zeros(())
    )
    confidence_target = torch.exp(
        -(
            output["warped_candidate"].float().detach() - target
        ).abs().mean(dim=1, keepdim=True)
        / 0.08
    ).clamp(0.0, 1.0)
    confidence = output["confidence"].float().clamp(1e-4, 1.0 - 1e-4)
    confidence_bce = -(
        confidence_target * torch.log(confidence)
        + (1.0 - confidence_target) * torch.log1p(-confidence)
    )
    losses["confidence"] = masked_mean(confidence_bce, union)
    if probe is not None:
        decoded = probe(prediction, batch["pose6"].float())
        coordinate = F.smooth_l1_loss(decoded[:, :80], batch["geometry81"][:, :80].float())
        teeth = F.l1_loss(decoded[:, 80], batch["geometry81"][:, 80].float())
        losses["geometry"] = coordinate + 0.5 * teeth
    else:
        losses["geometry"] = prediction.new_zeros(())
    total = (
        cfg.lambda_recon * losses["recon"]
        + cfg.lambda_hole * losses["hole"]
        + cfg.lambda_ring * losses["ring"]
        + cfg.lambda_edge * losses["edge"]
        + cfg.lambda_laplacian * losses["laplacian"]
        + cfg.lambda_perceptual * losses["perceptual"]
        + cfg.lambda_outside * losses["outside"]
        + cfg.lambda_flow * losses["flow"]
        + cfg.lambda_flow_smooth * losses["flow_smooth"]
        + cfg.lambda_flow_anchor * losses["flow_anchor"]
        + cfg.lambda_confidence * losses["confidence"]
        + cfg.lambda_geometry * losses["geometry"]
        + cfg.lambda_alpha * losses["alpha"]
    )
    metrics = {name: float(value.detach()) for name, value in losses.items()}
    metrics["loss"] = float(total.detach())
    mse = F.mse_loss(prediction, target).detach().clamp_min(1e-10)
    metrics["psnr"] = float(-10.0 * torch.log10(mse))
    metrics["flow_epe"] = float(
        masked_mean(
            torch.linalg.vector_norm(output["flow"].float() - batch["synthetic_flow"].float(), dim=1, keepdim=True),
            flow_mask,
        ).detach()
    )
    return total, metrics


def run_epoch(model, loader, optimizer, scaler, probe, perceptual, device, cfg, training):
    model.train(training)
    totals: dict[str, float] = {}
    count = 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(tqdm(loader, desc="align_train" if training else "align_val", leave=False)):
        tensor_keys = (
            "source_face", "candidate_face", "raw_alpha", "target_face",
            "geometry81", "pose6", "projection63", "original_geometry81",
            "original_projection63", "synthetic_flow", "flow_valid",
        )
        for key in tensor_keys:
            batch[key] = batch[key].to(device, non_blocking=True)
        context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if cfg.amp and device.type == "cuda"
            else nullcontext()
        )
        with torch.set_grad_enabled(training), context:
            output = model(
                batch["source_face"], batch["candidate_face"], batch["raw_alpha"],
                batch["geometry81"], batch["pose6"], batch["projection63"],
                batch["original_geometry81"], batch["original_projection63"],
            )
            loss, metrics = compute_losses(output, batch, probe, perceptual, cfg)
            scaled_loss = loss / cfg.gradient_accumulation_steps
        if training:
            scaler.scale(scaled_loss).backward()
            if (step + 1) % cfg.gradient_accumulation_steps == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        batch_size = batch["source_face"].shape[0]
        count += batch_size
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value * batch_size
    return {name: value / max(count, 1) for name, value in totals.items()}


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train projection63-anchored perioral AlignNet")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--geometry-probe-checkpoint", default="")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=3)
    parser.add_argument("--train-samples-per-epoch", type=int, default=20000)
    parser.add_argument("--val-samples", type=int, default=1000)
    parser.add_argument("--base-channels", type=int, default=40)
    parser.add_argument("--max-flow-pixels", type=float, default=6.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lambda-perceptual", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument("--resume-checkpoint", default="")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-perceptual", action="store_true")
    args = vars(parser.parse_args())
    args["amp"] = not args.pop("no_amp")
    args["use_perceptual"] = not args.pop("no_perceptual")
    return TrainConfig(**args)


def main() -> None:
    cfg = parse_args()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = GeometryAnchoredAlignNet(
        base_channels=cfg.base_channels, max_flow_pixels=cfg.max_flow_pixels
    ).to(device)
    probe = load_probe(cfg.geometry_probe_checkpoint, device) if cfg.geometry_probe_checkpoint else None
    perceptual = (
        VggPerceptualLoss().to(device).eval()
        if cfg.use_perceptual and cfg.lambda_perceptual > 0
        else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    start_epoch = 1
    best = math.inf
    if cfg.resume_checkpoint:
        payload = torch.load(cfg.resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload["scaler"])
        start_epoch = int(payload["epoch"]) + 1
        best = float(payload.get("best_val_loss", best))
    train_loader = make_loader(cfg.train_manifest, cfg, True)
    val_loader = make_loader(cfg.val_manifest, cfg, False)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"device={device} trainable={parameters:,} train={len(train_loader.dataset)} val={len(val_loader.dataset)}")
    history = []
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, scaler, probe, perceptual, device, cfg, True)
        with torch.inference_mode():
            val_metrics = run_epoch(model, val_loader, None, scaler, probe, perceptual, device, cfg, False)
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(row)
        print(f"epoch={epoch:03d} val_loss={val_metrics['loss']:.6f} psnr={val_metrics['psnr']:.3f} flow_epe={val_metrics['flow_epe']:.3f}")
        payload = {
            "stage": model.architecture_version,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": asdict(cfg),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "best_val_loss": min(best, val_metrics["loss"]),
        }
        torch.save(payload, out_dir / "checkpoint_last.pth")
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            payload["best_val_loss"] = best
            torch.save(payload, out_dir / "checkpoint_best.pth")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
