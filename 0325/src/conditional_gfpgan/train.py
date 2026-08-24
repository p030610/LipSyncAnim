from __future__ import annotations

import argparse
import json
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from pose_aware_roi_generator.audio_conditioning import AudioWindowSpec
from pose_aware_roi_generator.model_v7_geometry_driven import GeometryImageProbe

from .dataset import ConditionalGFPGANDataset
from .losses import charbonnier, edge_loss, laplacian_loss, masked_mean
from .model import ConditionalGFPGANEnhancer, load_gfpgan_prior


@dataclass
class TrainConfig:
    train_manifest: str
    val_manifest: str
    out_dir: str
    vendor_root: str
    gfpgan_checkpoint: str
    geometry_probe_checkpoint: str = ""
    init_checkpoint: str = ""
    resume_checkpoint: str = ""
    stage: str = "adapters"
    epochs: int = 3
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    num_workers: int = 0
    lr: float = 1e-4
    weight_decay: float = 1e-4
    amp: bool = True
    seed: int = 42
    lambda_recon: float = 1.0
    lambda_mouth: float = 2.0
    lambda_edge: float = 0.5
    lambda_laplacian: float = 0.5
    lambda_outside: float = 2.0
    lambda_alpha: float = 0.05
    lambda_geometry: float = 1.0
    geometry_teeth_weight: float = 0.5
    save_every: int = 1


def make_dataset(path: str) -> ConditionalGFPGANDataset:
    return ConditionalGFPGANDataset(
        path,
        audio_spec=AudioWindowSpec(
            video_to_audio_scale=2.0,
            contexts=(1, 2, 3),
            speed_aware=True,
        ),
    )


def make_loader(dataset, cfg: TrainConfig, training: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=training,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        drop_last=training and len(dataset) >= cfg.batch_size,
    )


def load_probe(path: str, device: torch.device) -> GeometryImageProbe | None:
    if not path:
        return None
    payload = torch.load(path, map_location=device, weights_only=False)
    base_channels = int(payload.get("config", {}).get("base_channels", 24))
    probe = GeometryImageProbe(base_channels).to(device)
    probe.load_state_dict(payload["model"], strict=True)
    probe.eval()
    for parameter in probe.parameters():
        parameter.requires_grad_(False)
    return probe


def crop_rois(
    image: torch.Tensor,
    boxes: torch.Tensor,
    size: int = 192,
) -> torch.Tensor:
    height, width = image.shape[-2:]
    box = boxes.to(device=image.device, dtype=image.dtype)
    x = box[:, 0:1, None].clamp(0, width - 1)
    y = box[:, 1:2, None].clamp(0, height - 1)
    box_width = torch.minimum(box[:, 2:3, None].clamp_min(1.0), width - x)
    box_height = torch.minimum(box[:, 3:4, None].clamp_min(1.0), height - y)
    output_coordinates = (
        torch.arange(size, device=image.device, dtype=image.dtype) + 0.5
    )
    relative_x = output_coordinates[None, None, :] * box_width / size
    relative_y = output_coordinates[None, :, None] * box_height / size
    relative_x = torch.maximum(
        torch.minimum(relative_x, box_width - 0.5),
        relative_x.new_tensor(0.5),
    )
    relative_y = torch.maximum(
        torch.minimum(relative_y, box_height - 0.5),
        relative_y.new_tensor(0.5),
    )
    source_x = x + relative_x
    source_y = y + relative_y
    grid_x = (2.0 * source_x / width - 1.0).expand(-1, size, -1)
    grid_y = (2.0 * source_y / height - 1.0).expand(-1, -1, size)
    grid = torch.stack((grid_x, grid_y), dim=-1)
    return F.grid_sample(
        image,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )


def autocast_context(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def save_preview(
    path: Path,
    batch: dict[str, torch.Tensor],
    output: dict[str, torch.Tensor],
) -> None:
    tiles = [
        batch["raw_face"][0],
        output["prior"][0],
        output["enhanced"][0],
        batch["target_face"][0],
    ]
    images = []
    for tensor in tiles:
        image = np.uint8(
            np.clip(tensor.detach().cpu().permute(1, 2, 0).numpy(), 0, 1)
            * 255
            + 0.5
        )
        images.append(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    canvas = np.concatenate(images, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def run_epoch(
    model: ConditionalGFPGANEnhancer,
    loader: DataLoader,
    probe: GeometryImageProbe | None,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    cfg: TrainConfig,
    epoch: int,
) -> tuple[dict[str, float], tuple[dict, dict] | None]:
    training = optimizer is not None
    model.train(training)
    if probe is not None:
        probe.eval()
    totals: dict[str, float] = {}
    count = 0
    preview = None
    accumulation = max(1, cfg.gradient_accumulation_steps)
    if training:
        optimizer.zero_grad(set_to_none=True)
    grad_context = nullcontext() if training else torch.no_grad()
    with grad_context:
        for step, batch in enumerate(
            tqdm(loader, desc="enhancer_train" if training else "enhancer_val", leave=False)
        ):
            tensor_keys = (
                "raw_face",
                "raw_alpha",
                "target_face",
                "geometry81",
                "pose6",
                "projection63",
                "roi_box",
                "audio_window",
            )
            for key in tensor_keys:
                batch[key] = batch[key].to(device, non_blocking=True)
            with autocast_context(device, cfg.amp):
                output = model(
                    batch["raw_face"],
                    batch["raw_alpha"],
                    batch["geometry81"],
                    batch["pose6"],
                    batch["projection63"],
                    batch["roi_box"],
                    batch["audio_window"],
                )
                prediction = output["enhanced"]
                target = batch["target_face"]
                support = output["support"]
                outside = 1.0 - support
                loss_recon = charbonnier(prediction, target)
                loss_mouth = charbonnier(prediction, target, support)
                loss_edge = edge_loss(prediction, target, support)
                loss_laplacian_value = laplacian_loss(
                    prediction, target, support
                )
                loss_outside = masked_mean(
                    (prediction - batch["raw_face"]).abs(), outside
                )
                loss_alpha = masked_mean(output["alpha"], outside)

                loss_geometry = prediction.new_tensor(0.0)
                loss_geometry_coord = prediction.new_tensor(0.0)
                loss_geometry_teeth = prediction.new_tensor(0.0)
                if probe is not None:
                    enhanced_roi = crop_rois(prediction, batch["roi_box"])
                    predicted_geometry = probe(enhanced_roi, batch["pose6"])
                    loss_geometry_coord = F.smooth_l1_loss(
                        predicted_geometry[:, :80].float(),
                        batch["geometry81"][:, :80].float(),
                        beta=0.01,
                    )
                    loss_geometry_teeth = F.smooth_l1_loss(
                        predicted_geometry[:, 80:81].float(),
                        batch["geometry81"][:, 80:81].float(),
                        beta=0.05,
                    )
                    loss_geometry = (
                        loss_geometry_coord
                        + cfg.geometry_teeth_weight * loss_geometry_teeth
                    )
                loss = (
                    cfg.lambda_recon * loss_recon
                    + cfg.lambda_mouth * loss_mouth
                    + cfg.lambda_edge * loss_edge
                    + cfg.lambda_laplacian * loss_laplacian_value
                    + cfg.lambda_outside * loss_outside
                    + cfg.lambda_alpha * loss_alpha
                    + cfg.lambda_geometry * loss_geometry
                )

            if training:
                backward = loss / accumulation
                should_step = (step + 1) % accumulation == 0 or step + 1 == len(loader)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(backward).backward()
                    if should_step:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], 1.0
                        )
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    backward.backward()
                    if should_step:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], 1.0
                        )
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

            mse = (prediction.detach() - target).square().mean()
            values = {
                "loss": loss,
                "recon": loss_recon,
                "mouth": loss_mouth,
                "edge": loss_edge,
                "laplacian": loss_laplacian_value,
                "outside": loss_outside,
                "alpha_outside": loss_alpha,
                "geometry": loss_geometry,
                "geometry_coord": loss_geometry_coord,
                "geometry_teeth": loss_geometry_teeth,
                "mse": mse,
            }
            batch_size = prediction.shape[0]
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * batch_size
            count += batch_size
            if preview is None:
                preview = (batch, output)
    metrics = {name: value / max(1, count) for name, value in totals.items()}
    metrics["psnr"] = -10.0 * math.log10(max(metrics.get("mse", 1.0), 1e-12))
    return metrics, preview


def save_checkpoint(
    path: Path,
    model: ConditionalGFPGANEnhancer,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    cfg: TrainConfig,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "config": asdict(cfg),
            "epoch": epoch,
            "metrics": metrics,
            "stage": "conditional_gfpgan_raw_roi_enhancer",
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train conditional GFPGAN raw ROI enhancer")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--vendor-root", default="0325/vendor/videoretalking/GFPGAN")
    parser.add_argument("--gfpgan-checkpoint", default=r"C:\VideoRetalking\checkpoints\GFPGANv1.3.pth")
    parser.add_argument("--geometry-probe-checkpoint", default="0325/runs/hdtf_geometry_image_probe_frontal2d_v2/checkpoint_best.pth")
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument("--resume-checkpoint", default="")
    parser.add_argument("--stage", choices=("adapters", "sft", "decoder_high"), default="adapters")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    cfg = TrainConfig(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        out_dir=args.out_dir,
        vendor_root=args.vendor_root,
        gfpgan_checkpoint=args.gfpgan_checkpoint,
        geometry_probe_checkpoint=args.geometry_probe_checkpoint,
        init_checkpoint=args.init_checkpoint,
        resume_checkpoint=args.resume_checkpoint,
        stage=args.stage,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_workers=args.num_workers,
        lr=args.lr,
        amp=not args.no_amp,
    )
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2), encoding="utf-8"
    )

    model = ConditionalGFPGANEnhancer(cfg.vendor_root).to(device)
    start_epoch = 1
    resume_payload = None
    if cfg.resume_checkpoint:
        resume_payload = torch.load(cfg.resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(resume_payload["model"], strict=True)
        start_epoch = int(resume_payload["epoch"]) + 1
    elif cfg.init_checkpoint:
        payload = torch.load(cfg.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"], strict=True)
    else:
        load_gfpgan_prior(model, cfg.gfpgan_checkpoint)
    model.set_train_stage(cfg.stage)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    if resume_payload is not None:
        optimizer.load_state_dict(resume_payload["optimizer"])
        if resume_payload.get("scaler"):
            scaler.load_state_dict(resume_payload["scaler"])

    train_loader = make_loader(make_dataset(cfg.train_manifest), cfg, True)
    val_loader = make_loader(make_dataset(cfg.val_manifest), cfg, False)
    probe = load_probe(cfg.geometry_probe_checkpoint, device)
    print(
        f"device={device} stage={cfg.stage} train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} trainable={sum(p.numel() for p in trainable):,}",
        flush=True,
    )
    history_path = out_dir / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    best_psnr = max((row["val"]["psnr"] for row in history), default=-math.inf)
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics, _ = run_epoch(
            model, train_loader, probe, optimizer, scaler, device, cfg, epoch
        )
        val_metrics, preview = run_epoch(
            model, val_loader, probe, None, None, device, cfg, epoch
        )
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        save_checkpoint(
            out_dir / "checkpoint_last.pth",
            model,
            optimizer,
            scaler,
            cfg,
            epoch,
            val_metrics,
        )
        if epoch % cfg.save_every == 0:
            save_checkpoint(
                out_dir / f"checkpoint_epoch_{epoch:03d}.pth",
                model,
                optimizer,
                scaler,
                cfg,
                epoch,
                val_metrics,
            )
        if val_metrics["psnr"] > best_psnr:
            best_psnr = val_metrics["psnr"]
            save_checkpoint(
                out_dir / "checkpoint_best.pth",
                model,
                optimizer,
                scaler,
                cfg,
                epoch,
                val_metrics,
            )
        if preview is not None:
            save_preview(out_dir / f"preview_epoch_{epoch:03d}.jpg", *preview)
        print(
            f"epoch={epoch:03d} train_loss={train_metrics['loss']:.5f} "
            f"val_loss={val_metrics['loss']:.5f} val_psnr={val_metrics['psnr']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
