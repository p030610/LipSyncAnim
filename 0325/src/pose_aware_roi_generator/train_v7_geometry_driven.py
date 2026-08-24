from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tqdm import tqdm

from .losses_v2 import VggPerceptualLoss, high_frequency_loss, laplacian_pyramid_loss, masked_gradient_loss
from .model_v7_geometry_driven import (
    GeometryDrivenDINetGenerator,
    GeometryImageProbe,
    load_v6_backbone,
    make_ema_probe,
    update_ema_probe,
)
from .train_v3 import make_loader, seed_everything
from .train_v5_dinet import deformation_regularizer, masked_charbonnier
from .train_v6_spatial import (
    TrainV6SpatialConfig,
    autocast_context,
    balanced_geometry_bce,
    dice_loss,
    lip_iou,
    perturb_geometry,
)


@dataclass
class TrainV7GeometryDrivenConfig(TrainV6SpatialConfig):
    out_dir: str = "/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v7_geometry_driven"
    epochs: int = 30
    batch_size: int = 4
    include_reference_geometry: bool = True
    init_v5_checkpoint: str = ""
    init_v6_checkpoint: str = ""
    init_probe_checkpoint: str = ""
    warp_sigma: float = 14.0
    refiner_channels: int = 32
    refiner_residual_scale: float = 0.25
    minimum_warp_mix: float = 0.25
    strict_semantic_layers: bool = True
    direct_inner_layer: bool = True
    init_v7_checkpoint: str = ""
    warp_mode: str = "dense"
    tps_regularization: float = 0.0001
    isolate_lip_appearance: bool = False
    probe_channels: int = 24
    probe_lr: float = 0.0002
    probe_ema_decay: float = 0.995
    cycle_warmup_epochs: int = 5
    lambda_probe_real: float = 1.0
    lambda_geometry_cycle: float = 3.0
    lambda_counterfactual_cycle: float = 0.5
    counterfactual_every: int = 4
    lambda_warp_lip: float = 0.15
    lambda_skin_layer: float = 2.0
    lambda_lip_layer: float = 2.0
    lambda_inner_layer: float = 3.0
    best_metric: str = "loss"
    best_mode: str = "min"


def geometry_regression_loss(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    coordinate = F.smooth_l1_loss(prediction[:, :80], target[:, :80], beta=0.01)
    teeth = F.smooth_l1_loss(prediction[:, 80:81], target[:, 80:81].clamp(0.0, 1.0), beta=0.05)
    return coordinate, teeth


def save_preview(path: Path, batch: dict[str, torch.Tensor], out: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = [
        out["masked_source"],
        batch["reference"],
        out["warped_reference_rgb"],
        out["geometry_lip_mask"].repeat(1, 3, 1, 1),
        out["geometry_inner_mouth_mask"].repeat(1, 3, 1, 1),
        out["v6_synthesis_rgb"],
        out["synthesis_rgb"],
        out["rgb"],
        batch["target"],
    ]
    labels = "masked | reference | warped ref | outer | inner | V6 | V7 synthesis | V7 ROI | target"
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
    model: GeometryDrivenDINetGenerator,
    probe: GeometryImageProbe,
    probe_ema: GeometryImageProbe,
    loader,
    optimizer,
    device: torch.device,
    cfg: TrainV7GeometryDrivenConfig,
    perceptual: VggPerceptualLoss | None,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
) -> tuple[dict[str, float], tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None]:
    training = optimizer is not None
    model.train(training)
    probe.train(training)
    probe_ema.eval()
    if perceptual is not None:
        perceptual.eval()
    names = [
        "loss", "recon", "hole", "edge", "laplacian", "high_frequency", "perceptual",
        "outside", "alpha_sparse", "confidence_sparse", "deformation", "geometry_bce",
        "geometry_dice", "geometry_rgb", "probe_coord", "probe_teeth", "cycle_coord",
        "cycle_teeth", "counterfactual_cycle", "warp_lip", "skin_layer", "lip_layer",
        "inner_layer", "lip_iou", "mse",
    ]
    totals = {name: 0.0 for name in names}
    total_count = 0
    preview = None

    for step, batch in enumerate(tqdm(loader, desc="train_v7" if training else "val_v7", leave=False)):
        target = batch["target"].to(device, non_blocking=True)
        reference = batch["reference"].to(device, non_blocking=True)
        geometry = batch["geometry"].to(device, non_blocking=True)
        pose = batch["pose"].to(device, non_blocking=True)
        reference_geometry = batch["reference_geometry"].to(device, non_blocking=True)
        reference_pose = batch["reference_pose"].to(device, non_blocking=True)
        if cfg.channels_last and device.type == "cuda":
            target = target.contiguous(memory_format=torch.channels_last)
            reference = reference.contiguous(memory_format=torch.channels_last)
        # RGB reconstruction and geometry must describe the same frame. Perturbing
        # geometry while retaining the RGB target teaches geometry invariance.
        geometry_input = geometry
        cycle_enabled = epoch > cfg.cycle_warmup_epochs

        with torch.set_grad_enabled(training):
            with autocast_context(device, cfg):
                out = model(
                    target,
                    reference,
                    geometry_input,
                    pose,
                    reference_geometry,
                    reference_pose,
                )
                real_probe_prediction = probe(target, pose)
                cycle_prediction = probe_ema(out["rgb"], pose) if cycle_enabled else None

            pred = out["rgb"].float()
            synthesis = out["synthesis_rgb"].float()
            target_f = target.float()
            hole = out["hole_mask"].float()
            outer = F.max_pool2d(hole, kernel_size=cfg.feather_radius * 2 + 1, stride=1, padding=cfg.feather_radius)
            outside = 1.0 - outer
            target_lip = out["geometry_lip_mask"].float()
            geometry_support = F.max_pool2d(
                target_lip,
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
            loss_geometry_bce = balanced_geometry_bce(out["predicted_lip_logits"].float(), target_lip)
            loss_geometry_dice = dice_loss(out["predicted_lip_logits"].float(), target_lip)
            loss_geometry_rgb = masked_charbonnier(synthesis, target_f, geometry_support)
            probe_coord, probe_teeth = geometry_regression_loss(real_probe_prediction.float(), geometry)

            cycle_coord = pred.new_tensor(0.0)
            cycle_teeth = pred.new_tensor(0.0)
            if cycle_prediction is not None:
                cycle_coord, cycle_teeth = geometry_regression_loss(cycle_prediction.float(), geometry_input)

            loss_counterfactual = pred.new_tensor(0.0)
            if (
                training
                and cycle_enabled
                and cfg.lambda_counterfactual_cycle > 0
                and cfg.counterfactual_every > 0
                and step % cfg.counterfactual_every == 0
                and target.shape[0] > 1
            ):
                permutation = torch.roll(torch.arange(target.shape[0], device=device), shifts=1)
                shuffled_geometry = geometry_input.index_select(0, permutation)
                with autocast_context(device, cfg):
                    counterfactual = model(
                        target,
                        reference,
                        shuffled_geometry,
                        pose,
                        reference_geometry,
                        reference_pose,
                    )
                    counter_prediction = probe_ema(counterfactual["rgb"], pose)
                counter_coord, counter_teeth = geometry_regression_loss(
                    counter_prediction.float(), shuffled_geometry
                )
                loss_counterfactual = counter_coord + 0.25 * counter_teeth

            lip_band = out["geometry_lip_band"].float() * out["warp_confidence"].float()
            loss_warp_lip = masked_charbonnier(out["lip_layer_rgb"].float(), target_f, lip_band)
            inner_mask = out["geometry_inner_mouth_mask"].float()
            strict_lip_band = out["geometry_lip_band"].float()
            skin_hole = hole * (1.0 - out["geometry_lip_mask"].float())
            loss_skin_layer = masked_charbonnier(out["skin_layer_rgb"].float(), target_f, skin_hole)
            loss_lip_layer = masked_charbonnier(out["lip_layer_rgb"].float(), target_f, strict_lip_band)
            loss_inner_layer = masked_charbonnier(out["inner_layer_rgb"].float(), target_f, inner_mask)
            current_iou = lip_iou(out["predicted_lip_logits"].detach().float(), target_lip)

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
                + cfg.lambda_probe_real * (probe_coord + 0.25 * probe_teeth)
                + cfg.lambda_geometry_cycle * (cycle_coord + 0.25 * cycle_teeth)
                + cfg.lambda_counterfactual_cycle * loss_counterfactual
                + cfg.lambda_warp_lip * loss_warp_lip
                + cfg.lambda_skin_layer * loss_skin_layer
                + cfg.lambda_lip_layer * loss_lip_layer
                + cfg.lambda_inner_layer * loss_inner_layer
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(probe.parameters()), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(probe.parameters()), 1.0)
                    optimizer.step()
                update_ema_probe(probe_ema, probe, cfg.probe_ema_decay)

        values = {
            "loss": loss, "recon": loss_recon, "hole": loss_hole, "edge": loss_edge,
            "laplacian": loss_lap, "high_frequency": loss_hf, "perceptual": loss_perc,
            "outside": loss_outside, "alpha_sparse": loss_alpha_sparse,
            "confidence_sparse": loss_confidence_sparse, "deformation": loss_deformation,
            "geometry_bce": loss_geometry_bce, "geometry_dice": loss_geometry_dice,
            "geometry_rgb": loss_geometry_rgb, "probe_coord": probe_coord,
            "probe_teeth": probe_teeth, "cycle_coord": cycle_coord, "cycle_teeth": cycle_teeth,
            "counterfactual_cycle": loss_counterfactual, "warp_lip": loss_warp_lip,
            "skin_layer": loss_skin_layer, "lip_layer": loss_lip_layer,
            "inner_layer": loss_inner_layer,
            "lip_iou": current_iou, "mse": F.mse_loss(pred.detach(), target_f),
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
    metrics["warp_mix"] = float(
        model.refiner.minimum_warp_mix
        + (1.0 - model.refiner.minimum_warp_mix) * torch.sigmoid(model.refiner.warp_mix_logit.detach()).cpu()
    )
    return metrics, preview


def save_checkpoint(path: Path, model, probe, probe_ema, optimizer, scaler, cfg, epoch, metrics) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "probe": probe.state_dict(),
            "probe_ema": probe_ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": asdict(cfg),
            "epoch": epoch,
            "metrics": metrics,
            "stage": "pose_aware_roi_generator_v7_geometry_driven",
        },
        path,
    )


def parse_args() -> TrainV7GeometryDrivenConfig:
    parser = argparse.ArgumentParser(description="Train V7 geometry-driven DINet renderer.")
    for field, value in asdict(TrainV7GeometryDrivenConfig()).items():
        argument = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(argument, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(argument, type=type(value), default=value)
    return TrainV7GeometryDrivenConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    if not cfg.include_reference_geometry:
        raise ValueError("V7 requires --include-reference-geometry")
    seed_everything(cfg.seed)
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    output_dir = Path(cfg.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(cfg, "train")
    val_loader = make_loader(cfg, "val")
    model = GeometryDrivenDINetGenerator(
        image_size=cfg.image_size,
        base_channels=cfg.base_channels,
        hole_width_ratio=cfg.hole_width_ratio,
        hole_height_ratio=cfg.hole_height_ratio,
        hole_center_y_ratio=cfg.hole_center_y_ratio,
        feather_radius=cfg.feather_radius,
        geometry_sigma=cfg.geometry_sigma,
        geometry_scale=cfg.geometry_scale,
        spatial_gain_init=cfg.spatial_gain_init,
        warp_sigma=cfg.warp_sigma,
        refiner_channels=cfg.refiner_channels,
        refiner_residual_scale=cfg.refiner_residual_scale,
        minimum_warp_mix=cfg.minimum_warp_mix,
        strict_semantic_layers=cfg.strict_semantic_layers,
        direct_inner_layer=cfg.direct_inner_layer,
        warp_mode=cfg.warp_mode,
        tps_regularization=cfg.tps_regularization,
        isolate_lip_appearance=cfg.isolate_lip_appearance,
    ).to(device)
    if cfg.init_v6_checkpoint:
        missing, unexpected = load_v6_backbone(model, cfg.init_v6_checkpoint, device)
        print(f"initialized_from_v6={cfg.init_v6_checkpoint}")
        print(f"v6_missing_keys={len(missing)} v6_unexpected_keys={len(unexpected)}")
    if cfg.init_v7_checkpoint:
        payload = torch.load(cfg.init_v7_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload.get("model", payload), strict=True)
        print(f"initialized_from_v7={cfg.init_v7_checkpoint}")
    probe = GeometryImageProbe(cfg.probe_channels).to(device)
    if cfg.init_probe_checkpoint:
        probe_payload = torch.load(cfg.init_probe_checkpoint, map_location=device, weights_only=False)
        probe.load_state_dict(probe_payload.get("model", probe_payload), strict=True)
        print(f"initialized_probe={cfg.init_probe_checkpoint}")
    probe_ema = make_ema_probe(probe).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": cfg.lr},
            {"params": probe.parameters(), "lr": cfg.probe_lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(cfg.amp and cfg.amp_dtype == "fp16" and device.type == "cuda")
    )
    start_epoch = 1
    if cfg.resume_checkpoint:
        payload = torch.load(cfg.resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"], strict=True)
        probe.load_state_dict(payload["probe"], strict=True)
        probe_ema.load_state_dict(payload["probe_ema"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        if "scaler" in payload:
            scaler.load_state_dict(payload["scaler"])
        start_epoch = int(payload.get("epoch", 0)) + 1
    if cfg.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        probe = probe.to(memory_format=torch.channels_last)
        probe_ema = probe_ema.to(memory_format=torch.channels_last)
    perceptual = VggPerceptualLoss().to(device).eval() if cfg.lambda_perceptual > 0 else None
    history_path = output_dir / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    prior = [float(row["val"][cfg.best_metric]) for row in history if cfg.best_metric in row.get("val", {})]
    best = min(prior) if prior else float("inf")
    print(f"device={device} train_samples={len(train_loader.dataset)} val_samples={len(val_loader.dataset)}")

    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics, _ = run_epoch(
            model, probe, probe_ema, train_loader, optimizer, device, cfg, perceptual, scaler, epoch
        )
        val_metrics, preview = run_epoch(
            model, probe, probe_ema, val_loader, None, device, cfg, perceptual, None, epoch
        )
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        score = float(val_metrics[cfg.best_metric])
        if epoch > cfg.cycle_warmup_epochs and score < best:
            best = score
            save_checkpoint(
                output_dir / "checkpoint_best.pth", model, probe, probe_ema, optimizer, scaler, cfg, epoch, val_metrics
            )
        save_checkpoint(
            output_dir / "checkpoint_last.pth", model, probe, probe_ema, optimizer, scaler, cfg, epoch, val_metrics
        )
        if epoch % max(1, cfg.save_every) == 0 or epoch == cfg.epochs:
            save_checkpoint(
                output_dir / f"checkpoint_epoch_{epoch:03d}.pth",
                model, probe, probe_ema, optimizer, scaler, cfg, epoch, val_metrics,
            )
            if preview is not None:
                save_preview(output_dir / "previews" / f"epoch_{epoch:03d}.jpg", preview[0], preview[1])
        print(
            f"epoch={epoch:03d} val_loss={val_metrics['loss']:.5f} val_psnr={val_metrics['psnr']:.2f} "
            f"probe_coord={val_metrics['probe_coord']:.5f} cycle_coord={val_metrics['cycle_coord']:.5f} "
            f"warp_mix={val_metrics['warp_mix']:.4f}"
        )


if __name__ == "__main__":
    main()
