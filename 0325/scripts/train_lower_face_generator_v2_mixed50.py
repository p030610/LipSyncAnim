from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator.geometry import FLESH_INDICES, JAW_INDICES, LIP_INDICES  # noqa: E402
from lower_face_generator_v2 import (  # noqa: E402
    IdentityBalancedSampler,
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
    LowerFaceGeometryProbeV2,
    LowerFaceLossV2Config,
    Mixed50RendererDataset,
    boundary_continuity_loss,
    deterministic_validation_indices,
    lower_face_generator_v2_loss,
)


MODEL_KEYS = (
    "source_rgb", "source_masked", "references_rgb", "source_points_px", "target_points_px",
    "source_geometry_xyz", "target_geometry_xyz", "reference_geometry_xyz", "geometry81",
    "reference_geometry81", "projection19", "pose6", "edit_mask", "inpaint_core_mask",
    "motion_mask", "ring_mask", "nose_exclusion_mask",
    "alpha_core_mask",
    "upper_overlap_mask", "upper_alpha_target_mask",
    "lip_oral_mask",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 3 mixed-50 GT-geometry lower-face renderer pilot.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--probe", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-count", type=int, choices=(1, 5), default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples-per-epoch", type=int, default=6000)
    parser.add_argument("--val-samples-per-identity", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--alpha-feather-radius", type=int, default=0)
    parser.add_argument(
        "--upper-boundary-mode",
        choices=(
            "legacy_horizontal",
            "pose_curved_v1",
            "anchor_curved_v2",
            "tracked_anchor_curved_v3",
            "tracked_transition_v4",
        ),
        default="legacy_horizontal",
    )
    parser.add_argument("--upper-overlap-px", type=int, default=0)
    parser.add_argument("--boundary-tracking-correction", type=float, default=0.05)
    parser.add_argument("--transition-safety-dilate-px", type=int, default=3)
    parser.add_argument("--transition-cache-dir", type=Path, default=None)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--geometry-weight", type=float, default=0.5)
    parser.add_argument("--boundary-color-weight", type=float, default=0.5)
    parser.add_argument("--boundary-gradient-weight", type=float, default=0.2)
    parser.add_argument("--ring-alpha-weight", type=float, default=0.15)
    parser.add_argument("--ring-alpha-smooth-weight", type=float, default=0.05)
    parser.add_argument("--upper-boundary-color-weight", type=float, default=0.0)
    parser.add_argument("--upper-boundary-gradient-weight", type=float, default=0.0)
    parser.add_argument("--upper-alpha-weight", type=float, default=0.0)
    parser.add_argument("--upper-paired-color-weight", type=float, default=0.0)
    parser.add_argument("--boundary-correction-regularization-weight", type=float, default=0.0)
    parser.add_argument("--boundary-low-frequency-correction", action="store_true")
    parser.add_argument("--boundary-correction-channels", type=int, default=16)
    parser.add_argument("--boundary-correction-max-residual", type=float, default=0.12)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--initialize", type=Path, default=None, help="Load model weights only and start a new optimizer/run.")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--selection-domain-mode", choices=("aggregate", "worst"), default="aggregate"
    )
    parser.add_argument(
        "--milestone-steps",
        default="",
        help="Comma-separated global optimizer steps that receive permanent checkpoints.",
    )
    return parser.parse_args()


def move(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def load_probe(path: Path, device: torch.device) -> LowerFaceGeometryProbeV2:
    state = torch.load(path, map_location="cpu", weights_only=False)
    probe = LowerFaceGeometryProbeV2(int(state.get("base_channels", 24)))
    probe.load_state_dict(state["model"])
    probe.eval().requires_grad_(False).to(device)
    return probe


def probe_loss(probe: LowerFaceGeometryProbeV2, output: torch.Tensor, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    result = probe(output)
    scale = output.new_tensor([319.0, 255.0])
    target = batch["target_points_px"] / scale
    points = F.smooth_l1_loss(result["points_normalized"] * scale / 32.0, target * scale / 32.0, beta=0.05)
    teeth = F.smooth_l1_loss(result["teeth_score"], batch["teeth_score"], beta=0.05)
    return points + 0.2 * teeth, result["points_normalized"] * scale


def gradient_distance(output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dx = ((output[..., 1:] - output[..., :-1]) - (target[..., 1:] - target[..., :-1])).abs()
    dy = ((output[..., 1:, :] - output[..., :-1, :]) - (target[..., 1:, :] - target[..., :-1, :])).abs()
    return (dx * mask[..., 1:]).sum() / (mask[..., 1:].sum() * 3).clamp_min(1) + (dy * mask[..., 1:, :]).sum() / (mask[..., 1:, :].sum() * 3).clamp_min(1)


def bgr(value: torch.Tensor) -> np.ndarray:
    image = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(image * 255 + 0.5), cv2.COLOR_RGB2BGR)


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 25), (12, 12, 12), -1)
    cv2.putText(result, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 245), 1, cv2.LINE_AA)
    return result


@torch.no_grad()
def evaluate(model, probe, loader, device, amp, preview_path: Path) -> dict:
    model.eval()
    accum = defaultdict(lambda: defaultdict(float))
    previews = defaultdict(list)
    lip_end = len(LIP_INDICES)
    jaw_end = lip_end + len(JAW_INDICES)
    for batch in tqdm(loader, desc="renderer_val", leave=False):
        batch = move(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            prediction = model(**{key: batch[key] for key in MODEL_KEYS})
            probe_output = probe(prediction["output"])
            probe_source = probe(batch["source_rgb"])
        scale = batch["target_rgb"].new_tensor([319.0, 255.0])
        target_points = batch["target_points_px"].float()
        output_points = probe_output["points_normalized"].float() * scale
        source_points = probe_source["points_normalized"].float() * scale
        output_distance = (output_points - target_points).square().sum(-1).sqrt()
        source_distance = (source_points - target_points).square().sum(-1).sqrt()
        edit = batch["edit_mask"]
        mse = ((prediction["output"] - batch["target_rgb"]).square() * edit).sum((1, 2, 3)) / (edit.sum((1, 2, 3)) * 3).clamp_min(1)
        grad = torch.stack([gradient_distance(prediction["output"][i:i+1], batch["target_rgb"][i:i+1], batch["lip_oral_mask"][i:i+1]) for i in range(len(mse))])
        exterior = ((prediction["output"] - batch["source_rgb"]).abs() * (1 - edit)).flatten(1).max(1).values
        teeth = (probe_output["teeth_score"].float() - batch["teeth_score"].float()).abs().flatten()
        entropy = -(prediction["reference_weights"].float() * prediction["reference_weights"].float().clamp_min(1e-8).log()).sum(1)
        boundary_metrics = [
            boundary_continuity_loss(
                prediction["output"][i:i + 1], batch["source_rgb"][i:i + 1],
                prediction["alpha"][i:i + 1], batch["edit_mask"][i:i + 1],
                prediction["opaque_core"][i:i + 1], batch["ring_mask"][i:i + 1],
                batch["nose_exclusion_mask"][i:i + 1],
                batch["upper_overlap_mask"][i:i + 1],
                batch["upper_alpha_target_mask"][i:i + 1],
            )
            for i in range(len(mse))
        ]
        for index, domain in enumerate(batch["domain"]):
            values = accum[str(domain)]
            values["count"] += 1
            values["mse"] += float(mse[index])
            values["geom"] += float(output_distance[index].mean())
            values["source_geom"] += float(source_distance[index].mean())
            values["lip"] += float(output_distance[index, :lip_end].mean())
            values["jaw"] += float(output_distance[index, lip_end:jaw_end].mean())
            values["flesh"] += float(output_distance[index, jaw_end:].mean())
            values["teeth"] += float(teeth[index])
            values["gradient"] += float(grad[index])
            values["exterior"] = max(values["exterior"], float(exterior[index]))
            values["entropy"] += float(entropy[index])
            for key, value in boundary_metrics[index].items():
                values[key] += float(value)
            if len(previews[str(domain)]) < 4:
                alpha = prediction["alpha"][index].repeat(3, 1, 1)
                previews[str(domain)].append(np.concatenate([
                    label(bgr(batch["source_rgb"][index]), "independent source"),
                    label(bgr(batch["source_masked"][index]), "masked source"),
                    label(bgr(batch["references_rgb"][index, 0]), "reference 1"),
                    label(bgr(batch["target_rgb"][index]), "target GT"),
                    label(bgr(prediction["output"][index]), "generated"),
                    label(bgr(alpha), "alpha"),
                ], axis=1))
    report = {}
    aggregate = defaultdict(float)
    total = 0.0
    for domain, values in sorted(accum.items()):
        count = values["count"]
        report[domain] = {
            "samples": int(count), "edit_psnr": -10 * math.log10(max(values["mse"] / count, 1e-12)),
            "probe_geometry_error_px": values["geom"] / count,
            "source_copy_geometry_error_px": values["source_geom"] / count,
            "lip_error_px": values["lip"] / count, "jaw_error_px": values["jaw"] / count,
            "flesh_error_px": values["flesh"] / count, "teeth_mae": values["teeth"] / count,
            "lip_gradient_l1": values["gradient"] / count, "exterior_max_abs": values["exterior"],
            "reference_weight_entropy": values["entropy"] / count,
            "boundary_color_l1": values["boundary_color"] / count,
            "boundary_gradient_l1": values["boundary_gradient"] / count,
            "ring_alpha_l1": values["ring_alpha"] / count,
            "ring_alpha_smooth": values["ring_alpha_smooth"] / count,
            "upper_boundary_color_l1": values["upper_boundary_color"] / count,
            "upper_boundary_gradient_l1": values["upper_boundary_gradient"] / count,
            "upper_alpha_l1": values["upper_alpha"] / count,
            "upper_paired_color_l1": values["upper_paired_color"] / count,
        }
        total += count
        for key in (
            "mse", "geom", "source_geom", "lip", "jaw", "flesh", "teeth", "gradient", "entropy",
            "boundary_color", "boundary_gradient", "ring_alpha", "ring_alpha_smooth",
            "upper_boundary_color", "upper_boundary_gradient", "upper_alpha",
            "upper_paired_color",
        ):
            aggregate[key] += values[key]
        aggregate["exterior"] = max(aggregate["exterior"], values["exterior"])
    report["aggregate"] = {
        "samples": int(total), "edit_psnr": -10 * math.log10(max(aggregate["mse"] / total, 1e-12)),
        "probe_geometry_error_px": aggregate["geom"] / total,
        "source_copy_geometry_error_px": aggregate["source_geom"] / total,
        "lip_error_px": aggregate["lip"] / total, "jaw_error_px": aggregate["jaw"] / total,
        "flesh_error_px": aggregate["flesh"] / total, "teeth_mae": aggregate["teeth"] / total,
        "lip_gradient_l1": aggregate["gradient"] / total, "exterior_max_abs": aggregate["exterior"],
        "reference_weight_entropy": aggregate["entropy"] / total,
        "boundary_color_l1": aggregate["boundary_color"] / total,
        "boundary_gradient_l1": aggregate["boundary_gradient"] / total,
        "ring_alpha_l1": aggregate["ring_alpha"] / total,
        "ring_alpha_smooth": aggregate["ring_alpha_smooth"] / total,
        "upper_boundary_color_l1": aggregate["upper_boundary_color"] / total,
        "upper_boundary_gradient_l1": aggregate["upper_boundary_gradient"] / total,
        "upper_alpha_l1": aggregate["upper_alpha"] / total,
        "upper_paired_color_l1": aggregate["upper_paired_color"] / total,
    }
    rows = []
    for domain in ("hdtf", "voxceleb2"):
        rows.extend(previews.get(domain, []))
    if rows:
        cv2.imwrite(str(preview_path), np.concatenate(rows, axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    model.train()
    return report


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("startup=building_train_dataset", flush=True)
    train_dataset = Mixed50RendererDataset(
        args.index, args.split, "train", args.reference_count, args.seed,
        args.upper_boundary_mode, args.upper_overlap_px,
        boundary_tracking_correction=args.boundary_tracking_correction,
        transition_safety_dilate_px=args.transition_safety_dilate_px,
        transition_cache_dir=args.transition_cache_dir,
    )
    print("startup=building_validation_dataset", flush=True)
    val_dataset = Mixed50RendererDataset(
        args.index, args.split, "val", args.reference_count, args.seed + 1,
        args.upper_boundary_mode, args.upper_overlap_px,
        boundary_tracking_correction=args.boundary_tracking_correction,
        transition_safety_dilate_px=args.transition_safety_dilate_px,
        transition_cache_dir=args.transition_cache_dir,
    )
    print("startup=building_samplers", flush=True)
    sampler = IdentityBalancedSampler(train_dataset, args.samples_per_epoch, args.seed)
    val_indices = deterministic_validation_indices(val_dataset, args.val_samples_per_identity)
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    if args.num_workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    train_loader = DataLoader(train_dataset, sampler=sampler, drop_last=True, **options)
    val_loader = DataLoader(Subset(val_dataset, val_indices), shuffle=False, **options)
    print("startup=building_models", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    config = LowerFaceGeneratorV2Config(
        base_channels=args.base_channels,
        reference_count=args.reference_count,
        alpha_feather_radius=args.alpha_feather_radius,
        boundary_low_frequency_correction=args.boundary_low_frequency_correction,
        boundary_correction_channels=args.boundary_correction_channels,
        boundary_correction_max_residual=args.boundary_correction_max_residual,
    )
    model = LowerFaceGeneratorV2(config).to(device)
    probe = load_probe(args.probe, device)
    print("startup=building_optimizer", flush=True)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.99), weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_config = LowerFaceLossV2Config(
        boundary_color_weight=args.boundary_color_weight,
        boundary_gradient_weight=args.boundary_gradient_weight,
        ring_alpha_weight=args.ring_alpha_weight,
        ring_alpha_smooth_weight=args.ring_alpha_smooth_weight,
        upper_boundary_color_weight=args.upper_boundary_color_weight,
        upper_boundary_gradient_weight=args.upper_boundary_gradient_weight,
        upper_alpha_weight=args.upper_alpha_weight,
        upper_paired_color_weight=args.upper_paired_color_weight,
        boundary_correction_regularization_weight=args.boundary_correction_regularization_weight,
    )
    milestone_steps = {
        int(value) for value in args.milestone_steps.split(",") if value.strip()
    }
    start_epoch, global_step, best_score, history = 0, 0, -math.inf, []
    if args.initialize:
        print(f"startup=loading_initialization path={args.initialize}", flush=True)
        state = torch.load(args.initialize, map_location="cpu", weights_only=False)
        if state.get("architecture") != model.architecture_version:
            raise ValueError(f"Incompatible initialization architecture: {state.get('architecture')}")
        incompatible = model.load_state_dict(state["model"], strict=False)
        allowed_missing = (
            {key for key in model.state_dict() if key.startswith("boundary_corrector.")}
            if args.boundary_low_frequency_correction
            else set()
        )
        unexpected_missing = set(incompatible.missing_keys) - allowed_missing
        if unexpected_missing or incompatible.unexpected_keys:
            raise ValueError(
                "Incompatible initialization keys: "
                f"missing={sorted(unexpected_missing)} unexpected={incompatible.unexpected_keys}"
            )
        if incompatible.missing_keys:
            print(f"initialized_new_parameters={len(incompatible.missing_keys)}", flush=True)
        print(f"initialized_model={args.initialize} source_epoch={state.get('epoch')}", flush=True)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"])
        global_step = int(state.get("global_step", start_epoch * len(train_loader)))
        best_score = float(state.get("best_score", -math.inf))
        history_path = args.output_dir / "history.json"
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
            history = [row for row in history if int(row.get("epoch", 0)) <= start_epoch]
            print(f"resumed_history_rows={len(history)}", flush=True)
    print(f"device={device} references={args.reference_count} train_frames={len(train_dataset):,} sampled/epoch={len(sampler):,} val={len(val_indices):,} parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    if args.eval_only:
        validation = evaluate(model, probe, val_loader, device, amp, args.output_dir / "preview_eval.jpg")
        (args.output_dir / "evaluation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(validation["aggregate"], indent=2), flush=True)
        return
    for epoch in range(start_epoch + 1, args.epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        running = defaultdict(float)
        progress = tqdm(train_loader, desc=f"renderer_r{args.reference_count} e{epoch:03d}")
        for step, batch in enumerate(progress, 1):
            batch = move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                prediction = model(**{key: batch[key] for key in MODEL_KEYS})
                base_loss, metrics = lower_face_generator_v2_loss(prediction, batch, loss_config)
                geometry, _ = probe_loss(probe, prediction["output"], batch)
                loss = base_loss + args.geometry_weight * geometry
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            running["total"] += float(loss.detach())
            running["geometry"] += float(geometry.detach())
            for key, value in metrics.items():
                running[key] += float(value)
            if step % 20 == 0:
                progress.set_postfix(loss=f"{running['total']/step:.4f}", geom=f"{running['geometry']/step:.4f}")
        validation = evaluate(model, probe, val_loader, device, amp, args.output_dir / f"preview_epoch_{epoch:03d}.jpg")
        metric = validation["aggregate"]
        def selection_score(values: dict) -> float:
            return float(
                values["edit_psnr"]
                - 0.5 * values["probe_geometry_error_px"]
                - 10 * values["lip_gradient_l1"]
            )

        domain_scores = {
            domain: selection_score(validation[domain])
            for domain in ("hdtf", "voxceleb2")
        }
        score = (
            min(domain_scores.values())
            if args.selection_domain_mode == "worst"
            else selection_score(metric)
        )
        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train": {key: value / max(len(train_loader), 1) for key, value in running.items()},
            "validation": validation,
            "domain_selection_scores": domain_scores,
            "selection_score": score,
        }
        history.append(row)
        state = {"architecture": model.architecture_version, "config": config.__dict__, "epoch": epoch, "global_step": global_step, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "best_score": max(best_score, score), "metrics": validation, "args": vars(args)}
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        if score > best_score:
            best_score = score
            state["best_score"] = best_score
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        if global_step in milestone_steps:
            torch.save(state, args.output_dir / f"checkpoint_step_{global_step:06d}.pth")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2, default=str) + "\n", encoding="utf-8")
        (args.output_dir / "evaluation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
        print(
            f"epoch={epoch:03d} global_step={global_step:,} "
            f"psnr={metric['edit_psnr']:.2f} geometry={metric['probe_geometry_error_px']:.2f}px "
            f"source_baseline={metric['source_copy_geometry_error_px']:.2f}px "
            f"domain_scores={domain_scores} score={score:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
