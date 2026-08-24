from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    CachedTextureDatasetV4, DomainIdentityBalancedStructureSamplerV4,
    LowerFaceCompositorV4C, LowerFaceCompositorV4CConfig,
    LowerFaceCompositorV4D, LowerFaceCompositorV4DConfig,
    LowerFaceGeometryProbeV2, LowerFaceStructureV4, LowerFaceStructureV4Config,
    LowerFaceTextureV4, LowerFaceTextureV4Config, boundary_continuity_loss,
    deterministic_structure_validation_indices_v4, lower_face_compositor_v4c_loss,
    lower_face_compositor_v4d_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V4C boundary-calibrated lower-face compositor.")
    parser.add_argument("--architecture", choices=("v4c", "v4d"), default="v4c")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--texture-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_final/checkpoint_best.pth")
    parser.add_argument("--probe-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_compositor_v4c_pilot")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples-per-epoch", type=int, default=3000)
    parser.add_argument("--val-samples-per-identity", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=419)
    return parser.parse_args()


def load_texture(path: Path) -> LowerFaceTextureV4:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("architecture") != LowerFaceTextureV4.architecture_version:
        raise ValueError(f"Not a V4B checkpoint: {path}")
    structure_state = {name[len("structure."):]: value for name, value in state["model"].items() if name.startswith("structure.")}
    structure_config = LowerFaceStructureV4Config(
        image_height=state["config"]["image_height"], image_width=state["config"]["image_width"]
    )
    # Infer V4A channels from the checkpoint to avoid coupling V4C to a path.
    first = structure_state["enc0.body.0.weight"]
    structure_config = LowerFaceStructureV4Config(
        image_height=state["config"]["image_height"], image_width=state["config"]["image_width"],
        base_channels=int(first.shape[0]),
    )
    structure = LowerFaceStructureV4(structure_config)
    structure.load_state_dict(structure_state)
    texture = LowerFaceTextureV4(structure, LowerFaceTextureV4Config(**state["config"]))
    texture.load_state_dict(state["model"])
    return texture.eval().requires_grad_(False)


def load_probe(path: Path) -> LowerFaceGeometryProbeV2:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = LowerFaceGeometryProbeV2(int(state.get("base_channels", 24)))
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False).cuda()


def move(batch: dict) -> dict:
    return {key: value.cuda(non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def inputs(batch: dict) -> dict:
    names = (
        "source_rgb", "source_masked", "references_rgb", "target_points_px",
        "reference_points_px", "geometry81", "edit_mask", "lip_oral_mask",
        "motion_mask", "ring_mask", "nose_exclusion_mask", "alpha_core_mask",
        "upper_overlap_mask", "upper_alpha_target_mask",
    )
    return {name: batch[name] for name in names}


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (value * mask).sum((1, 2, 3)) / (mask.sum((1, 2, 3)) * value.shape[1]).clamp_min(1.0)


def boundary_metrics(output: torch.Tensor, batch: dict, alpha: torch.Tensor) -> dict[str, torch.Tensor]:
    return boundary_continuity_loss(
        output, batch["source_rgb"], alpha, batch["edit_mask"], batch["alpha_core_mask"],
        batch["ring_mask"], batch["nose_exclusion_mask"], batch["upper_overlap_mask"],
        batch["upper_alpha_target_mask"],
    )


def image(value: torch.Tensor, label: str) -> np.ndarray:
    rgb = np.uint8(value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + .5)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 24), (12, 12, 12), -1)
    cv2.putText(bgr, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .43, (245,245,245), 1, cv2.LINE_AA)
    return bgr


def adjacent_validation_indices(dataset: CachedTextureDatasetV4, pairs_per_domain: int = 8) -> list[int]:
    previous: dict[int, tuple[int, int]] = {}
    counts = defaultdict(int)
    selected: list[int] = []
    for index, (clip_index, frame, _) in enumerate(dataset.records):
        domain = str(dataset.rows[clip_index]["domain"])
        prior = previous.get(clip_index)
        if prior is not None and frame - prior[0] <= 2 and counts[domain] < pairs_per_domain:
            selected.extend([prior[1], index]); counts[domain] += 1
        previous[clip_index] = (frame, index)
    return selected


@torch.no_grad()
def evaluate(model, probe: LowerFaceGeometryProbeV2, loader: DataLoader, out: Path, epoch: int) -> dict:
    model.eval()
    metrics = defaultdict(lambda: defaultdict(list))
    previews = defaultdict(list)
    temporal = defaultdict(list)
    scale_xy = torch.tensor([319.0, 255.0], device="cuda")
    for raw in tqdm(loader, desc="v4c_val", leave=False):
        batch = move(raw)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = model(**inputs(batch), temporal_ema=0.0)
            base = prediction["base"]
            pred_probe = probe(prediction["output"])
            base_probe = probe(base["output"])
        current_boundary = boundary_metrics(prediction["output"].float(), batch, prediction["alpha"].float())
        base_boundary = boundary_metrics(base["output"].float(), batch, base["alpha"].float())
        lip = batch["lip_oral_mask"]
        lip_drift = masked_mean((prediction["output"] - base["output"]).abs(), lip)
        motion_authority_drift = masked_mean(
            (prediction["output"] - base["output"]).abs(), prediction["authority_mask"]
        )
        geometry_drift = ((pred_probe["points_normalized"].float() - base_probe["points_normalized"].float()) * scale_xy).norm(dim=-1).mean(1)
        target_mse = masked_mean((prediction["output"] - batch["target_rgb"]).square(), batch["edit_mask"])
        base_mse = masked_mean((base["output"] - batch["target_rgb"]).square(), batch["edit_mask"])
        for i, domain in enumerate(batch["domain"]):
            row = metrics[str(domain)]
            row["mse"].append(float(target_mse[i]))
            row["base_mse"].append(float(base_mse[i]))
            row["boundary_color"].append(float(current_boundary["boundary_color"]))
            row["base_boundary_color"].append(float(base_boundary["boundary_color"]))
            row["boundary_gradient"].append(float(current_boundary["boundary_gradient"]))
            row["base_boundary_gradient"].append(float(base_boundary["boundary_gradient"]))
            row["lip_detail_drift"].append(float(lip_drift[i]))
            row["motion_authority_drift"].append(float(motion_authority_drift[i]))
            row["geometry_drift_px"].append(float(geometry_drift[i]))
            temporal[str(batch["clip_id"][i])].append((
                int(batch["frame_index"][i]), prediction["color_scale"][i].float().cpu().flatten(),
                prediction["color_bias"][i].float().cpu().flatten(), str(domain),
            ))
            if len(previews[str(domain)]) < 3:
                support = prediction["calibration_support"][i].repeat(3, 1, 1)
                residual = (prediction["boundary_correction"][i] * 4 + .5).clamp(0, 1)
                correction_label = "context field x4" if model.architecture_version.endswith("v4d") else "ring residual x4"
                previews[str(domain)].append(np.concatenate([
                    image(batch["source_rgb"][i], "source"), image(base["output"][i], "V4B base"),
                    image(prediction["calibrated_completion"][i], "color calibrated"),
                    image(support, "skin calibration support"), image(residual, correction_label),
                    image(prediction["output"][i], model.architecture_version), image(batch["target_rgb"][i], "target GT"),
                ], axis=1))
    domains = {}
    for domain, values in metrics.items():
        domains[domain] = {name: float(np.mean(rows)) for name, rows in values.items() if name not in {"mse", "base_mse"}}
        domains[domain]["edit_psnr"] = -10 * math.log10(max(float(np.mean(values["mse"])), 1e-12))
        domains[domain]["base_edit_psnr"] = -10 * math.log10(max(float(np.mean(values["base_mse"])), 1e-12))
        domains[domain]["edit_psnr_delta"] = domains[domain]["edit_psnr"] - domains[domain]["base_edit_psnr"]
        domains[domain]["boundary_color_improvement"] = domains[domain]["base_boundary_color"] - domains[domain]["boundary_color"]
        domains[domain]["boundary_gradient_improvement"] = domains[domain]["base_boundary_gradient"] - domains[domain]["boundary_gradient"]
        domains[domain]["samples"] = len(values["mse"])
    raw_jitter, ema_jitter = defaultdict(list), defaultdict(list)
    for rows in temporal.values():
        rows.sort(key=lambda item: item[0])
        previous_raw = previous_ema = None
        previous_frame = None
        for frame, scale, bias, domain in rows:
            vector = torch.cat([scale, bias])
            filtered = vector if previous_ema is None or previous_frame is None or frame - previous_frame > 2 else .9 * previous_ema + .1 * vector
            if previous_raw is not None and previous_frame is not None and frame - previous_frame <= 2:
                raw_jitter[domain].append(float((vector - previous_raw).abs().mean()))
                ema_jitter[domain].append(float((filtered - previous_ema).abs().mean()))
            previous_raw, previous_ema, previous_frame = vector, filtered, frame
    for domain in domains:
        domains[domain]["raw_color_parameter_jitter"] = float(np.mean(raw_jitter[domain])) if raw_jitter[domain] else 0.0
        domains[domain]["ema_color_parameter_jitter"] = float(np.mean(ema_jitter[domain])) if ema_jitter[domain] else 0.0
    gate = {
        "boundary_color_improves": all(v["boundary_color_improvement"] > 0 for v in domains.values()),
        "boundary_gradient_not_regressed": all(v["boundary_gradient_improvement"] >= -0.002 for v in domains.values()),
        "lip_detail_preserved": all(v["lip_detail_drift"] <= 0.01 for v in domains.values()),
        "motion_authority_exact": all(v["motion_authority_drift"] <= 1e-6 for v in domains.values()),
        "geometry_probe_preserved": all(v["geometry_drift_px"] <= 2.0 for v in domains.values()),
        "temporal_filter_reduces_parameter_jitter": all(v["ema_color_parameter_jitter"] <= v["raw_color_parameter_jitter"] + 1e-8 for v in domains.values()),
    }
    report = {"epoch": epoch, "domains": domains, "gate": {**gate, "passed": all(gate.values())}}
    panels = [panel for domain in sorted(previews) for panel in previews[domain]]
    if panels:
        cv2.imwrite(str(out / f"preview_epoch_{epoch:03d}.jpg"), np.concatenate(panels), [cv2.IMWRITE_JPEG_QUALITY, 95])
    model.train()
    return report


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("V4C training requires CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = CachedTextureDatasetV4(args.index, args.split, "train", args.cache, seed=args.seed)
    val = CachedTextureDatasetV4(args.index, args.split, "val", args.cache, seed=args.seed + 1)
    sampler = DomainIdentityBalancedStructureSamplerV4(train, args.samples_per_epoch, args.seed)
    val_indices = deterministic_structure_validation_indices_v4(val, args.val_samples_per_identity)
    val_indices = sorted(set(val_indices + adjacent_validation_indices(val)))
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train, sampler=sampler, drop_last=True, **options)
    val_loader = DataLoader(Subset(val, val_indices), shuffle=False, **options)
    if args.architecture == "v4d":
        config = LowerFaceCompositorV4DConfig()
        model = LowerFaceCompositorV4D(load_texture(args.texture_checkpoint), config)
        loss_function = lower_face_compositor_v4d_loss
    else:
        config = LowerFaceCompositorV4CConfig()
        model = LowerFaceCompositorV4C(load_texture(args.texture_checkpoint), config)
        loss_function = lower_face_compositor_v4c_loss
    model = model.cuda().to(memory_format=torch.channels_last)
    probe = load_probe(args.probe_checkpoint)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(parameters, lr=args.learning_rate, weight_decay=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    history, start_epoch, best_score = [], 0, -float("inf")
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        start_epoch, best_score = int(state["epoch"]), float(state.get("best_score", -float("inf")))
    if args.eval_only:
        if not args.resume:
            raise ValueError("--eval-only requires --resume")
        report = evaluate(model, probe, val_loader, args.output_dir, start_epoch)
        (args.output_dir / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return
    print(f"device=cuda train={len(train):,} val={len(val):,} selected={len(val_indices):,} trainable={sum(p.numel() for p in parameters):,} frozen_v4b={sum(p.numel() for p in model.texture.parameters()):,}", flush=True)
    for epoch in range(start_epoch + 1, args.epochs + 1):
        sampler.set_epoch(epoch); running = defaultdict(float)
        progress = tqdm(train_loader, desc=f"v4c_train {epoch:02d}/{args.epochs}")
        for step, raw in enumerate(progress, 1):
            batch = move(raw); optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(**inputs(batch), temporal_ema=0.0)
                loss, values = loss_function(prediction, batch)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 2.0)
            scaler.step(optimizer); scaler.update()
            for name, value in values.items(): running[name] += float(value)
            progress.set_postfix(loss=f"{running['total']/step:.4f}")
        report = evaluate(model, probe, val_loader, args.output_dir, epoch)
        report["train"] = {name: value / max(len(train_loader), 1) for name, value in running.items()}
        history.append(report)
        score = float(np.mean([v["boundary_color_improvement"] + .5 * v["boundary_gradient_improvement"] - v["lip_detail_drift"] for v in report["domains"].values()]))
        state = {"architecture": model.architecture_version, "config": asdict(config), "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "metrics": report, "texture_checkpoint": str(args.texture_checkpoint), "best_score": max(best_score, score)}
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        if score > best_score:
            best_score = score; torch.save(state, args.output_dir / "checkpoint_best.pth")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
    best = torch.load(args.output_dir / "checkpoint_best.pth", map_location="cpu", weights_only=False)
    summary = {"stage": model.architecture_version, "trainable_parameters": sum(p.numel() for p in parameters), "frozen_v4b_parameters": sum(p.numel() for p in model.texture.parameters()), "best_epoch": best["epoch"], "best_metrics": best["metrics"]}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
