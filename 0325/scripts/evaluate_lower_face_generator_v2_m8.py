from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import fields
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator.geometry import FLESH_INDICES, JAW_INDICES, LIP_INDICES  # noqa: E402
from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
    LowerFaceGeometryProbeV2,
    Mixed50RendererDataset,
    boundary_continuity_loss,
    deterministic_validation_indices,
)


MODEL_KEYS = (
    "source_rgb", "source_masked", "references_rgb", "source_points_px",
    "target_points_px", "source_geometry_xyz", "target_geometry_xyz",
    "reference_geometry_xyz", "geometry81", "reference_geometry81",
    "projection19", "pose6", "edit_mask", "inpaint_core_mask", "motion_mask",
    "ring_mask", "nose_exclusion_mask", "alpha_core_mask", "upper_overlap_mask",
    "upper_alpha_target_mask", "lip_oral_mask",
)

AVERAGED_KEYS = (
    "mse", "ssim", "lpips", "lip_oral_lpips", "geom", "source_geom", "lip",
    "jaw", "flesh", "teeth", "gradient", "entropy", "boundary_color",
    "boundary_gradient", "ring_alpha", "ring_alpha_smooth", "upper_boundary_color",
    "upper_boundary_gradient", "upper_alpha", "upper_paired_color",
)


def parse_checkpoint(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Checkpoint must use LABEL=PATH")
    label, path = value.split("=", 1)
    if not label.strip():
        raise argparse.ArgumentTypeError("Checkpoint label cannot be empty")
    return label.strip(), Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Matched Milestone 8 acceptance evaluation.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--probe", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth")
    parser.add_argument("--transition-cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint, required=True)
    parser.add_argument("--val-samples-per-identity", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--preview-rows-per-domain", type=int, default=4)
    return parser.parse_args()


def move(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def load_probe(path: Path, device: torch.device) -> LowerFaceGeometryProbeV2:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = LowerFaceGeometryProbeV2(int(state.get("base_channels", 24)))
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False).to(device)


def load_renderer(path: Path, device: torch.device) -> tuple[LowerFaceGeneratorV2, dict]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("architecture") != "lower_face_generator_v2":
        raise ValueError(f"Unsupported architecture in {path}: {state.get('architecture')}")
    valid_fields = {field.name for field in fields(LowerFaceGeneratorV2Config)}
    config_values = {key: value for key, value in state.get("config", {}).items() if key in valid_fields}
    model = LowerFaceGeneratorV2(LowerFaceGeneratorV2Config(**config_values))
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False).to(device)
    metadata = {
        "path": str(path.resolve()),
        "epoch": state.get("epoch"),
        "global_step": state.get("global_step"),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "config": config_values,
    }
    return model, metadata


def masked_ssim(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    prediction = prediction.float()
    target = target.float()
    mask = mask.float()
    mu_prediction = F.avg_pool2d(prediction, 11, 1, 5)
    mu_target = F.avg_pool2d(target, 11, 1, 5)
    prediction_variance = F.avg_pool2d(prediction.square(), 11, 1, 5) - mu_prediction.square()
    target_variance = F.avg_pool2d(target.square(), 11, 1, 5) - mu_target.square()
    covariance = F.avg_pool2d(prediction * target, 11, 1, 5) - mu_prediction * mu_target
    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = (
        (2 * mu_prediction * mu_target + c1) * (2 * covariance + c2)
        / ((mu_prediction.square() + mu_target.square() + c1) * (prediction_variance + target_variance + c2)).clamp_min(1e-8)
    ).mean(1, keepdim=True)
    return (ssim_map * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp_min(1)


def gradient_distance(output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dx = ((output[..., 1:] - output[..., :-1]) - (target[..., 1:] - target[..., :-1])).abs()
    dy = ((output[..., 1:, :] - output[..., :-1, :]) - (target[..., 1:, :] - target[..., :-1, :])).abs()
    return (
        (dx * mask[..., 1:]).sum() / (mask[..., 1:].sum() * 3).clamp_min(1)
        + (dy * mask[..., 1:, :]).sum() / (mask[..., 1:, :].sum() * 3).clamp_min(1)
    )


def bgr(value: torch.Tensor) -> np.ndarray:
    image = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(image * 255 + 0.5), cv2.COLOR_RGB2BGR)


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (12, 12, 12), -1)
    cv2.putText(result, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def add_sample_metrics(
    values: dict,
    prediction: dict,
    probe_output: dict,
    probe_source: dict,
    batch: dict,
    perceptual: torch.nn.Module,
) -> None:
    output = prediction["output"].float()
    target = batch["target_rgb"].float()
    edit = batch["edit_mask"].float()
    lip_oral = batch["lip_oral_mask"].float()
    scale = target.new_tensor([319.0, 255.0])
    target_points = batch["target_points_px"].float()
    output_points = probe_output["points_normalized"].float() * scale
    source_points = probe_source["points_normalized"].float() * scale
    output_distance = (output_points - target_points).square().sum(-1).sqrt()
    source_distance = (source_points - target_points).square().sum(-1).sqrt()
    mse = ((output - target).square() * edit).sum((1, 2, 3)) / (edit.sum((1, 2, 3)) * 3).clamp_min(1)
    ssim = masked_ssim(output, target, edit)
    edit_output = output * edit + target * (1 - edit)
    lip_output = output * lip_oral + target * (1 - lip_oral)
    lpips_value = perceptual(edit_output * 2 - 1, target * 2 - 1).flatten()
    lip_lpips_value = perceptual(lip_output * 2 - 1, target * 2 - 1).flatten()
    gradient = torch.stack([
        gradient_distance(output[i:i + 1], target[i:i + 1], lip_oral[i:i + 1])
        for i in range(len(output))
    ])
    exterior = ((output - batch["source_rgb"]).abs() * (1 - edit)).flatten(1).max(1).values
    teeth = (probe_output["teeth_score"].float() - batch["teeth_score"].float()).abs().flatten()
    entropy = -(prediction["reference_weights"].float() * prediction["reference_weights"].float().clamp_min(1e-8).log()).sum(1)
    lip_end = len(LIP_INDICES)
    jaw_end = lip_end + len(JAW_INDICES)
    for index, domain in enumerate(batch["domain"]):
        item = values[str(domain)]
        item["count"] += 1
        item["mse"] += float(mse[index])
        item["ssim"] += float(ssim[index])
        item["lpips"] += float(lpips_value[index])
        item["lip_oral_lpips"] += float(lip_lpips_value[index])
        item["geom"] += float(output_distance[index].mean())
        item["source_geom"] += float(source_distance[index].mean())
        item["lip"] += float(output_distance[index, :lip_end].mean())
        item["jaw"] += float(output_distance[index, lip_end:jaw_end].mean())
        item["flesh"] += float(output_distance[index, jaw_end:].mean())
        item["teeth"] += float(teeth[index])
        item["gradient"] += float(gradient[index])
        item["exterior"] = max(item["exterior"], float(exterior[index]))
        item["entropy"] += float(entropy[index])
        boundary = boundary_continuity_loss(
            output[index:index + 1], batch["source_rgb"][index:index + 1],
            prediction["alpha"][index:index + 1], edit[index:index + 1],
            prediction["opaque_core"][index:index + 1], batch["ring_mask"][index:index + 1],
            batch["nose_exclusion_mask"][index:index + 1],
            batch["upper_overlap_mask"][index:index + 1],
            batch["upper_alpha_target_mask"][index:index + 1],
        )
        for key, value in boundary.items():
            item[key] += float(value)


def summarize(accum: dict) -> dict:
    report = {}
    aggregate = defaultdict(float)
    total = 0
    for domain, values in sorted(accum.items()):
        count = int(values["count"])
        report[domain] = summarize_values(values, count)
        total += count
        for key in AVERAGED_KEYS:
            aggregate[key] += values[key]
        aggregate["exterior"] = max(aggregate["exterior"], values["exterior"])
    report["aggregate"] = summarize_values(aggregate, total)
    return report


def summarize_values(values: dict, count: int) -> dict:
    denominator = max(count, 1)
    return {
        "samples": count,
        "edit_psnr": -10 * math.log10(max(values["mse"] / denominator, 1e-12)),
        "edit_ssim": values["ssim"] / denominator,
        "edit_lpips_alex": values["lpips"] / denominator,
        "lip_oral_lpips_alex": values["lip_oral_lpips"] / denominator,
        "probe_geometry_error_px": values["geom"] / denominator,
        "source_copy_geometry_error_px": values["source_geom"] / denominator,
        "lip_error_px": values["lip"] / denominator,
        "jaw_error_px": values["jaw"] / denominator,
        "flesh_error_px": values["flesh"] / denominator,
        "teeth_mae": values["teeth"] / denominator,
        "lip_gradient_l1": values["gradient"] / denominator,
        "exterior_max_abs": values["exterior"],
        "reference_weight_entropy": values["entropy"] / denominator,
        "boundary_color_l1": values["boundary_color"] / denominator,
        "boundary_gradient_l1": values["boundary_gradient"] / denominator,
        "ring_alpha_l1": values["ring_alpha"] / denominator,
        "ring_alpha_smooth": values["ring_alpha_smooth"] / denominator,
        "upper_boundary_color_l1": values["upper_boundary_color"] / denominator,
        "upper_boundary_gradient_l1": values["upper_boundary_gradient"] / denominator,
        "upper_alpha_l1": values["upper_alpha"] / denominator,
        "upper_paired_color_l1": values["upper_paired_color"] / denominator,
    }


def selection_score(values: dict) -> float:
    return float(values["edit_psnr"] - 0.5 * values["probe_geometry_error_px"] - 10 * values["lip_gradient_l1"])


def write_csv(path: Path, checkpoints: dict, evaluations: dict) -> None:
    metric_keys = list(evaluations[next(iter(evaluations))]["aggregate"])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["checkpoint", "epoch", "global_step", "domain", *metric_keys, "selection_score"])
        writer.writeheader()
        for checkpoint_label, evaluation in evaluations.items():
            for domain in ("hdtf", "voxceleb2", "aggregate"):
                row = {
                    "checkpoint": checkpoint_label,
                    "epoch": checkpoints[checkpoint_label]["epoch"],
                    "global_step": checkpoints[checkpoint_label]["global_step"],
                    "domain": domain,
                    **evaluation[domain],
                    "selection_score": selection_score(evaluation[domain]),
                }
                writer.writerow(row)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    dataset = Mixed50RendererDataset(
        args.index, args.split, "val", reference_count=5, seed=args.seed + 1,
        upper_boundary_mode="tracked_transition_v4", upper_overlap_px=14,
        boundary_tracking_correction=0.05, transition_safety_dilate_px=3,
        transition_cache_dir=args.transition_cache_dir,
    )
    indices = deterministic_validation_indices(dataset, args.val_samples_per_identity)
    loader_options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    if args.num_workers:
        loader_options.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(Subset(dataset, indices), shuffle=False, **loader_options)
    probe = load_probe(args.probe, device)
    perceptual = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False).to(device)
    renderers = {}
    checkpoint_metadata = {}
    for checkpoint_label, checkpoint_path in args.checkpoint:
        if checkpoint_label in renderers:
            raise ValueError(f"Duplicate checkpoint label: {checkpoint_label}")
        renderers[checkpoint_label], checkpoint_metadata[checkpoint_label] = load_renderer(checkpoint_path, device)
    accumulators = {label: defaultdict(lambda: defaultdict(float)) for label in renderers}
    preview_rows = {"hdtf": [], "voxceleb2": []}
    print(
        f"device={device} amp={amp} validation_samples={len(indices)} "
        f"checkpoints={len(renderers)} official_lpips=alex",
        flush=True,
    )
    for batch in tqdm(loader, desc="m8_acceptance_eval"):
        batch = move(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            probe_source = probe(batch["source_rgb"])
        predictions = {}
        for checkpoint_label, renderer in renderers.items():
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                prediction = renderer(**{key: batch[key] for key in MODEL_KEYS})
                probe_output = probe(prediction["output"])
            add_sample_metrics(
                accumulators[checkpoint_label], prediction, probe_output, probe_source,
                batch, perceptual,
            )
            predictions[checkpoint_label] = prediction["output"]
        for sample_index, domain in enumerate(batch["domain"]):
            domain = str(domain)
            if len(preview_rows[domain]) >= args.preview_rows_per_domain:
                continue
            panels = [
                label(bgr(batch["source_rgb"][sample_index]), f"{domain} source"),
                label(bgr(batch["target_rgb"][sample_index]), "driving GT"),
            ]
            panels.extend(
                label(bgr(predictions[name][sample_index]), name)
                for name in renderers
            )
            preview_rows[domain].append(np.concatenate(panels, axis=1))
    evaluations = {label: summarize(values) for label, values in accumulators.items()}
    worst_domain_scores = {
        label: min(selection_score(report["hdtf"]), selection_score(report["voxceleb2"]))
        for label, report in evaluations.items()
    }
    best_label = max(worst_domain_scores, key=worst_domain_scores.get)
    report = {
        "stage": "lower_face_generator_v2_m8_acceptance_eval",
        "device": str(device),
        "validation_samples_per_identity": args.val_samples_per_identity,
        "validation_samples": len(indices),
        "lpips": "official lpips 0.1.4, AlexNet backbone",
        "ssim": "11x11 local SSIM averaged inside edit mask",
        "checkpoints": checkpoint_metadata,
        "evaluations": evaluations,
        "worst_domain_selection_scores": worst_domain_scores,
        "selected_checkpoint": best_label,
    }
    (args.output_dir / "m8_acceptance_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_dir / "m8_acceptance_metrics.csv", checkpoint_metadata, evaluations)
    rows = preview_rows["hdtf"] + preview_rows["voxceleb2"]
    if rows:
        cv2.imwrite(str(args.output_dir / "m8_checkpoint_comparison.jpg"), np.concatenate(rows, axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    print(json.dumps({"selected_checkpoint": best_label, "scores": worst_domain_scores}, indent=2), flush=True)


if __name__ == "__main__":
    main()
