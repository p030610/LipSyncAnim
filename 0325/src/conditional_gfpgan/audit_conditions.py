from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from pose_aware_roi_generator.model_v7_geometry_driven import GeometryImageProbe
from pose_aware_roi_generator.rasterizer import INNER_LIP_NODES, OUTER_LIP_NODES

from .dataset import ConditionalGFPGANDataset
from .model import ConditionalGFPGANEnhancer
from .model_v2 import ConditionalGFPGANEnhancerV2
from .train import crop_rois


def opening(geometry: torch.Tensor) -> torch.Tensor:
    points = geometry[:, :80].reshape(-1, 40, 2)
    inner = points[:, list(INNER_LIP_NODES)]
    outer = points[:, list(OUTER_LIP_NODES)]
    inner_height = inner[..., 1].amax(1) - inner[..., 1].amin(1)
    outer_width = outer[..., 0].amax(1) - outer[..., 0].amin(1)
    return inner_height / outer_width.clamp_min(1e-6)


def scale_opening(geometry: torch.Tensor, factor: float) -> torch.Tensor:
    changed = geometry.clone()
    points = changed[:, :80].reshape(-1, 40, 2)
    center_y = points[..., 1].mean(1, keepdim=True)
    points[..., 1] = center_y + float(factor) * (points[..., 1] - center_y)
    return changed


def masked_l1(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    expanded = mask.expand_as(a)
    return float(((a - b).abs() * expanded).sum() / expanded.sum().clamp_min(1.0))


def mse(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    expanded = mask.expand_as(a)
    return float(((a - b).square() * expanded).sum() / expanded.sum().clamp_min(1.0))


def load_probe(path: Path, device: torch.device) -> GeometryImageProbe:
    payload = torch.load(path, map_location=device, weights_only=False)
    channels = int(payload.get("config", {}).get("base_channels", 24))
    probe = GeometryImageProbe(channels).to(device).eval()
    probe.load_state_dict(payload["model"], strict=True)
    for parameter in probe.parameters():
        parameter.requires_grad_(False)
    return probe


def batched(sample: dict, device: torch.device) -> dict[str, torch.Tensor]:
    keys = (
        "raw_face",
        "raw_alpha",
        "geometry81",
        "pose6",
        "projection63",
        "roi_box",
        "audio_window",
    )
    return {key: sample[key][None].to(device) for key in keys}


def run(
    model: ConditionalGFPGANEnhancer,
    batch: dict[str, torch.Tensor],
    geometry: torch.Tensor | None = None,
    audio: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    values = dict(batch)
    if geometry is not None:
        values["geometry81"] = geometry
    if audio is not None:
        values["audio_window"] = audio
    return model(**values)


def crop_for_sheet(image: torch.Tensor, box: torch.Tensor, size: int = 224) -> np.ndarray:
    rgb = np.uint8(
        np.clip(image.detach().cpu().permute(1, 2, 0).numpy(), 0, 1) * 255 + 0.5
    )
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    x, y, width, height = [int(value) for value in box.tolist()]
    cx = x + width / 2.0
    cy = y + height / 2.0
    side = int(max(width * 2.2, height * 3.0, 128))
    x0 = max(0, int(round(cx - side / 2)))
    y0 = max(0, int(round(cy - side / 2)))
    x1 = min(bgr.shape[1], x0 + side)
    y1 = min(bgr.shape[0], y0 + side)
    x0 = max(0, x1 - side)
    y0 = max(0, y1 - side)
    return cv2.resize(bgr[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_LANCZOS4)


def label(tile: np.ndarray, text: str) -> np.ndarray:
    output = tile.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 28), (15, 15, 15), -1)
    cv2.putText(output, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
    return output


def gradient_audit(
    model: ConditionalGFPGANEnhancer,
    batch: dict[str, torch.Tensor],
) -> dict[str, float]:
    geometry = batch["geometry81"].detach().clone().requires_grad_(True)
    audio = batch["audio_window"].detach().clone().requires_grad_(True)
    output = run(model, batch, geometry=geometry, audio=audio)
    generator = torch.Generator(device=output["candidate"].device)
    generator.manual_seed(1234)
    projection = torch.randn(
        output["candidate"].shape,
        generator=generator,
        device=output["candidate"].device,
        dtype=output["candidate"].dtype,
    )
    # Detach the measurement mask so geometry gradients only describe RGB
    # generation, not the trivial movement of the rasterized support itself.
    scalar = (
        output["candidate"]
        * output["lip_mask"].detach()
        * projection
    ).mean()
    geometry_grad, audio_grad = torch.autograd.grad(scalar, (geometry, audio))
    return {
        "geometry80_grad_l2": float(geometry_grad[:, :80].norm()),
        "teeth_grad_abs": float(geometry_grad[:, 80].abs().mean()),
        "audio_grad_l2": float(audio_grad.norm()),
    }


def mean(rows: list[dict[str, float]], key: str) -> float:
    return float(np.mean([row[key] for row in rows]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal condition audit for conditional GFPGAN")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--probe-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--vendor-root", default="0325/vendor/videoretalking/GFPGAN")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = payload.get("config", {})
    model_class = (
        ConditionalGFPGANEnhancerV2
        if payload.get("stage") == ConditionalGFPGANEnhancerV2.architecture_version
        else ConditionalGFPGANEnhancer
    )
    model = model_class(
        config.get("vendor_root", args.vendor_root)
    ).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    probe = load_probe(args.probe_checkpoint, device)
    dataset = ConditionalGFPGANDataset(args.manifest)
    sample_count = min(args.max_samples, len(dataset))
    samples = [dataset[index] for index in range(sample_count)]
    batches = [batched(sample, device) for sample in samples]
    rows: list[dict[str, float]] = []
    sheet_rows: list[np.ndarray] = []

    for index, (sample, batch) in enumerate(zip(samples, batches)):
        shuffled_audio = batches[(index + 1) % sample_count]["audio_window"]
        geometry = batch["geometry81"]
        close_geometry = scale_opening(geometry, 0.60)
        open_geometry = scale_opening(geometry, 1.50)
        teeth0 = geometry.clone()
        teeth0[:, 80] = 0.0
        teeth1 = geometry.clone()
        teeth1[:, 80] = 1.0
        with torch.inference_mode():
            normal = run(model, batch)
            closed = run(model, batch, geometry=close_geometry)
            opened = run(model, batch, geometry=open_geometry)
            no_teeth = run(model, batch, geometry=teeth0)
            full_teeth = run(model, batch, geometry=teeth1)
            shuffled = run(model, batch, audio=shuffled_audio)
            zero_audio = run(model, batch, audio=torch.zeros_like(batch["audio_window"]))
            variants = [normal, closed, opened, no_teeth, full_teeth, shuffled]
            probe_outputs = [
                probe(crop_rois(out["enhanced"], batch["roi_box"]), batch["pose6"])
                for out in variants
            ]
        support = normal["support"]
        target = sample["target_face"][None].to(device)
        normal_probe, close_probe, open_probe, teeth0_probe, teeth1_probe, _ = probe_outputs
        row = {
            "normal_gt_mse": mse(normal["enhanced"], target, support),
            "shuffled_gt_mse": mse(shuffled["enhanced"], target, support),
            "zero_audio_gt_mse": mse(zero_audio["enhanced"], target, support),
            "audio_candidate_delta": masked_l1(normal["candidate"], shuffled["candidate"], support),
            "audio_enhanced_delta": masked_l1(normal["enhanced"], shuffled["enhanced"], support),
            "audio_alpha_delta": masked_l1(normal["alpha"], shuffled["alpha"], support),
            "geometry_candidate_delta": masked_l1(closed["candidate"], opened["candidate"], support),
            "geometry_enhanced_delta": masked_l1(closed["enhanced"], opened["enhanced"], support),
            "geometry_alpha_delta": masked_l1(closed["alpha"], opened["alpha"], support),
            "teeth_candidate_delta": masked_l1(no_teeth["candidate"], full_teeth["candidate"], support),
            "teeth_enhanced_delta": masked_l1(no_teeth["enhanced"], full_teeth["enhanced"], support),
            "teeth_alpha_delta": masked_l1(no_teeth["alpha"], full_teeth["alpha"], support),
            "requested_opening_delta": float(opening(open_geometry) - opening(close_geometry)),
            "observed_opening_delta": float(opening(open_probe) - opening(close_probe)),
            "requested_teeth_delta": 1.0,
            "observed_teeth_delta": float(teeth1_probe[:, 80] - teeth0_probe[:, 80]),
            "normal_geometry_rmse": float(torch.sqrt((normal_probe[:, :80] - geometry[:, :80]).square().mean())),
            "normal_teeth_abs_error": float((normal_probe[:, 80] - geometry[:, 80]).abs().mean()),
        }
        rows.append(row)
        if index < 3:
            images = [
                (sample["raw_face"], "RAW V8"),
                (normal["enhanced"][0], "NORMAL"),
                (closed["enhanced"][0], "GEOM CLOSE"),
                (opened["enhanced"][0], "GEOM OPEN"),
                (no_teeth["enhanced"][0], "TEETH 0"),
                (full_teeth["enhanced"][0], "TEETH 1"),
                (shuffled["enhanced"][0], "AUDIO SHUFFLE"),
                (sample["target_face"], "GT"),
            ]
            sheet_rows.append(
                np.concatenate(
                    [label(crop_for_sheet(image, sample["roi_box"]), name) for image, name in images],
                    axis=1,
                )
            )

    gradients = gradient_audit(model, batches[0])
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(payload.get("epoch", -1)),
        "checkpoint_training_samples_note": "smoke checkpoint unless a full pilot checkpoint was supplied",
        "samples": sample_count,
        "causal_deltas_mean_abs_0_to_1": {
            "audio_candidate": mean(rows, "audio_candidate_delta"),
            "audio_enhanced": mean(rows, "audio_enhanced_delta"),
            "audio_alpha": mean(rows, "audio_alpha_delta"),
            "geometry_candidate": mean(rows, "geometry_candidate_delta"),
            "geometry_enhanced": mean(rows, "geometry_enhanced_delta"),
            "geometry_alpha": mean(rows, "geometry_alpha_delta"),
            "teeth_candidate": mean(rows, "teeth_candidate_delta"),
            "teeth_enhanced": mean(rows, "teeth_enhanced_delta"),
            "teeth_alpha": mean(rows, "teeth_alpha_delta"),
        },
        "condition_correctness": {
            "normal_gt_mse": mean(rows, "normal_gt_mse"),
            "shuffled_audio_gt_mse": mean(rows, "shuffled_gt_mse"),
            "correct_audio_advantage": mean(rows, "shuffled_gt_mse") - mean(rows, "normal_gt_mse"),
            "zero_audio_advantage": mean(rows, "zero_audio_gt_mse") - mean(rows, "normal_gt_mse"),
            "requested_opening_delta": mean(rows, "requested_opening_delta"),
            "observed_probe_opening_delta": mean(rows, "observed_opening_delta"),
            "opening_response_ratio": mean(rows, "observed_opening_delta") / max(mean(rows, "requested_opening_delta"), 1e-8),
            "opening_correct_direction_fraction": float(np.mean([row["observed_opening_delta"] > 0 for row in rows])),
            "observed_probe_teeth_delta_0_to_1": mean(rows, "observed_teeth_delta"),
            "teeth_correct_direction_fraction": float(np.mean([row["observed_teeth_delta"] > 0 for row in rows])),
            "normal_geometry_rmse": mean(rows, "normal_geometry_rmse"),
            "normal_teeth_abs_error": mean(rows, "normal_teeth_abs_error"),
        },
        "input_gradient_norms": gradients,
        "verdict_thresholds": {
            "audio_candidate_delta_min": 1e-4,
            "correct_audio_advantage_min": 1e-6,
            "opening_response_ratio_min": 0.10,
            "opening_direction_fraction_min": 0.75,
            "probe_teeth_delta_min": 0.05,
            "teeth_direction_fraction_min": 0.75,
        },
        "per_sample": rows,
    }
    thresholds = summary["verdict_thresholds"]
    deltas = summary["causal_deltas_mean_abs_0_to_1"]
    correctness = summary["condition_correctness"]
    summary["pass"] = {
        "audio": bool(
            deltas["audio_candidate"] >= thresholds["audio_candidate_delta_min"]
            and correctness["correct_audio_advantage"] >= thresholds["correct_audio_advantage_min"]
        ),
        "geometry": bool(
            correctness["opening_response_ratio"] >= thresholds["opening_response_ratio_min"]
            and correctness["opening_correct_direction_fraction"] >= thresholds["opening_direction_fraction_min"]
        ),
        "teeth": bool(
            correctness["observed_probe_teeth_delta_0_to_1"] >= thresholds["probe_teeth_delta_min"]
            and correctness["teeth_correct_direction_fraction"] >= thresholds["teeth_direction_fraction_min"]
        ),
    }
    report_path = args.out_dir / "condition_audit.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if sheet_rows:
        cv2.imwrite(str(args.out_dir / "condition_intervention_sheet.jpg"), np.concatenate(sheet_rows, axis=0))
    print(json.dumps({key: value for key, value in summary.items() if key != "per_sample"}, indent=2))


if __name__ == "__main__":
    main()
