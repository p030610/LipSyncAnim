from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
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

from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
    LowerFaceGeometryProbeV2,
    Mixed50RendererDataset,
    MixedSequenceRendererDataset,
    TemporalLowerFaceConfig,
    TemporalLowerFaceGeneratorV2,
    deterministic_validation_sequence_indices,
)
from lower_face_generator_v2.temporal_losses import (  # noqa: E402
    TemporalLossV2Config,
    temporal_lower_face_loss,
    warp_previous_to_current,
)
from evaluate_lower_face_generator_v2_m8 import masked_ssim  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Matched M8/M9 temporal acceptance evaluation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--transition-cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--probe", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth")
    parser.add_argument("--val-samples-per-identity", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=325)
    return parser.parse_args()


def load_model(path: Path, device: torch.device) -> tuple[TemporalLowerFaceGeneratorV2, dict]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    initialization = state["initialization"]
    frame = LowerFaceGeneratorV2(LowerFaceGeneratorV2Config(**initialization["frame_config"]))
    model = TemporalLowerFaceGeneratorV2(
        frame,
        TemporalLowerFaceConfig(**state["temporal_config"]),
        freeze_frame_renderer=True,
    )
    model.load_state_dict(state["model"])
    return model.eval().to(device), state


def load_probe(path: Path, device: torch.device) -> LowerFaceGeometryProbeV2:
    state = torch.load(path, map_location="cpu", weights_only=False)
    probe = LowerFaceGeometryProbeV2(int(state.get("base_channels", 24)))
    probe.load_state_dict(state["model"])
    return probe.eval().requires_grad_(False).to(device)


def move(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def alpha_target(batch: dict) -> torch.Tensor:
    edit = batch["edit_mask"]
    valid = 1.0 - batch["nose_exclusion_mask"]
    soft = F.avg_pool2d(edit.flatten(0, 1), 11, 1, 5).view_as(edit) * edit * valid
    overlap = batch["upper_overlap_mask"] * valid
    soft = soft * (1.0 - overlap) + batch["upper_alpha_target_mask"] * overlap
    return torch.maximum(soft, batch["alpha_core_mask"])


def image(value: torch.Tensor) -> np.ndarray:
    rgb = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(rgb * 255 + 0.5), cv2.COLOR_RGB2BGR)


def label(value: np.ndarray, text: str) -> np.ndarray:
    result = value.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (12, 12, 12), -1)
    cv2.putText(result, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def write_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    temporary = path.with_suffix(".video_only.mp4")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(temporary),
        "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ], check=True)
    temporary.unlink(missing_ok=True)


def add_metrics(
    accumulator: dict,
    name: str,
    domain: str,
    output: torch.Tensor,
    alpha: torch.Tensor,
    temporal_prediction: dict,
    batch: dict,
    probe: LowerFaceGeometryProbeV2,
    perceptual: torch.nn.Module,
) -> None:
    values = accumulator[name][domain]
    edit = batch["edit_mask"]
    target = batch["target_rgb"]
    mse = ((output - target).square() * edit).sum() / (edit.sum() * 3).clamp_min(1)
    ssim = masked_ssim(output.flatten(0, 1), target.flatten(0, 1), edit.flatten(0, 1)).mean()
    isolated = output * edit + target * (1.0 - edit)
    lpips_value = perceptual(isolated.flatten(0, 1) * 2 - 1, target.flatten(0, 1) * 2 - 1).mean()
    exterior = ((output - batch["source_rgb"]).abs() * (1.0 - edit)).max()
    _, temporal = temporal_lower_face_loss(
        temporal_prediction, batch, probe, TemporalLossV2Config()
    )
    target_alpha = alpha_target(batch)
    previous_points = batch["stability_points_px"][:, :-1].float()
    current_points = batch["stability_points_px"][:, 1:].float()
    warped_alpha = warp_previous_to_current(alpha[:, :-1], previous_points, current_points)
    warped_target = warp_previous_to_current(target_alpha[:, :-1], previous_points, current_points)
    support = torch.maximum(batch["ring_mask"][:, 1:], batch["ring_mask"][:, :-1])
    alpha_excess = ((alpha[:, 1:] - warped_alpha) - (target_alpha[:, 1:] - warped_target)).abs()
    alpha_excess = (alpha_excess * support).sum() / support.sum().clamp_min(1)
    values["count"] += 1
    values["mse"] += float(mse)
    values["ssim"] += float(ssim)
    values["lpips"] += float(lpips_value)
    values["exterior"] = max(values["exterior"], float(exterior))
    values["temporal_rgb"] += float(temporal["temporal_rgb"])
    values["landmark_velocity"] += float(temporal["landmark_velocity"])
    values["motion_amplitude_ratio"] += float(temporal["motion_amplitude_ratio"])
    values["alpha_excess"] += float(alpha_excess)


def summarize(accumulator: dict) -> dict:
    report = {}
    for name, domains in accumulator.items():
        report[name] = {}
        aggregate = defaultdict(float)
        total = 0
        for domain, values in domains.items():
            count = int(values["count"])
            report[name][domain] = {
                "sequences": count,
                "edit_psnr": -10 * math.log10(max(values["mse"] / count, 1e-12)),
                "edit_ssim": values["ssim"] / count,
                "edit_lpips_alex": values["lpips"] / count,
                "temporal_rgb": values["temporal_rgb"] / count,
                "landmark_velocity": values["landmark_velocity"] / count,
                "motion_amplitude_ratio": values["motion_amplitude_ratio"] / count,
                "alpha_temporal_excess": values["alpha_excess"] / count,
                "exterior_max_abs": values["exterior"],
            }
            for key, value in values.items():
                if key != "count":
                    aggregate[key] += value
            total += count
        report[name]["aggregate"] = {
            "sequences": total,
            "edit_psnr": -10 * math.log10(max(aggregate["mse"] / total, 1e-12)),
            "edit_ssim": aggregate["ssim"] / total,
            "edit_lpips_alex": aggregate["lpips"] / total,
            "temporal_rgb": aggregate["temporal_rgb"] / total,
            "landmark_velocity": aggregate["landmark_velocity"] / total,
            "motion_amplitude_ratio": aggregate["motion_amplitude_ratio"] / total,
            "alpha_temporal_excess": aggregate["alpha_excess"] / total,
            "exterior_max_abs": aggregate["exterior"],
        }
    return report


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_model(args.checkpoint, device)
    probe = load_probe(args.probe, device)
    perceptual = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False).to(device)
    frames = Mixed50RendererDataset(
        args.index, args.split, "val", 5, args.seed + 1, "tracked_transition_v4", 14,
        boundary_tracking_correction=0.05, transition_safety_dilate_px=3,
        transition_cache_dir=args.transition_cache_dir,
    )
    dataset = MixedSequenceRendererDataset(frames, model.config.sequence_length)
    indices = deterministic_validation_sequence_indices(dataset, args.val_samples_per_identity)
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    if args.num_workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(Subset(dataset, indices), shuffle=False, **options)
    accumulator = {
        "m8_frame": defaultdict(lambda: defaultdict(float)),
        "m9_temporal": defaultdict(lambda: defaultdict(float)),
    }
    videos: dict[str, list[np.ndarray]] = {"hdtf": [], "voxceleb2": []}
    video_sequences = defaultdict(int)
    for batch in tqdm(loader, desc="m9_acceptance_eval"):
        batch = move(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            prediction = model(**batch)
        baseline = {
            **prediction,
            "output": prediction["base_output"],
            "alpha": prediction["base_alpha"],
            "temporal_flow": torch.zeros_like(prediction["temporal_flow"]),
            "temporal_rgb_correction": torch.zeros_like(prediction["temporal_rgb_correction"]),
            "temporal_alpha_correction": torch.zeros_like(prediction["temporal_alpha_correction"]),
        }
        domain = str(batch["domain"][0])
        add_metrics(accumulator, "m8_frame", domain, baseline["output"], baseline["alpha"], baseline, batch, probe, perceptual)
        add_metrics(accumulator, "m9_temporal", domain, prediction["output"], prediction["alpha"], prediction, batch, probe, perceptual)
        if video_sequences[domain] < 2:
            for frame in range(model.config.sequence_length):
                videos[domain].append(np.concatenate([
                    label(image(batch["source_rgb"][0, frame]), "source"),
                    label(image(batch["target_rgb"][0, frame]), "GT"),
                    label(image(baseline["output"][0, frame]), "M8 frame"),
                    label(image(prediction["output"][0, frame]), "M9 temporal"),
                ], axis=1))
            video_sequences[domain] += 1
    report = summarize(accumulator)
    base = report["m8_frame"]["aggregate"]
    new = report["m9_temporal"]["aggregate"]
    gates = {
        "temporal_rgb_improves": new["temporal_rgb"] < base["temporal_rgb"],
        "landmark_velocity_regression_within_0_005": new["landmark_velocity"] <= base["landmark_velocity"] + 0.005,
        "motion_amplitude_between_0_85_and_1_15": 0.85 <= new["motion_amplitude_ratio"] <= 1.15,
        "psnr_regression_within_0_1db": new["edit_psnr"] >= base["edit_psnr"] - 0.1,
        "lpips_regression_within_0_002": new["edit_lpips_alex"] <= base["edit_lpips_alex"] + 0.002,
        "alpha_temporal_excess_does_not_regress": new["alpha_temporal_excess"] <= base["alpha_temporal_excess"] + 1e-4,
        "exact_exterior": new["exterior_max_abs"] == 0.0,
    }
    gates["all_pass"] = all(gates.values())
    payload = {
        "stage": "lower_face_generator_v2_m9_temporal_acceptance",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": state["epoch"],
        "validation_sequences": len(indices),
        "metrics": report,
        "gates": gates,
    }
    (args.output_dir / "m9_acceptance_report.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for domain, domain_frames in videos.items():
        write_video(args.output_dir / f"{domain}_m8_vs_m9_025x_h264.mp4", domain_frames, 6.25)
    print(json.dumps({"gates": gates, "m8": base, "m9": new}, indent=2), flush=True)


if __name__ == "__main__":
    main()
