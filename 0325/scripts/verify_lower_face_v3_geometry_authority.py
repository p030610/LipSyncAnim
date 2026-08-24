from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceGeneratorV2Config,
    LowerFaceGeneratorV3,
    LowerFaceGeneratorV3Config,
    LowerFaceGeometryProbeV2,
    Mixed50RendererDataset,
    geometry_authority_loss,
    initialize_v3_from_v2_checkpoint,
    project_geometry_to_crop,
)


MODEL_KEYS = (
    "source_rgb", "source_masked", "references_rgb", "source_points_px",
    "target_points_px", "source_geometry_xyz", "target_geometry_xyz",
    "reference_geometry_xyz", "geometry81", "reference_geometry81",
    "projection19", "pose6", "edit_mask", "inpaint_core_mask", "motion_mask",
    "ring_mask", "nose_exclusion_mask", "alpha_core_mask", "upper_overlap_mask",
    "upper_alpha_target_mask", "lip_oral_mask",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fixed-context counterfactual geometry audit for lower-face V3."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/training/checkpoint_best.pth",
    )
    parser.add_argument(
        "--probe",
        type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/split.json",
    )
    parser.add_argument(
        "--transition-cache-dir",
        type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v3a_authority",
    )
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--frame-offset", type=int, default=12)
    parser.add_argument("--structure-channels", type=int, default=192)
    parser.add_argument("--appearance-channels", type=int, default=192)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--seed", type=int, default=325)
    return parser.parse_args()


def _to_device(sample: dict, device: torch.device) -> dict:
    return {
        key: value.unsqueeze(0).to(device) if torch.is_tensor(value) else value
        for key, value in sample.items()
    }


def _load_probe(path: Path, device: torch.device) -> LowerFaceGeometryProbeV2:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = LowerFaceGeometryProbeV2(int(payload.get("base_channels", 24)))
    model.load_state_dict(payload["model"])
    return model.eval().requires_grad_(False).to(device)


def _counterfactual(base: dict, target: dict) -> dict:
    result = dict(base)
    projected = project_geometry_to_crop(
        target["target_geometry_xyz"].unsqueeze(0),
        base["projection19"].unsqueeze(0),
        base["face_to_crop_affine"].unsqueeze(0),
    )[0]
    result["target_points_px"] = projected
    result["target_geometry_xyz"] = target["target_geometry_xyz"]
    result["geometry81"] = target["geometry81"]
    result["teeth_score"] = target["teeth_score"]
    return result


def _cached_frame_pair(
    dataset: Mixed50RendererDataset,
    selected_clip: int,
    cache_root: Path,
    minimum_offset: int,
) -> tuple[int, int, int] | None:
    row = dataset.base.clips[dataset.local_clips[selected_clip]].row
    directory = (
        cache_root
        / str(row["domain"])
        / f"{row['clip_id']}_o14_c0.0500_d3"
    )
    frames = sorted(
        int(path.stem[1:])
        for path in directory.glob("f*.npz")
        if path.stem[1:].isdigit()
    )
    if len(frames) < 2:
        return None
    center = len(frames) // 2
    ordered = frames[center:] + frames[:center]
    for frame_a in ordered:
        candidates = [frame for frame in frames if abs(frame - frame_a) >= minimum_offset]
        if candidates:
            frame_b = min(candidates, key=lambda frame: abs(abs(frame - frame_a) - minimum_offset))
            source_candidates = [frame for frame in frames if frame not in (frame_a, frame_b)]
            source_frame = max(
                source_candidates,
                key=lambda frame: min(abs(frame - frame_a), abs(frame - frame_b)),
            ) if source_candidates else frame_a
            return frame_a, frame_b, source_frame
    return frames[0], frames[-1], frames[len(frames) // 2]


def _image(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + 0.5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _overlay(image: np.ndarray, target: torch.Tensor, recovered: torch.Tensor, title: str) -> np.ndarray:
    result = image.copy()
    for point in target.detach().cpu().numpy():
        cv2.circle(result, tuple(np.rint(point).astype(int)), 2, (0, 230, 255), -1, cv2.LINE_AA)
    for point in recovered.detach().cpu().numpy():
        cv2.circle(result, tuple(np.rint(point).astype(int)), 1, (60, 255, 60), -1, cv2.LINE_AA)
    cv2.rectangle(result, (0, 0), (result.shape[1], 26), (10, 10, 10), -1)
    cv2.putText(result, title, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    frame_config = LowerFaceGeneratorV2Config(**checkpoint["config"])
    config = LowerFaceGeneratorV3Config(
        frame=frame_config,
        structure_channels=args.structure_channels,
        structure_blocks=args.blocks,
        appearance_channels=args.appearance_channels,
        appearance_blocks=args.blocks,
    )
    model = LowerFaceGeneratorV3(config).eval().to(device)
    initialize_v3_from_v2_checkpoint(model, args.checkpoint)
    probe = _load_probe(args.probe, device)
    dataset = Mixed50RendererDataset(
        args.index,
        args.split,
        "val",
        reference_count=frame_config.reference_count,
        seed=args.seed,
        upper_boundary_mode="tracked_transition_v4",
        upper_overlap_px=14,
        boundary_tracking_correction=0.05,
        transition_safety_dilate_px=3,
        transition_cache_dir=args.transition_cache_dir,
    )

    reports = []
    rows = []
    exact_max = 0.0
    with torch.no_grad():
        for selected_clip in range(len(dataset.local_clips)):
            if len(reports) >= args.pairs:
                break
            pair = _cached_frame_pair(
                dataset, selected_clip, args.transition_cache_dir, args.frame_offset
            )
            if pair is None:
                continue
            frame_a, frame_b, source_frame = pair
            sample_a = dataset.base[dataset._base_index(selected_clip, frame_a)]
            raw_b = dataset.base[dataset._base_index(selected_clip, frame_b)]
            source_sample = dataset.base[dataset._base_index(selected_clip, source_frame)]
            sample_a["source_rgb"] = source_sample["source_rgb"]
            sample_a["source_masked"] = source_sample["source_rgb"] * (1.0 - sample_a["edit_mask"])
            sample_a["source_points_px"] = source_sample["source_points_px"]
            sample_a["source_geometry_xyz"] = source_sample["source_geometry_xyz"]
            sample_b = _counterfactual(sample_a, raw_b)
            batch_a = _to_device(sample_a, device)
            batch_b = _to_device(sample_b, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output_a = model(**{key: batch_a[key] for key in MODEL_KEYS})
                output_b = model(**{key: batch_b[key] for key in MODEL_KEYS})
                recovered_a = probe(output_a["output"])["points_normalized"]
                recovered_b = probe(output_b["output"])["points_normalized"]
            scale = output_a["output"].new_tensor([frame_config.image_width - 1, frame_config.image_height - 1])
            recovered_a = recovered_a.float() * scale
            recovered_b = recovered_b.float() * scale
            _, metrics = geometry_authority_loss(
                recovered_a,
                recovered_b,
                batch_a["target_points_px"].float(),
                batch_b["target_points_px"].float(),
                batch_a["source_points_px"].float(),
            )
            exact_max = max(
                exact_max,
                float((output_a["output"] - output_a["base_output"]).abs().max()),
                float((output_b["output"] - output_b["base_output"]).abs().max()),
            )
            row = {
                "domain": sample_a["domain"],
                "clip_id": sample_a["clip_id"],
                "frame_a": int(sample_a["frame_index"]),
                "frame_b": int(raw_b["frame_index"]),
                **{key: float(value) for key, value in metrics.items()},
            }
            reports.append(row)
            rows.append(
                np.concatenate(
                    [
                        _overlay(_image(batch_a["source_rgb"][0]), batch_a["source_points_px"][0], batch_a["source_points_px"][0], "fixed source/context"),
                        _overlay(_image(output_a["output"][0]), batch_a["target_points_px"][0], recovered_a[0], "target A: yellow / recovered: green"),
                        _overlay(_image(output_b["output"][0]), batch_b["target_points_px"][0], recovered_b[0], "target B: yellow / recovered: green"),
                    ],
                    axis=1,
                )
            )

    aggregate_keys = (
        "geometry_delta", "geometry_rank", "source_copy", "correct_geometry_accuracy",
        "requested_response_ratio", "correct_geometry_error_px", "shuffled_geometry_error_px",
    )
    aggregate = {
        key: float(np.mean([row[key] for row in reports])) for key in aggregate_keys
    }
    report = {
        "stage": "v3a_fixed_context_geometry_authority",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "pairs": reports,
        "aggregate": aggregate,
        "exact_v2_initialization_max_abs": exact_max,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "note": "This is the zero-initialized M8 authority baseline, not a trained V3 result.",
    }
    (args.output_dir / "authority_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if rows:
        cv2.imwrite(
            str(args.output_dir / "authority_sheet.jpg"),
            np.concatenate(rows, axis=0),
            [int(cv2.IMWRITE_JPEG_QUALITY), 96],
        )
    print(json.dumps(report["aggregate"], indent=2), flush=True)
    print(f"exact_v2_initialization_max_abs={exact_max:.8f}", flush=True)
    print(f"parameters={report['parameters']:,}", flush=True)
    print(f"report={args.output_dir / 'authority_report.json'}", flush=True)


if __name__ == "__main__":
    main()
