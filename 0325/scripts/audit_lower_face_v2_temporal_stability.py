from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceCompletionDatasetV2,
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
)
from train_lower_face_generator_v2_mixed50 import MODEL_KEYS  # noqa: E402


REFERENCE_KEYS = (
    "references_rgb",
    "reference_geometry_xyz",
    "reference_geometry81",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit M6 temporal stability on a held-out clip.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--worst-count", type=int, default=8)
    parser.add_argument(
        "--upper-boundary-mode",
        choices=(
            "legacy_horizontal",
            "pose_curved_v1",
            "anchor_curved_v2",
            "tracked_anchor_curved_v3",
            "tracked_transition_v4",
        ),
        default=None,
        help="Override the boundary policy stored in the renderer checkpoint.",
    )
    parser.add_argument("--upper-overlap-px", type=int, default=None)
    parser.add_argument("--boundary-smoothing-alpha", type=float, default=0.18)
    parser.add_argument("--boundary-tracking-correction", type=float, default=0.15)
    parser.add_argument("--transition-safety-dilate-px", type=int, default=2)
    parser.add_argument(
        "--motion-compensation",
        choices=("similarity", "homography"),
        default="similarity",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
    )
    return parser.parse_args()


def image(value: torch.Tensor) -> np.ndarray:
    return value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)


def bgr(value: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.uint8(np.clip(value, 0, 1) * 255 + 0.5), cv2.COLOR_RGB2BGR)


def label(value: np.ndarray, text: str) -> np.ndarray:
    result = value.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (10, 10, 10), -1)
    cv2.putText(result, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def warp(value: np.ndarray, affine: np.ndarray, interpolation: int) -> np.ndarray:
    height, width = value.shape[:2]
    if affine.shape == (3, 3):
        return cv2.warpPerspective(
            value,
            affine,
            (width, height),
            flags=interpolation,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return cv2.warpAffine(
        value,
        affine,
        (width, height),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def curve_chamfer(first: np.ndarray, second: np.ndarray) -> float:
    first_binary = first > 0.5
    second_binary = second > 0.5
    if not first_binary.any() or not second_binary.any():
        return math.nan
    distance_to_first = cv2.distanceTransform(np.uint8(~first_binary), cv2.DIST_L2, 5)
    distance_to_second = cv2.distanceTransform(np.uint8(~second_binary), cv2.DIST_L2, 5)
    return 0.5 * (
        float(distance_to_first[second_binary].mean())
        + float(distance_to_second[first_binary].mean())
    )


def distribution(values: list[float]) -> dict[str, float | int]:
    array = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if not len(array):
        return {"count": 0, "mean": math.nan, "p05": math.nan, "p50": math.nan, "p95": math.nan, "p99": math.nan, "max": math.nan}
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "p05": float(np.percentile(array, 5)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
    }


def main() -> None:
    args = parse_args()
    if args.audio is not None and not args.audio.is_file():
        print(
            f"warning=audio_not_found path={args.audio}; writing a silent audit video",
            file=sys.stderr,
            flush=True,
        )
        args.audio = None
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = LowerFaceGeneratorV2Config(**state["config"])
    state_args = state.get("args", {})
    boundary_mode = args.upper_boundary_mode or str(
        state_args.get("upper_boundary_mode", "legacy_horizontal")
    )
    overlap_px = (
        int(args.upper_overlap_px)
        if args.upper_overlap_px is not None
        else int(state_args.get("upper_overlap_px", 0))
    )
    dataset = LowerFaceCompletionDatasetV2(
        args.index,
        split="val",
        reference_count=config.reference_count,
        metadata_cache_size=24,
        upper_boundary_mode=boundary_mode,
        upper_overlap_px=overlap_px,
        boundary_smoothing_alpha=args.boundary_smoothing_alpha,
        boundary_tracking_correction=args.boundary_tracking_correction,
        transition_safety_dilate_px=args.transition_safety_dilate_px,
    )
    local_clip = next(
        (index for index, clip in enumerate(dataset.clips) if clip.row["clip_id"] == args.clip_id),
        None,
    )
    if local_clip is None:
        raise ValueError(f"Validation clip not found: {args.clip_id}")
    clip = dataset.clips[local_clip]
    start = 0 if local_clip == 0 else int(dataset.ends[local_clip - 1])
    available = int(clip.row["frame_count"])
    count = available if args.frames <= 0 else min(int(args.frames), available)
    reference_sample = dataset[start + count // 2]
    fixed_references = {key: reference_sample[key].clone() for key in REFERENCE_KEYS}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LowerFaceGeneratorV2(config).to(device).eval()
    model.load_state_dict(state["model"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temporary = args.output_dir / f"{args.clip_id}_temporal_audit.video_only.mp4"
    review_path = args.output_dir / f"{args.clip_id}_temporal_audit_h264.mp4"
    writer = cv2.VideoWriter(
        str(temporary),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (config.image_width * 4, config.image_height),
    )

    metrics: dict[str, list[float]] = defaultdict(list)
    affine_failures = 0
    previous: dict[str, np.ndarray] | None = None
    worst: list[tuple[float, int, np.ndarray]] = []
    with torch.no_grad():
        for frame in range(count):
            sample = dataset[start + frame]
            for key, value in fixed_references.items():
                sample[key] = value
            batch = {key: sample[key][None].to(device) for key in MODEL_KEYS}
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                prediction = model(**batch)
            current = {
                "source": image(sample["source_rgb"]),
                "output": image(prediction["output"][0]),
                "alpha": prediction["alpha"][0, 0].float().cpu().numpy(),
                "edit": sample["edit_mask"][0].float().numpy(),
                "curve": sample["upper_boundary_mask"][0].float().numpy(),
                "overlap": sample["upper_overlap_mask"][0].float().numpy(),
                "alpha_target": sample["upper_alpha_target_mask"][0].float().numpy(),
                "points": sample["stability_points_px"].float().numpy(),
            }
            overlap = current["overlap"] > 0.5
            if overlap.any():
                metrics["alpha_target_mae"].append(
                    float(np.abs(current["alpha"] - current["alpha_target"])[overlap].mean())
                )

            residual = np.zeros_like(current["alpha"])
            frame_score = 0.0
            if previous is not None:
                if args.motion_compensation == "homography":
                    affine, _ = cv2.findHomography(
                        previous["points"], current["points"], cv2.RANSAC, 2.0
                    )
                else:
                    affine, _ = cv2.estimateAffinePartial2D(
                        previous["points"], current["points"], method=cv2.LMEDS
                    )
                if affine is None or not np.isfinite(affine).all():
                    affine = np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
                    affine_failures += 1
                affine = affine.astype(np.float32)
                warped_edit = warp(previous["edit"], affine, cv2.INTER_NEAREST)
                edit_a = warped_edit > 0.5
                edit_b = current["edit"] > 0.5
                union = np.logical_or(edit_a, edit_b).sum()
                metrics["motion_compensated_edit_iou"].append(
                    float(np.logical_and(edit_a, edit_b).sum() / max(union, 1))
                )
                warped_curve = warp(previous["curve"], affine, cv2.INTER_NEAREST)
                metrics["motion_compensated_curve_chamfer_px"].append(
                    curve_chamfer(warped_curve, current["curve"])
                )
                warped_overlap = warp(previous["overlap"], affine, cv2.INTER_NEAREST)
                overlap_a = warped_overlap > 0.5
                overlap_b = overlap
                overlap_union = np.logical_or(overlap_a, overlap_b).sum()
                metrics["motion_compensated_upper_overlap_iou"].append(
                    float(
                        np.logical_and(overlap_a, overlap_b).sum()
                        / max(overlap_union, 1)
                    )
                )
                temporal_support = np.logical_or(warped_overlap > 0.5, overlap)
                warped_alpha = warp(previous["alpha"], affine, cv2.INTER_LINEAR)
                if temporal_support.any():
                    alpha_flicker = float(
                        np.abs(current["alpha"] - warped_alpha)[temporal_support].mean()
                    )
                    metrics["motion_compensated_alpha_mae"].append(alpha_flicker)
                    warped_alpha_target = warp(
                        previous["alpha_target"], affine, cv2.INTER_LINEAR
                    )
                    soft_union = np.maximum(
                        current["alpha_target"], warped_alpha_target
                    ).sum()
                    metrics["motion_compensated_alpha_target_soft_iou"].append(
                        float(
                            np.minimum(
                                current["alpha_target"], warped_alpha_target
                            ).sum()
                            / max(float(soft_union), 1e-6)
                        )
                    )
                    alpha_excess = (
                        (current["alpha"] - warped_alpha)
                        - (current["alpha_target"] - warped_alpha_target)
                    )
                    metrics["motion_compensated_alpha_excess_mae"].append(
                        float(np.abs(alpha_excess)[temporal_support].mean())
                    )
                    warped_output = warp(previous["output"], affine, cv2.INTER_LINEAR)
                    warped_source = warp(previous["source"], affine, cv2.INTER_LINEAR)
                    excess = (
                        (current["output"] - warped_output)
                        - (current["source"] - warped_source)
                    )
                    residual = np.mean(np.abs(excess), axis=2)
                    output_flicker = float(residual[temporal_support].mean())
                    metrics["upper_composite_excess_mae"].append(output_flicker)
                    frame_score = output_flicker

            alpha_bgr = cv2.cvtColor(np.uint8(current["alpha"] * 255 + 0.5), cv2.COLOR_GRAY2BGR)
            overlap_view = bgr(current["source"])
            overlap_view[current["overlap"] > 0.5] = (
                0.55 * overlap_view[current["overlap"] > 0.5]
                + 0.45 * np.asarray([0, 220, 0])
            ).astype(np.uint8)
            overlap_view[current["curve"] > 0.5] = (20, 30, 255)
            heat = cv2.applyColorMap(
                np.uint8(np.clip(residual * 8.0, 0, 1) * 255), cv2.COLORMAP_TURBO
            )
            review = np.concatenate([
                label(bgr(current["output"]), f"generated | frame {frame:04d}"),
                label(alpha_bgr, "predicted alpha"),
                label(overlap_view, "curve + upper overlap"),
                label(heat, "motion-compensated excess"),
            ], axis=1)
            writer.write(review)
            if frame > 0:
                worst.append((frame_score, frame, review.copy()))
                worst.sort(key=lambda item: item[0], reverse=True)
                del worst[max(1, int(args.worst_count)) :]
            previous = current
    writer.release()

    ffmpeg = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(temporary)]
    if args.audio is not None:
        ffmpeg.extend(["-i", str(args.audio), "-map", "0:v:0", "-map", "1:a:0"])
    duration = count / float(args.fps)
    ffmpeg.extend([
        "-t", f"{duration:.6f}", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-pix_fmt", "yuv420p",
    ])
    if args.audio is not None:
        ffmpeg.extend(["-c:a", "aac", "-b:a", "192k"])
    ffmpeg.extend(["-movflags", "+faststart", str(review_path)])
    subprocess.run(ffmpeg, check=True)
    temporary.unlink(missing_ok=True)

    if worst:
        cv2.imwrite(
            str(args.output_dir / f"{args.clip_id}_worst_frames.jpg"),
            np.concatenate([item[2] for item in worst], axis=0),
            [int(cv2.IMWRITE_JPEG_QUALITY), 95],
        )
    summary = {key: distribution(values) for key, values in sorted(metrics.items())}
    gates = {
        "no_affine_failures": affine_failures == 0,
        "edit_iou_p05_at_least_0_95": summary["motion_compensated_edit_iou"]["p05"] >= 0.95,
        "upper_overlap_iou_p05_at_least_0_90": summary["motion_compensated_upper_overlap_iou"]["p05"] >= 0.90,
        "alpha_target_soft_iou_p05_at_least_0_90": summary["motion_compensated_alpha_target_soft_iou"]["p05"] >= 0.90,
        "curve_chamfer_p95_at_most_2px": summary["motion_compensated_curve_chamfer_px"]["p95"] <= 2.0,
        "alpha_excess_p95_at_most_0_06": summary["motion_compensated_alpha_excess_mae"]["p95"] <= 0.06,
        "upper_excess_p95_at_most_0_06": summary["upper_composite_excess_mae"]["p95"] <= 0.06,
        "alpha_target_p95_at_most_0_08": summary["alpha_target_mae"]["p95"] <= 0.08,
    }
    gates["all_pass"] = all(gates.values())
    # Full edit-mask IoU remains diagnostic because jaw/outer-face articulation
    # is expected to change. This gate isolates the seam-bearing upper band.
    gates["upper_spatial_contract_pass"] = all(
        gates[key]
        for key in (
            "no_affine_failures",
            "upper_overlap_iou_p05_at_least_0_90",
            "curve_chamfer_p95_at_most_2px",
            "alpha_excess_p95_at_most_0_06",
            "upper_excess_p95_at_most_0_06",
            "alpha_target_p95_at_most_0_08",
        )
    )
    gates["upper_transition_contract_pass"] = all(
        gates[key]
        for key in (
            "no_affine_failures",
            "alpha_target_soft_iou_p05_at_least_0_90",
            "curve_chamfer_p95_at_most_2px",
            "alpha_excess_p95_at_most_0_06",
            "upper_excess_p95_at_most_0_06",
            "alpha_target_p95_at_most_0_08",
        )
    )
    report = {
        "stage": (
            "lower_face_generator_v2_milestone7d_temporal_audit"
            if boundary_mode == "tracked_transition_v4"
            else "lower_face_generator_v2_milestone7a_temporal_audit"
        ),
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(state.get("epoch", 0)),
        "clip_id": args.clip_id,
        "domain": clip.row["domain"],
        "frames": count,
        "fps": args.fps,
        "duration_seconds": duration,
        "fixed_reference_count": config.reference_count,
        "upper_boundary_mode": boundary_mode,
        "upper_overlap_px": overlap_px,
        "boundary_smoothing_alpha": args.boundary_smoothing_alpha,
        "boundary_tracking_correction": args.boundary_tracking_correction,
        "transition_safety_dilate_px": args.transition_safety_dilate_px,
        "motion_compensation": args.motion_compensation,
        "affine_failures": affine_failures,
        "metrics": summary,
        "gate": gates,
        "artifacts": {
            "video": str(review_path),
            "worst_frames": str(args.output_dir / f"{args.clip_id}_worst_frames.jpg"),
        },
    }
    (args.output_dir / f"{args.clip_id}_temporal_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
