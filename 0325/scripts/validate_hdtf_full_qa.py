from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(r"D:\LipSyncAnim_HDTF")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate every preprocessed HDTF clip, MediaPipe frame, "
            "alignment5 transform, and wav2vec layer-6 feature."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--samples-per-clip",
        type=int,
        default=64,
        help=(
            "Evenly spaced frame-level geometry/pose files to cross-check. "
            "MediaPipe sequence arrays are always checked on every frame."
        ),
    )
    parser.add_argument("--minimum-detection-ratio", type=float, default=0.98)
    parser.add_argument("--maximum-missing-run", type=int, default=5)
    parser.add_argument("--maximum-alignment-rmse", type=float, default=0.5)
    parser.add_argument("--roi-size", type=int, default=192)
    parser.add_argument("--face-size", type=int, default=512)
    parser.add_argument(
        "--allow-missing-features",
        action="store_true",
        help="Report missing wav2vec features without failing the QA run.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def wav2vec_output_length(sample_count: int) -> int:
    """Return wav2vec2-base convolutional encoder output length."""

    length = int(sample_count)
    for kernel, stride in (
        (10, 5),
        (3, 2),
        (3, 2),
        (3, 2),
        (3, 2),
        (2, 2),
        (2, 2),
    ):
        length = math.floor((length - kernel) / stride) + 1
        if length <= 0:
            return 0
    return length


def maximum_false_run(values: np.ndarray) -> int:
    longest = 0
    current = 0
    for value in values.astype(bool):
        if value:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def sample_indices(frame_count: int, count: int) -> np.ndarray:
    if frame_count <= 0:
        return np.empty((0,), dtype=np.int64)
    count = max(1, min(int(count), frame_count))
    return np.unique(
        np.linspace(0, frame_count - 1, count, dtype=np.int64)
    )


def reconstruct_roi_points(
    canonical: np.ndarray,
    alignment5: np.ndarray,
) -> np.ndarray:
    center = alignment5[..., :2][..., None, :]
    scale = np.abs(alignment5[..., 2:3])[..., None]
    sine = alignment5[..., 3:4]
    cosine = alignment5[..., 4:5]
    norm = np.maximum(np.sqrt(sine * sine + cosine * cosine), 1e-6)
    sine = (sine / norm)[..., None]
    cosine = (cosine / norm)[..., None]
    x = canonical[..., 0:1] * cosine - canonical[..., 1:2] * sine
    y = canonical[..., 0:1] * sine + canonical[..., 1:2] * cosine
    return center + scale * np.concatenate([x, y], axis=-1)


def load_meta_detection(metadata_dir: Path, frame_count: int) -> np.ndarray:
    path = metadata_dir / "meta.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    detected: list[bool] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            detected.append(bool(int(row["detected"])))
    if len(detected) != frame_count:
        raise ValueError(
            f"meta.csv has {len(detected)} rows, expected {frame_count}"
        )
    return np.asarray(detected, dtype=bool)


def find_metadata_dirs(data_root: Path) -> dict[str, Path]:
    root = data_root / "processed" / "roi_metadata"
    return {
        path.parent.name: path.parent
        for path in root.rglob("_COMPLETE.json")
    }


def _safe_stat(
    values: np.ndarray,
    reducer: str,
    default: float = 0.0,
) -> float:
    if values.size == 0:
        return default
    return float(getattr(np, reducer)(values))


def validate_clip(
    data_root: Path,
    qa_row: dict[str, Any],
    metadata_dir: Path | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    clip_id = str(qa_row["clip_id"])
    identity = str(qa_row["identity"])
    frame_count = int(qa_row["frame_count"])
    result: dict[str, Any] = {
        "clip_id": clip_id,
        "identity": identity,
        "category": qa_row.get("category", ""),
        "frame_count": frame_count,
        "errors": [],
        "warnings": [],
    }
    errors: list[str] = result["errors"]
    warnings: list[str] = result["warnings"]
    if metadata_dir is None:
        errors.append("missing roi_metadata directory")
        result["qa_pass"] = False
        return result

    processed = data_root / "processed"
    geometry_dir = (
        processed / "frontalized_facial81_with_only_trainsets" / clip_id
    )
    pose_dir = processed / "pose" / clip_id
    audio_path = (
        data_root
        / "raw"
        / "audio"
        / f"{identity}_16khz"
        / f"{clip_id}.wav"
    )
    feature_path = (
        processed
        / "features_layer6"
        / f"{identity}_16khz"
        / f"{clip_id}_c.npy"
    )

    try:
        marker = json.loads(
            (metadata_dir / "_COMPLETE.json").read_text(encoding="utf-8")
        )
        marker_count = int(marker["frame_count"])
        if marker_count != frame_count:
            errors.append(
                f"marker frame_count {marker_count} != QA frame_count {frame_count}"
            )
    except Exception as error:
        errors.append(f"invalid completion marker: {error}")

    try:
        direct = np.load(
            metadata_dir / "lip_landmarks_roi.npy",
            mmap_mode="r",
        )
        alignment5 = np.load(
            metadata_dir / "mouth_alignment5.npy",
            mmap_mode="r",
        )
        lip_rois = np.load(metadata_dir / "lip_rois.npy", mmap_mode="r")
        expected_shapes = {
            "lip_landmarks_roi": ((frame_count, 40, 2), direct.shape),
            "mouth_alignment5": ((frame_count, 5), alignment5.shape),
            "lip_rois": ((frame_count, 4), lip_rois.shape),
        }
        for name, (expected, actual) in expected_shapes.items():
            if actual != expected:
                errors.append(f"{name} shape {actual} != {expected}")

        if not np.isfinite(direct).all():
            errors.append("lip_landmarks_roi contains non-finite values")
        if not np.isfinite(alignment5).all():
            errors.append("mouth_alignment5 contains non-finite values")
        if not np.isfinite(lip_rois).all():
            errors.append("lip_rois contains non-finite values")

        point_outside = np.any(
            (direct < -1.0) | (direct > float(args.roi_size) + 1.0),
            axis=(1, 2),
        )
        result["landmark_outside_roi_frames"] = int(point_outside.sum())
        result["landmark_outside_roi_ratio"] = float(point_outside.mean())
        if point_outside.any():
            warnings.append(
                f"{int(point_outside.sum())} frames contain ROI landmarks "
                "outside the 1px tolerance"
            )

        scales = np.asarray(alignment5[:, 2], dtype=np.float64)
        trig_norm = np.sqrt(
            np.asarray(alignment5[:, 3], dtype=np.float64) ** 2
            + np.asarray(alignment5[:, 4], dtype=np.float64) ** 2
        )
        result["alignment_scale_min"] = _safe_stat(scales, "min")
        result["alignment_scale_max"] = _safe_stat(scales, "max")
        result["alignment_trig_norm_max_error"] = _safe_stat(
            np.abs(trig_norm - 1.0),
            "max",
        )
        if np.any(scales <= 0):
            errors.append("mouth_alignment5 contains non-positive scale")
        if result["alignment_trig_norm_max_error"] > 1e-3:
            errors.append("mouth_alignment5 sin/cos norm exceeds 1e-3 error")

        boxes = np.asarray(lip_rois, dtype=np.int64)
        invalid_boxes = (
            (boxes[:, 0] < 0)
            | (boxes[:, 1] < 0)
            | (boxes[:, 2] <= 0)
            | (boxes[:, 3] <= 0)
            | (boxes[:, 0] + boxes[:, 2] > args.face_size)
            | (boxes[:, 1] + boxes[:, 3] > args.face_size)
        )
        result["invalid_lip_roi_frames"] = int(invalid_boxes.sum())
        if invalid_boxes.any():
            errors.append(f"{int(invalid_boxes.sum())} invalid lip ROI boxes")

        centers = np.asarray(alignment5[:, :2], dtype=np.float64)
        angles = np.unwrap(
            np.arctan2(
                np.asarray(alignment5[:, 3], dtype=np.float64),
                np.asarray(alignment5[:, 4], dtype=np.float64),
            )
        )
        center_step = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        scale_step = np.abs(np.diff(np.log(np.maximum(scales, 1e-6))))
        angle_step = np.abs(np.diff(angles))
        result["temporal_center_step_p99_px"] = (
            float(np.percentile(center_step, 99))
            if center_step.size
            else 0.0
        )
        result["temporal_center_step_max_px"] = _safe_stat(center_step, "max")
        result["temporal_scale_log_step_p99"] = (
            float(np.percentile(scale_step, 99)) if scale_step.size else 0.0
        )
        result["temporal_angle_step_p99_deg"] = (
            float(np.degrees(np.percentile(angle_step, 99)))
            if angle_step.size
            else 0.0
        )
    except Exception as error:
        errors.append(f"invalid MediaPipe sequence arrays: {error}")
        direct = None
        alignment5 = None

    try:
        detected = load_meta_detection(metadata_dir, frame_count)
        detected_frames = int(detected.sum())
        detection_ratio = float(detected.mean())
        missing_run = maximum_false_run(detected)
        result["detected_frames"] = detected_frames
        result["detection_ratio"] = detection_ratio
        result["max_missing_run"] = missing_run
        if detected_frames != int(qa_row["detected_frames"]):
            errors.append("meta.csv detected count differs from preprocess QA")
        if missing_run != int(qa_row["max_missing_run"]):
            errors.append("meta.csv missing run differs from preprocess QA")
        if detection_ratio < args.minimum_detection_ratio:
            errors.append(
                f"detection ratio {detection_ratio:.6f} "
                f"< {args.minimum_detection_ratio:.6f}"
            )
        if missing_run > args.maximum_missing_run:
            errors.append(
                f"maximum missing run {missing_run} "
                f"> {args.maximum_missing_run}"
            )
    except Exception as error:
        errors.append(f"invalid MediaPipe detection metadata: {error}")

    indices = sample_indices(frame_count, args.samples_per_clip)
    sampled_geometry: list[np.ndarray] = []
    sampled_pose: list[np.ndarray] = []
    sampled_indices: list[int] = []
    missing_sample_files = 0
    for frame_idx in indices:
        stem = f"{clip_id}_f{int(frame_idx):06d}_mask.npy"
        geometry_path = geometry_dir / stem
        pose_path = pose_dir / stem
        if not geometry_path.exists() or not pose_path.exists():
            missing_sample_files += 1
            continue
        try:
            geometry = np.load(geometry_path).astype(np.float32).reshape(-1)
            pose = np.load(pose_path).astype(np.float32).reshape(-1)
            if geometry.shape != (81,) or not np.isfinite(geometry).all():
                raise ValueError(f"invalid geometry shape/data {geometry.shape}")
            if pose.size < 6 or not np.isfinite(pose[:6]).all():
                raise ValueError(f"invalid pose shape/data {pose.shape}")
            sampled_geometry.append(geometry)
            sampled_pose.append(pose[:6])
            sampled_indices.append(int(frame_idx))
        except Exception as error:
            errors.append(f"frame {int(frame_idx)}: {error}")
    result["sampled_geometry_pose_frames"] = len(sampled_geometry)
    result["missing_sample_geometry_pose_files"] = missing_sample_files
    if missing_sample_files:
        errors.append(
            f"{missing_sample_files}/{len(indices)} sampled geometry/pose files missing"
        )

    if sampled_geometry:
        geometry_array = np.stack(sampled_geometry)
        pose_array = np.stack(sampled_pose)
        teeth = geometry_array[:, 80]
        result["sampled_teeth_min"] = float(teeth.min())
        result["sampled_teeth_max"] = float(teeth.max())
        result["sampled_teeth_mean"] = float(teeth.mean())
        result["sampled_teeth_std"] = float(teeth.std())
        result["sampled_teeth_all_zero"] = bool(np.all(teeth <= 1e-6))
        result["sampled_teeth_all_one"] = bool(
            np.all(teeth >= 1.0 - 1e-6)
        )
        result["sampled_pose_abs_max"] = float(np.abs(pose_array).max())

        if direct is not None and alignment5 is not None:
            valid_indices = np.asarray(sampled_indices, dtype=np.int64)
            canonical = geometry_array[:, :80].reshape(-1, 40, 2)
            reconstructed = reconstruct_roi_points(
                canonical,
                np.asarray(alignment5[valid_indices], dtype=np.float32),
            )
            expected = np.asarray(direct[valid_indices], dtype=np.float32)
            rmse = np.sqrt(np.mean((reconstructed - expected) ** 2, axis=(1, 2)))
            result["alignment_rmse_mean_px"] = float(rmse.mean())
            result["alignment_rmse_p95_px"] = float(np.percentile(rmse, 95))
            result["alignment_rmse_max_px"] = float(rmse.max())
            result["alignment_worst_sample_frame"] = int(
                valid_indices[int(np.argmax(rmse))]
            )
            if result["alignment_rmse_max_px"] >= args.maximum_alignment_rmse:
                errors.append(
                    f"alignment RMSE {result['alignment_rmse_max_px']:.6f}px "
                    f">= {args.maximum_alignment_rmse:.6f}px"
                )

    if not audio_path.exists():
        errors.append(f"missing audio WAV: {audio_path}")
    else:
        try:
            audio_info = sf.info(audio_path)
            result["audio_sample_rate"] = int(audio_info.samplerate)
            result["audio_samples"] = int(audio_info.frames)
            result["audio_duration_seconds"] = float(audio_info.duration)
            expected_feature_frames = wav2vec_output_length(audio_info.frames)
            result["expected_feature_frames"] = expected_feature_frames
            if audio_info.samplerate != 16000:
                errors.append(
                    f"audio sample rate {audio_info.samplerate} != 16000"
                )
        except Exception as error:
            errors.append(f"invalid audio WAV: {error}")
            expected_feature_frames = None

        if not feature_path.exists():
            message = f"missing wav2vec feature: {feature_path}"
            if args.allow_missing_features:
                warnings.append(message)
            else:
                errors.append(message)
        else:
            try:
                feature = np.load(feature_path, mmap_mode="r")
                result["feature_shape"] = list(feature.shape)
                result["feature_dtype"] = str(feature.dtype)
                if (
                    feature.ndim != 2
                    or feature.shape[1] != 768
                    or feature.shape[0] <= 0
                ):
                    errors.append(f"invalid wav2vec shape {feature.shape}")
                if feature.dtype != np.float32:
                    errors.append(f"wav2vec dtype {feature.dtype} != float32")
                if not np.isfinite(feature).all():
                    errors.append("wav2vec feature contains non-finite values")
                result["feature_frames"] = int(feature.shape[0])
                if (
                    expected_feature_frames is not None
                    and feature.shape[0] != expected_feature_frames
                ):
                    errors.append(
                        f"feature length {feature.shape[0]} "
                        f"!= expected {expected_feature_frames}"
                    )
                video_equivalent = feature.shape[0] / 2.0
                result["audio_video_frame_delta"] = float(
                    video_equivalent - frame_count
                )
                if abs(video_equivalent - frame_count) > 2.0:
                    warnings.append(
                        "audio/video duration differs by more than 2 video frames"
                    )
            except Exception as error:
                errors.append(f"invalid wav2vec feature: {error}")

    result["warning_count"] = len(warnings)
    result["error_count"] = len(errors)
    result["qa_pass"] = not errors
    return result


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "clip_id",
        "identity",
        "category",
        "frame_count",
        "detected_frames",
        "detection_ratio",
        "max_missing_run",
        "alignment_rmse_mean_px",
        "alignment_rmse_max_px",
        "sampled_teeth_min",
        "sampled_teeth_max",
        "sampled_teeth_mean",
        "feature_frames",
        "expected_feature_frames",
        "audio_video_frame_delta",
        "warning_count",
        "error_count",
        "qa_pass",
        "warnings",
        "errors",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            output = {key: row.get(key, "") for key in columns}
            output["warnings"] = " | ".join(row.get("warnings", []))
            output["errors"] = " | ".join(row.get("errors", []))
            writer.writerow(output)


def main() -> None:
    args = parse_args()
    metadata_root = args.data_root / "metadata"
    qa_path = metadata_root / "preprocess_qa.jsonl"
    output_jsonl = (
        args.output_jsonl
        or metadata_root / "full_mediapipe_wav2vec_qa.jsonl"
    )
    output_summary = (
        args.output_summary
        or metadata_root / "full_mediapipe_wav2vec_qa_summary.json"
    )
    output_csv = (
        args.output_csv
        or metadata_root / "full_mediapipe_wav2vec_qa.csv"
    )

    source_rows = [
        row
        for row in read_jsonl(qa_path)
        if row.get("status") == "ok"
    ]
    source_rows.sort(key=lambda row: str(row["clip_id"]))
    metadata_dirs = find_metadata_dirs(args.data_root)
    results: list[dict[str, Any]] = []
    for row in tqdm(source_rows, desc="Full HDTF MediaPipe/wav2vec QA"):
        results.append(
            validate_clip(
                args.data_root,
                row,
                metadata_dirs.get(str(row["clip_id"])),
                args,
            )
        )

    write_jsonl(output_jsonl, results)
    write_csv(output_csv, results)

    passed = [row for row in results if row["qa_pass"]]
    failed = [row for row in results if not row["qa_pass"]]
    all_teeth = [
        float(row["sampled_teeth_mean"])
        for row in results
        if "sampled_teeth_mean" in row
    ]
    summary = {
        "data_root": str(args.data_root),
        "clips_checked": len(results),
        "clips_passed": len(passed),
        "clips_failed": len(failed),
        "frames_checked_full_mediapipe": int(
            sum(int(row.get("frame_count", 0)) for row in results)
        ),
        "detected_frames": int(
            sum(int(row.get("detected_frames", 0)) for row in results)
        ),
        "overall_detection_ratio": (
            float(
                sum(int(row.get("detected_frames", 0)) for row in results)
                / max(
                    1,
                    sum(int(row.get("frame_count", 0)) for row in results),
                )
            )
        ),
        "worst_clip_detection_ratio": min(
            (
                {
                    "clip_id": row["clip_id"],
                    "value": float(row.get("detection_ratio", 0.0)),
                }
                for row in results
            ),
            key=lambda item: item["value"],
            default=None,
        ),
        "largest_missing_run": max(
            (
                {
                    "clip_id": row["clip_id"],
                    "value": int(row.get("max_missing_run", 0)),
                }
                for row in results
            ),
            key=lambda item: item["value"],
            default=None,
        ),
        "maximum_alignment_rmse_px": max(
            (
                {
                    "clip_id": row["clip_id"],
                    "frame": row.get("alignment_worst_sample_frame"),
                    "value": float(row.get("alignment_rmse_max_px", 0.0)),
                }
                for row in results
            ),
            key=lambda item: item["value"],
            default=None,
        ),
        "features_valid": sum(
            "feature_frames" in row
            and not any(
                "wav2vec" in error or "feature length" in error
                for error in row["errors"]
            )
            for row in results
        ),
        "sampled_teeth_clip_mean_min": (
            min(all_teeth) if all_teeth else None
        ),
        "sampled_teeth_clip_mean_max": (
            max(all_teeth) if all_teeth else None
        ),
        "failed_clip_ids": [row["clip_id"] for row in failed],
        "output_jsonl": str(output_jsonl),
        "output_csv": str(output_csv),
        "thresholds": {
            "minimum_detection_ratio": args.minimum_detection_ratio,
            "maximum_missing_run": args.maximum_missing_run,
            "maximum_alignment_rmse": args.maximum_alignment_rmse,
            "samples_per_clip": args.samples_per_clip,
        },
    }
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
