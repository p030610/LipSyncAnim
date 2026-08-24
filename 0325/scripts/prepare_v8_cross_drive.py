from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pose_aware_roi_generator.geometry import load_geometry81, load_pose6
from pose_aware_roi_generator.rasterizer import INNER_LIP_NODES, OUTER_LIP_NODES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare exact source-pose and driver-motion arrays for V8 cross-driving."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-clip", required=True)
    parser.add_argument("--driver-clip", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--duration-frames", type=int, default=250)
    parser.add_argument("--search-stride", type=int, default=25)
    return parser.parse_args()


def identity_for_clip(clip_id: str) -> str:
    return clip_id.rsplit("_", 1)[0]


def metadata_dir(data_root: Path, clip_id: str) -> Path:
    identity = identity_for_clip(clip_id)
    return data_root / "processed" / "roi_metadata" / f"{identity}_roi" / clip_id


def roi_path(data_root: Path, clip_id: str, frame_idx: int) -> Path:
    identity = identity_for_clip(clip_id)
    return (
        data_root
        / "processed"
        / "Image"
        / f"{identity}_roi"
        / f"{clip_id}_f{frame_idx:06d}.jpg"
    )


def frame_array_path(
    data_root: Path,
    category: str,
    clip_id: str,
    frame_idx: int,
) -> Path:
    return (
        data_root
        / "processed"
        / category
        / clip_id
        / f"{clip_id}_f{frame_idx:06d}_mask.npy"
    )


def normalized_opening(landmarks: np.ndarray) -> np.ndarray:
    inner = landmarks[:, np.asarray(INNER_LIP_NODES)]
    outer = landmarks[:, np.asarray(OUTER_LIP_NODES)]
    opening = np.ptp(inner[..., 1], axis=1)
    width = np.ptp(outer[..., 0], axis=1)
    return opening / np.maximum(width, 1e-6)


def alignment_stability(alignment: np.ndarray) -> np.ndarray:
    center = alignment[:, :2]
    center_median = np.median(center, axis=0)
    center_scale = max(float(np.median(np.abs(alignment[:, 2]))), 1e-6)
    center_distance = np.linalg.norm(center - center_median[None], axis=1) / center_scale
    scale = np.maximum(np.abs(alignment[:, 2]), 1e-6)
    scale_distance = np.abs(np.log(scale / np.median(scale)))
    return center_distance + scale_distance


def select_source_frames(
    landmarks: np.ndarray,
    alignment: np.ndarray,
) -> tuple[int, int]:
    opening = normalized_opening(landmarks)
    stability = alignment_stability(alignment)
    neutral_threshold = float(np.quantile(opening, 0.2))
    open_low = float(np.quantile(opening, 0.8))
    open_high = float(np.quantile(opening, 0.95))

    neutral_candidates = np.flatnonzero(opening <= neutral_threshold)
    reference_candidates = np.flatnonzero(
        (opening >= open_low) & (opening <= open_high)
    )
    if neutral_candidates.size == 0 or reference_candidates.size == 0:
        raise RuntimeError("Unable to select source/reference frame candidates.")
    source_idx = int(
        neutral_candidates[np.argmin(stability[neutral_candidates])]
    )
    reference_score = stability[reference_candidates] - 0.25 * opening[
        reference_candidates
    ]
    reference_idx = int(reference_candidates[np.argmin(reference_score)])
    return source_idx, reference_idx


def select_driver_window(
    landmarks: np.ndarray,
    duration: int,
    stride: int,
) -> int:
    opening = normalized_opening(landmarks)
    if len(opening) < duration:
        return 0
    best_start = 0
    best_score = float("-inf")
    for start in range(0, len(opening) - duration + 1, max(1, stride)):
        values = opening[start : start + duration]
        score = float(np.std(values) + 0.35 * np.ptp(values))
        if score > best_score:
            best_score = score
            best_start = start
    return best_start


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source_meta = metadata_dir(args.data_root, args.source_clip)
    driver_meta = metadata_dir(args.data_root, args.driver_clip)
    source_landmarks = np.load(
        source_meta / "lip_landmarks_roi.npy",
        mmap_mode="r",
    )
    source_alignment = np.load(
        source_meta / "mouth_alignment5.npy",
        mmap_mode="r",
    )
    driver_landmarks = np.load(
        driver_meta / "lip_landmarks_roi.npy",
        mmap_mode="r",
    )
    if source_landmarks.shape[0] != source_alignment.shape[0]:
        raise ValueError("Source landmark/alignment lengths differ.")

    source_frame, reference_frame = select_source_frames(
        source_landmarks,
        source_alignment,
    )
    duration = min(int(args.duration_frames), len(driver_landmarks))
    driver_start = select_driver_window(
        driver_landmarks,
        duration,
        args.search_stride,
    )
    driver_stop = driver_start + duration

    geometry = np.stack(
        [
            load_geometry81(
                frame_array_path(
                    args.data_root,
                    "frontalized_facial81_with_only_trainsets",
                    args.driver_clip,
                    frame_idx,
                )
            )
            for frame_idx in range(driver_start, driver_stop)
        ]
    ).astype(np.float32)
    source_pose = load_pose6(
        frame_array_path(
            args.data_root,
            "pose",
            args.source_clip,
            source_frame,
        )
    ).astype(np.float32)
    pose = np.repeat(source_pose[None], duration, axis=0)
    alignment = np.repeat(
        np.asarray(source_alignment[source_frame], dtype=np.float32)[None],
        duration,
        axis=0,
    )

    geometry_path = args.out_dir / "driver_geometry81.npy"
    pose_path = args.out_dir / "source_pose6.npy"
    alignment_path = args.out_dir / "source_mouth_alignment5.npy"
    np.save(geometry_path, geometry)
    np.save(pose_path, pose)
    np.save(alignment_path, alignment)

    driver_identity = identity_for_clip(args.driver_clip)
    audio_feature_path = (
        args.data_root
        / "processed"
        / "features_layer6"
        / f"{driver_identity}_16khz"
        / f"{args.driver_clip}_c.npy"
    )
    summary = {
        "source_clip": args.source_clip,
        "source_frame": source_frame,
        "source_roi": str(
            roi_path(args.data_root, args.source_clip, source_frame)
        ),
        "reference_frame": reference_frame,
        "reference_roi": str(
            roi_path(args.data_root, args.source_clip, reference_frame)
        ),
        "driver_clip": args.driver_clip,
        "driver_frame_start": driver_start,
        "driver_frame_stop_exclusive": driver_stop,
        "frames": duration,
        "fps": 25,
        "geometry_sequence": str(geometry_path),
        "pose_sequence": str(pose_path),
        "mouth_alignment_sequence": str(alignment_path),
        "audio_features": str(audio_feature_path),
    }
    (args.out_dir / "cross_drive_inputs.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
