from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hdtf_pipeline.frontal2d import (  # noqa: E402
    CanonicalFacePoseEstimator,
    compose_original_to_roi_affine,
    expression_anchor_deltas,
    frontalize_lips_to_2d,
    head_relative_mouth_anchor,
    interpolate_rotations,
    project_frontal2d_to_roi_numpy,
)
from hdtf_pipeline.metadata import load_manifest  # noqa: E402
from hdtf_pipeline.prepare import (  # noqa: E402
    FaceMeshDetector,
    LEGACY_LEFT_CORNER,
    LEGACY_RIGHT_CORNER,
    MEDIAPIPE_LIP_IDXS_40,
    _face_affine,
    _interpolate_landmarks,
    _mouth_rectangle,
    _stable_face_square,
    _transform_points,
)


def load_pose6_numpy(path: Path) -> np.ndarray:
    """Load precomputed HDTF pose without importing PyTorch in every worker."""

    value = np.load(path).astype(np.float32).reshape(-1)
    if value.shape[0] < 6:
        raise ValueError(f"Expected pose6 at {path}, got shape {value.shape}")
    return value[:6].copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build pose-frontalized 2D geometry81 and exact projection63 "
            "without modifying legacy HDTF preprocessing."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"D:\LipSyncAnim_HDTF\metadata\official_clips.jsonl"),
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        default=Path(r"D:\LipSyncAnim_HDTF\clips_cfr25"),
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed"),
    )
    parser.add_argument(
        "--permutation",
        type=Path,
        default=Path(
            r"D:\LipSyncAnim_HDTF\metadata"
            r"\mediapipe_to_legacy40_permutation.npy"
        ),
    )
    parser.add_argument(
        "--face-landmarker-model",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "checkpoints"
        / "mediapipe"
        / "face_landmarker.task",
    )
    parser.add_argument(
        "--clip-ids",
        default="all",
        help="Comma-separated clip ids, or 'all' for every manifest clip.",
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--roi-size", type=int, default=192)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of clips processed concurrently.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--continue-on-error",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--only-existing-legacy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For --clip-ids all, keep only clips with completed legacy ROI "
            "metadata. This selects the 415 locally processed HDTF clips."
        ),
    )
    parser.add_argument("--summary-out", type=Path)
    return parser.parse_args()


def correlation_summary(
    geometry: np.ndarray,
    pose: np.ndarray,
) -> dict[str, float]:
    coords = geometry[:, :80]
    yaw = np.arctan2(pose[:, 0], pose[:, 1])
    pitch = np.arctan2(pose[:, 2], pose[:, 3])

    def mean_abs_corr(condition: np.ndarray) -> float:
        if len(condition) < 3 or float(np.std(condition)) < 1e-8:
            return 0.0
        values: list[float] = []
        for index in range(coords.shape[1]):
            target = coords[:, index]
            if float(np.std(target)) < 1e-8:
                continue
            values.append(
                abs(float(np.corrcoef(target, condition)[0, 1]))
            )
        return float(np.mean(values)) if values else 0.0

    return {
        "mean_abs_coord_yaw_correlation": mean_abs_corr(yaw),
        "mean_abs_coord_pitch_correlation": mean_abs_corr(pitch),
    }


def temporal_summary(geometry: np.ndarray) -> dict[str, float]:
    if len(geometry) < 2:
        return {
            "step_mean": 0.0,
            "step_p95": 0.0,
            "step_max": 0.0,
        }
    points = geometry[:, :80].reshape(-1, 40, 2)
    steps = np.sqrt(np.mean(np.diff(points, axis=0) ** 2, axis=(1, 2)))
    return {
        "step_mean": float(np.mean(steps)),
        "step_p95": float(np.quantile(steps, 0.95)),
        "step_max": float(np.max(steps)),
    }


def rotation_correlation_summary(
    geometry: np.ndarray,
    rotations: np.ndarray,
) -> dict[str, float]:
    angles = Rotation.from_matrix(
        rotations.astype(np.float64)
    ).as_euler("xyz")
    pose = np.stack(
        [
            np.sin(angles[:, 1]),
            np.cos(angles[:, 1]),
            np.sin(angles[:, 0]),
            np.cos(angles[:, 0]),
            np.sin(angles[:, 2]),
            np.cos(angles[:, 2]),
        ],
        axis=1,
    ).astype(np.float32)
    return correlation_summary(geometry, pose)


def process_clip(args: argparse.Namespace, clip) -> dict[str, object]:
    video_path = args.video_root / f"{clip.clip_id}.mp4"
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    identity_roi = f"{clip.identity}_roi"
    geometry_root = (
        args.processed_root / "frontalized2d_geometry81_v2" / clip.clip_id
    )
    metadata_root = (
        args.processed_root
        / "roi_metadata_frontal2d_v2"
        / identity_roi
        / clip.clip_id
    )
    marker = metadata_root / "_COMPLETE.json"
    legacy_marker = (
        args.processed_root
        / "roi_metadata"
        / identity_roi
        / clip.clip_id
        / "_COMPLETE.json"
    )
    expected_frame_count = None
    if legacy_marker.exists():
        expected_frame_count = int(
            json.loads(legacy_marker.read_text(encoding="utf-8")).get(
                "frame_count",
                0,
            )
        )
    anchor_outputs = (
        metadata_root / "mouth_expression_delta3.npy",
        metadata_root / "mouth_expression_face_scale.npy",
    )
    if marker.exists() and all(path.exists() for path in anchor_outputs) and not args.overwrite:
        previous = json.loads(marker.read_text(encoding="utf-8"))
        desired_count = expected_frame_count
        if args.max_frames > 0 and desired_count is not None:
            desired_count = min(desired_count, args.max_frames)
        if (
            desired_count is None
            or int(previous.get("frame_count", 0)) == desired_count
        ):
            return previous
    geometry_root.mkdir(parents=True, exist_ok=True)
    metadata_root.mkdir(parents=True, exist_ok=True)

    permutation = np.load(args.permutation).astype(np.int32)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    detected: list[np.ndarray | None] = []
    detected_rotations: list[np.ndarray | None] = []
    pose_estimator = CanonicalFacePoseEstimator(args.face_landmarker_model)
    with FaceMeshDetector(args.face_landmarker_model) as mesh_detector:
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            points = mesh_detector.detect(frame)
            detected.append(points)
            detected_rotations.append(
                None if points is None else pose_estimator.estimate(points)
            )
            frame_index += 1
    capture.release()
    if not detected:
        raise RuntimeError(f"No frames decoded from {video_path}")

    landmarks, valid, max_missing_run = _interpolate_landmarks(detected)
    rotations, rotation_valid, max_rotation_missing_run = (
        interpolate_rotations(detected_rotations)
    )
    face_box = _stable_face_square(landmarks, valid, clip.crop_ratio)
    process_count = len(landmarks)
    if args.max_frames > 0:
        process_count = min(process_count, args.max_frames)
    landmarks = landmarks[:process_count]
    valid = valid[:process_count]
    rotations = rotations[:process_count]
    rotation_valid = rotation_valid[:process_count]
    old_geometry_root = (
        args.processed_root
        / "frontalized_facial81_with_only_trainsets"
        / clip.clip_id
    )
    old_pose_root = args.processed_root / "pose" / clip.clip_id
    old_direct_path = (
        args.processed_root
        / "roi_metadata"
        / identity_roi
        / clip.clip_id
        / "lip_landmarks_roi.npy"
    )
    old_direct = (
        np.load(old_direct_path).astype(np.float32)
        if old_direct_path.exists()
        else None
    )

    geometries: list[np.ndarray] = []
    old_geometries: list[np.ndarray] = []
    poses: list[np.ndarray] = []
    projections: list[np.ndarray] = []
    frontal_landmarks: list[np.ndarray] = []
    direct_landmarks: list[np.ndarray] = []
    absolute_expression_anchors: list[np.ndarray] = []
    expression_face_scales: list[float] = []
    replay_errors: list[float] = []
    reprojection_errors: list[float] = []
    face_affine = _face_affine(face_box, 512)
    for frame_index, points in enumerate(landmarks):
        face_points = _transform_points(points, face_affine)
        media_lips_face = face_points[list(MEDIAPIPE_LIP_IDXS_40), :2]
        legacy_lips_face = media_lips_face[permutation]
        mouth_box = _mouth_rectangle(
            legacy_lips_face,
            512,
            1.5,
            1.5,
            64,
        )
        x, y, width, height = mouth_box
        direct = legacy_lips_face.copy()
        direct[:, 0] = (direct[:, 0] - x) * args.roi_size / width
        direct[:, 1] = (direct[:, 1] - y) * args.roi_size / height
        original_to_roi = compose_original_to_roi_affine(
            face_affine,
            mouth_box,
            args.roi_size,
        )
        media_lips_xyz = points[list(MEDIAPIPE_LIP_IDXS_40), :3]
        legacy_lips_xyz = media_lips_xyz[permutation]
        canonical, projection = frontalize_lips_to_2d(
            legacy_lips_xyz,
            rotations[frame_index],
            original_to_roi,
            LEGACY_LEFT_CORNER,
            LEGACY_RIGHT_CORNER,
        )
        absolute_anchor, expression_face_scale = head_relative_mouth_anchor(
            points,
            rotations[frame_index],
        )
        old_geometry_path = (
            old_geometry_root
            / f"{clip.clip_id}_f{frame_index:06d}_mask.npy"
        )
        old_geometry = np.load(old_geometry_path).astype(np.float32)
        geometry81 = np.concatenate(
            [canonical.reshape(-1), old_geometry[80:81]],
            axis=0,
        ).astype(np.float32)
        pose_path = (
            old_pose_root
            / f"{clip.clip_id}_f{frame_index:06d}_mask.npy"
        )
        pose = load_pose6_numpy(pose_path)
        reconstructed = project_frontal2d_to_roi_numpy(
            canonical,
            projection,
        )
        reprojection_errors.append(
            float(np.sqrt(np.mean((reconstructed - direct) ** 2)))
        )
        if old_direct is not None and frame_index < len(old_direct):
            replay_errors.append(
                float(
                    np.sqrt(
                        np.mean(
                            (direct - old_direct[frame_index]) ** 2
                        )
                    )
                )
            )

        np.save(
            geometry_root
            / f"{clip.clip_id}_f{frame_index:06d}_mask.npy",
            geometry81,
        )
        geometries.append(geometry81)
        old_geometries.append(old_geometry)
        poses.append(pose)
        projections.append(projection)
        frontal_landmarks.append(canonical)
        direct_landmarks.append(direct.astype(np.float32))
        absolute_expression_anchors.append(absolute_anchor)
        expression_face_scales.append(expression_face_scale)

    geometry_array = np.stack(geometries).astype(np.float32)
    old_geometry_array = np.stack(old_geometries).astype(np.float32)
    pose_array = np.stack(poses).astype(np.float32)
    projection_array = np.stack(projections).astype(np.float32)
    frontal_array = np.stack(frontal_landmarks).astype(np.float32)
    direct_array = np.stack(direct_landmarks).astype(np.float32)
    absolute_anchor_array = np.stack(absolute_expression_anchors).astype(np.float32)
    expression_delta_array, neutral_anchor = expression_anchor_deltas(
        absolute_anchor_array,
        geometry_array,
    )
    np.save(metadata_root / "geometry81.npy", geometry_array)
    np.save(metadata_root / "mouth_projection63.npy", projection_array)
    np.save(metadata_root / "lip_landmarks_frontal2d.npy", frontal_array)
    np.save(metadata_root / "lip_landmarks_roi.npy", direct_array)
    np.save(metadata_root / "face_rotations.npy", rotations.astype(np.float32))
    np.save(metadata_root / "mouth_anchor_head3.npy", absolute_anchor_array)
    np.save(metadata_root / "mouth_expression_delta3.npy", expression_delta_array)
    np.save(
        metadata_root / "mouth_expression_face_scale.npy",
        np.asarray(expression_face_scales, dtype=np.float32),
    )
    np.save(metadata_root / "mouth_neutral_anchor3.npy", neutral_anchor)

    report: dict[str, object] = {
        "clip_id": clip.clip_id,
        "identity": clip.identity,
        "status": "ok",
        "frame_count": len(landmarks),
        "landmark_detection_ratio": float(valid.mean()),
        "rotation_detection_ratio": float(rotation_valid.mean()),
        "max_landmark_missing_run": int(max_missing_run),
        "max_rotation_missing_run": int(max_rotation_missing_run),
        "reprojection_rmse_mean_px": float(np.mean(reprojection_errors)),
        "reprojection_rmse_max_px": float(np.max(reprojection_errors)),
        "legacy_roi_replay_rmse_mean_px": (
            float(np.mean(replay_errors)) if replay_errors else None
        ),
        "legacy_roi_replay_rmse_max_px": (
            float(np.max(replay_errors)) if replay_errors else None
        ),
        "old_pose_correlation": correlation_summary(
            old_geometry_array,
            pose_array,
        ),
        "frontal2d_pose_correlation": correlation_summary(
            geometry_array,
            pose_array,
        ),
        "old_pose_source_correlation": rotation_correlation_summary(
            old_geometry_array,
            rotations,
        ),
        "frontal2d_pose_source_correlation": rotation_correlation_summary(
            geometry_array,
            rotations,
        ),
        "old_temporal": temporal_summary(old_geometry_array),
        "frontal2d_temporal": temporal_summary(geometry_array),
        "geometry_root": str(geometry_root),
        "metadata_root": str(metadata_root),
    }
    marker.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def process_clip_guarded(
    args: argparse.Namespace,
    clip,
) -> dict[str, object]:
    try:
        return process_clip(args, clip)
    except Exception as error:
        if not args.continue_on_error:
            raise
        return {
            "clip_id": clip.clip_id,
            "identity": clip.identity,
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
        }


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    manifest_clips = load_manifest(args.manifest)
    if args.clip_ids.strip().lower() == "all":
        clips = list(manifest_clips)
        if args.only_existing_legacy:
            clips = [
                clip
                for clip in clips
                if (
                    args.processed_root
                    / "roi_metadata"
                    / f"{clip.identity}_roi"
                    / clip.clip_id
                    / "_COMPLETE.json"
                ).exists()
            ]
    else:
        requested = {
            token.strip()
            for token in args.clip_ids.split(",")
            if token.strip()
        }
        clips = [
            clip
            for clip in manifest_clips
            if clip.clip_id in requested
        ]
        missing = requested - {clip.clip_id for clip in clips}
        if missing:
            raise ValueError(f"Unknown clip ids: {sorted(missing)}")
    reports: list[dict[str, object]] = []
    if args.workers == 1:
        for index, clip in enumerate(clips, start=1):
            report = process_clip_guarded(args, clip)
            reports.append(report)
            print(
                f"[{index}/{len(clips)}] {clip.clip_id}: "
                f"{report.get('status', 'unknown')}",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers
        ) as executor:
            future_to_clip = {
                executor.submit(process_clip_guarded, args, clip): clip
                for clip in clips
            }
            for index, future in enumerate(
                concurrent.futures.as_completed(future_to_clip),
                start=1,
            ):
                clip = future_to_clip[future]
                report = future.result()
                reports.append(report)
                print(
                    f"[{index}/{len(clips)}] {clip.clip_id}: "
                    f"{report.get('status', 'unknown')}",
                    flush=True,
                )
    report_order = {
        clip.clip_id: index
        for index, clip in enumerate(clips)
    }
    reports.sort(key=lambda row: report_order[str(row["clip_id"])])
    successful = [row for row in reports if row.get("status") == "ok"]
    summary = {
        "clips": len(reports),
        "successful_clips": len(successful),
        "failed_clips": len(reports) - len(successful),
        "frames": int(
            sum(int(row["frame_count"]) for row in successful)
        ),
        "reprojection_rmse_mean_px": (
            float(
                np.mean(
                    [
                        float(row["reprojection_rmse_mean_px"])
                        for row in successful
                    ]
                )
            )
            if successful
            else None
        ),
        "reprojection_rmse_max_px": (
            float(
                np.max(
                    [
                        float(row["reprojection_rmse_max_px"])
                        for row in successful
                    ]
                )
            )
            if successful
            else None
        ),
        "reports": reports,
    }
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
