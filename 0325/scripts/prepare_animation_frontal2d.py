from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import shutil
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
    frontalize_lips_to_2d,
    interpolate_rotations,
    project_frontal2d_to_roi_numpy,
)
from hdtf_pipeline.prepare import (  # noqa: E402
    FaceMeshDetector,
    LEGACY_LEFT_CORNER,
    LEGACY_RIGHT_CORNER,
    MEDIAPIPE_LIP_IDXS_40,
    _estimate_pose6,
    _interpolate_landmarks,
)


CLIP_PATTERN = re.compile(r"^P\d+_\d+$", re.IGNORECASE)
FRAME_PATTERNS = (
    re.compile(r"crop_f(?P<frame>\d+)_p(?P<person>\d+)"),
    re.compile(r"frame_(?P<frame>\d+)"),
)
IDENTITY_PATTERN = re.compile(r"^(?P<identity>.+)_\d+$")
IDENTITY_AFFINE = np.asarray(
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    dtype=np.float32,
)

_DETECTOR: FaceMeshDetector | None = None
_POSE_ESTIMATOR: CanonicalFacePoseEstimator | None = None
_PERMUTATION: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild animation geometry as MediaPipe-3D frontalized "
            "geometry81 with a native per-frame projection63."
        )
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim\data\processed"),
        help="Legacy animation processed-data root.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            r"C:\LipSyncAnim\data\processed\animation_frontal2d_v2"
        ),
        help="Parallel output root. Legacy files are never overwritten.",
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
        help="Comma-separated clip ids, or 'all'.",
    )
    parser.add_argument("--roi-size", type=int, default=192)
    parser.add_argument("--mouth-width-scale", type=float, default=1.5)
    parser.add_argument("--mouth-height-scale", type=float, default=1.5)
    parser.add_argument(
        "--minimum-mouth-ratio",
        type=float,
        default=64.0 / 512.0,
        help="Minimum mouth crop size relative to the face-crop size.",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--continue-on-error",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--qa-clips",
        default="P1_1",
        help="Comma-separated clips that receive a visual QA sheet.",
    )
    parser.add_argument("--summary-out", type=Path)
    return parser.parse_args()


def _identity_from_clip(clip_id: str) -> str:
    match = IDENTITY_PATTERN.match(clip_id)
    if match is None:
        raise ValueError(f"Cannot derive identity from clip id: {clip_id}")
    return match.group("identity")


def _frame_number(path: Path) -> int | None:
    for pattern in FRAME_PATTERNS:
        match = pattern.search(path.stem)
        if match is not None:
            return int(match.group("frame"))
    return None


def _facial_image_directory(clip_root: Path) -> Path:
    # The restored animation dataset contains all three layouts.
    for name in ("crop", "crops"):
        candidate = clip_root / name
        if candidate.is_dir() and next(candidate.glob("*.jpg"), None):
            return candidate
    if next(clip_root.glob("*.jpg"), None):
        return clip_root
    raise RuntimeError(f"No facial JPG directory found under {clip_root}")


def _index_frames(directory: Path, suffix: str) -> tuple[dict[int, Path], list[int]]:
    paths: dict[int, Path] = {}
    duplicates: list[int] = []
    if not directory.is_dir():
        return paths, duplicates
    for path in sorted(directory.glob(f"*{suffix}")):
        frame = _frame_number(path)
        if frame is None:
            continue
        if frame in paths:
            duplicates.append(frame)
            continue
        paths[frame] = path
    return paths, duplicates


def _discover_clips(args: argparse.Namespace) -> list[str]:
    facial_root = args.processed_root / "facial"
    geometry_root = (
        args.processed_root
        / "frontalized_facial81_with_only_trainsets"
    )
    face_ids = {
        path.name
        for path in facial_root.iterdir()
        if path.is_dir() and CLIP_PATTERN.match(path.name)
    }
    geometry_ids = {
        path.name
        for path in geometry_root.iterdir()
        if path.is_dir() and CLIP_PATTERN.match(path.name)
    }
    available = face_ids & geometry_ids
    if args.clip_ids.strip().lower() == "all":
        return sorted(available, key=_clip_sort_key)
    requested = {
        token.strip()
        for token in args.clip_ids.split(",")
        if token.strip()
    }
    missing = requested - available
    if missing:
        raise ValueError(
            "Clips do not have both facial RGB and geometry81: "
            f"{sorted(missing, key=_clip_sort_key)}"
        )
    return sorted(requested, key=_clip_sort_key)


def _clip_sort_key(clip_id: str) -> tuple[int, int, str]:
    match = re.match(r"^P(\d+)_(\d+)$", clip_id, re.IGNORECASE)
    if match is None:
        return (10**9, 10**9, clip_id)
    return int(match.group(1)), int(match.group(2)), clip_id


def _mouth_rectangle_rect(
    lip_points: np.ndarray,
    image_width: int,
    image_height: int,
    width_scale: float,
    height_scale: float,
    minimum_ratio: float,
) -> tuple[int, int, int, int]:
    minimum = lip_points.min(axis=0)
    maximum = lip_points.max(axis=0)
    center = 0.5 * (minimum + maximum)
    lip_width = float(maximum[0] - minimum[0])
    lip_height = float(maximum[1] - minimum[1])
    minimum_size = max(
        8,
        int(round(min(image_width, image_height) * minimum_ratio)),
    )
    crop_width = min(
        int(math.ceil(max(lip_width * width_scale, minimum_size))),
        image_width,
    )
    crop_height = min(
        int(math.ceil(max(lip_height * height_scale, minimum_size))),
        image_height,
    )
    x1 = int(round(float(center[0]) - crop_width / 2))
    y1 = int(round(float(center[1]) - crop_height / 2))
    x1 = min(max(x1, 0), image_width - crop_width)
    y1 = min(max(y1, 0), image_height - crop_height)
    return x1, y1, crop_width, crop_height


def _expand_face_from_full_frame(
    cropped_face: np.ndarray,
    full_frame: np.ndarray,
    expansion: float = 1.4,
) -> tuple[np.ndarray, float]:
    crop_height, crop_width = cropped_face.shape[:2]
    full_height, full_width = full_frame.shape[:2]
    if crop_height > full_height or crop_width > full_width:
        raise RuntimeError("Facial crop is larger than its full frame")
    response = cv2.matchTemplate(
        full_frame,
        cropped_face,
        cv2.TM_CCOEFF_NORMED,
    )
    _, score, _, location = cv2.minMaxLoc(response)
    if not math.isfinite(score) or score < 0.65:
        raise RuntimeError(
            f"Facial crop/full-frame template match failed: {score}"
        )
    x, y = location
    center_x = x + crop_width / 2.0
    center_y = y + crop_height / 2.0
    side = min(
        int(math.ceil(max(crop_width, crop_height) * expansion)),
        full_width,
        full_height,
    )
    x1 = int(round(center_x - side / 2.0))
    y1 = int(round(center_y - side / 2.0))
    x1 = min(max(x1, 0), full_width - side)
    y1 = min(max(y1, 0), full_height - side)
    return full_frame[y1 : y1 + side, x1 : x1 + side], float(score)


def _safe_reset_directory(path: Path, output_root: Path) -> None:
    resolved_path = path.resolve()
    resolved_root = output_root.resolve()
    resolved_path.relative_to(resolved_root)
    if resolved_path == resolved_root:
        raise RuntimeError("Refusing to delete the output root itself")
    if path.exists():
        shutil.rmtree(path)


def _worker_init(model_path: str, permutation_path: str) -> None:
    global _DETECTOR, _POSE_ESTIMATOR, _PERMUTATION
    model = Path(model_path)
    _DETECTOR = FaceMeshDetector(model)
    _POSE_ESTIMATOR = CanonicalFacePoseEstimator(model)
    _PERMUTATION = np.load(permutation_path).astype(np.int32)
    if _PERMUTATION.shape != (40,):
        raise RuntimeError(
            f"Expected a 40-point permutation, got {_PERMUTATION.shape}"
        )


def _load_legacy_geometry(path: Path) -> np.ndarray:
    geometry = np.load(path).astype(np.float32).reshape(-1)
    if geometry.shape != (81,):
        raise RuntimeError(
            f"Expected legacy geometry81 at {path}, got {geometry.shape}"
        )
    return geometry


def _temporal_summary(geometry: np.ndarray) -> dict[str, float]:
    if len(geometry) < 2:
        return {"step_mean": 0.0, "step_p95": 0.0, "step_max": 0.0}
    points = geometry[:, :80].reshape(-1, 40, 2)
    steps = np.sqrt(np.mean(np.diff(points, axis=0) ** 2, axis=(1, 2)))
    return {
        "step_mean": float(np.mean(steps)),
        "step_p95": float(np.quantile(steps, 0.95)),
        "step_max": float(np.max(steps)),
    }


def _correlation_summary(
    geometry: np.ndarray,
    rotations: np.ndarray,
) -> dict[str, float]:
    coords = geometry[:, :80]
    angles = Rotation.from_matrix(
        rotations.astype(np.float64)
    ).as_euler("xyz")

    def mean_abs_corr(condition: np.ndarray) -> float:
        if len(condition) < 3 or float(np.std(condition)) < 1e-8:
            return 0.0
        correlations: list[float] = []
        for column in range(coords.shape[1]):
            target = coords[:, column]
            if float(np.std(target)) < 1e-8:
                continue
            value = float(np.corrcoef(target, condition)[0, 1])
            if math.isfinite(value):
                correlations.append(abs(value))
        return float(np.mean(correlations)) if correlations else 0.0

    return {
        "mean_abs_coord_yaw_correlation": mean_abs_corr(angles[:, 1]),
        "mean_abs_coord_pitch_correlation": mean_abs_corr(angles[:, 0]),
        "mean_abs_coord_roll_correlation": mean_abs_corr(angles[:, 2]),
    }


def _draw_points(
    image: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    radius: int = 2,
) -> None:
    for x, y in np.asarray(points).reshape(-1, 2):
        cv2.circle(
            image,
            (int(round(float(x))), int(round(float(y)))),
            radius,
            color,
            -1,
            lineType=cv2.LINE_AA,
        )


def _canonical_panel(points: np.ndarray, size: int = 384) -> np.ndarray:
    panel = np.full((size, size, 3), 245, dtype=np.uint8)
    points = np.asarray(points, dtype=np.float32).reshape(40, 2)
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    extent = np.maximum(maximum - minimum, 1e-6)
    scale = 0.72 * size / float(max(extent))
    center = 0.5 * (minimum + maximum)
    display = (points - center) * scale + size / 2
    _draw_points(panel, display, (20, 80, 220), radius=3)
    cv2.putText(
        panel,
        "frontalized geometry80",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    return panel


def _label_panel(image: np.ndarray, label: str) -> np.ndarray:
    output = image.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(
        output,
        label,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return output


def _write_qa_sheet(
    path: Path,
    frame_indices: np.ndarray,
    source_paths: list[Path],
    roi_images: list[np.ndarray],
    canonical: np.ndarray,
    direct: np.ndarray,
    reconstructed: np.ndarray,
) -> None:
    count = min(5, len(frame_indices))
    positions = np.unique(
        np.linspace(0, len(frame_indices) - 1, count).round().astype(int)
    )
    rows: list[np.ndarray] = []
    panel_size = 384
    for position in positions:
        source = cv2.imread(str(source_paths[int(position)]))
        source = cv2.resize(
            source,
            (panel_size, panel_size),
            interpolation=cv2.INTER_LANCZOS4,
        )
        roi = cv2.resize(
            roi_images[int(position)],
            (panel_size, panel_size),
            interpolation=cv2.INTER_NEAREST,
        )
        scale = panel_size / float(roi_images[int(position)].shape[1])
        _draw_points(roi, direct[int(position)] * scale, (0, 255, 0), 3)
        overlay = cv2.resize(
            roi_images[int(position)],
            (panel_size, panel_size),
            interpolation=cv2.INTER_NEAREST,
        )
        _draw_points(overlay, direct[int(position)] * scale, (0, 255, 0), 4)
        _draw_points(
            overlay,
            reconstructed[int(position)] * scale,
            (0, 0, 255),
            2,
        )
        frame = int(frame_indices[int(position)])
        panels = [
            _label_panel(source, f"source face | frame {frame}"),
            _label_panel(roi, "native ROI + direct MediaPipe"),
            _canonical_panel(canonical[int(position)], panel_size),
            _label_panel(
                overlay,
                "projection63 replay | green direct, red replay",
            ),
        ]
        rows.append(np.concatenate(panels, axis=1))
    sheet = np.concatenate(rows, axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise RuntimeError(f"Could not write QA sheet: {path}")


def _process_clip(args: argparse.Namespace, clip_id: str) -> dict[str, object]:
    if _DETECTOR is None or _POSE_ESTIMATOR is None or _PERMUTATION is None:
        _worker_init(
            str(args.face_landmarker_model),
            str(args.permutation),
        )
    assert _DETECTOR is not None
    assert _POSE_ESTIMATOR is not None
    assert _PERMUTATION is not None

    facial_clip_root = args.processed_root / "facial" / clip_id
    facial_dir = _facial_image_directory(facial_clip_root)
    legacy_geometry_dir = (
        args.processed_root
        / "frontalized_facial81_with_only_trainsets"
        / clip_id
    )
    legacy_pose_dir = args.processed_root / "pose" / clip_id
    face_paths, face_duplicates = _index_frames(facial_dir, ".jpg")
    geometry_paths, geometry_duplicates = _index_frames(
        legacy_geometry_dir,
        ".npy",
    )
    pose_paths, pose_duplicates = _index_frames(legacy_pose_dir, ".npy")
    joined_frames = sorted(set(face_paths) & set(geometry_paths))
    if args.max_frames > 0:
        joined_frames = joined_frames[: args.max_frames]
    if not joined_frames:
        raise RuntimeError("No RGB/geometry frames could be joined")

    identity = _identity_from_clip(clip_id)
    identity_roi = f"{identity}_roi"
    output_image_dir = (
        args.output_root / "Image" / identity_roi / clip_id
    )
    output_geometry_dir = (
        args.output_root
        / "frontalized2d_geometry81_v2"
        / clip_id
    )
    output_pose_dir = args.output_root / "pose" / clip_id
    metadata_dir = (
        args.output_root
        / "roi_metadata_frontal2d_v2"
        / identity_roi
        / clip_id
    )
    marker = metadata_dir / "_COMPLETE.json"
    if marker.exists() and not args.overwrite:
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if int(previous.get("frame_count", -1)) == len(joined_frames):
            return previous
    if args.overwrite:
        for directory in (
            output_image_dir,
            output_geometry_dir,
            output_pose_dir,
            metadata_dir,
        ):
            _safe_reset_directory(directory, args.output_root)
    for directory in (
        output_image_dir,
        output_geometry_dir,
        output_pose_dir,
        metadata_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    detected: list[np.ndarray | None] = []
    detected_rotations: list[np.ndarray | None] = []
    source_images: list[np.ndarray] = []
    source_paths: list[Path] = []
    source_modes: list[str] = []
    fallback_match_scores: list[float | None] = []
    image_shapes: list[tuple[int, int]] = []
    for frame in joined_frames:
        source_path = face_paths[frame]
        image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if image is None:
            detected.append(None)
            detected_rotations.append(None)
            source_images.append(np.zeros((1, 1, 3), dtype=np.uint8))
            source_paths.append(source_path)
            source_modes.append("unreadable")
            fallback_match_scores.append(None)
            image_shapes.append((1, 1))
            continue
        points = _DETECTOR.detect(image)
        detected.append(points)
        detected_rotations.append(
            None
            if points is None
            else _POSE_ESTIMATOR.estimate(points)
        )
        source_images.append(image)
        source_paths.append(source_path)
        source_modes.append("native_facial_crop")
        fallback_match_scores.append(None)
        image_shapes.append(image.shape[:2])

    full_frame_dir = facial_clip_root / "frames"
    if not all(points is not None for points in detected) and full_frame_dir.is_dir():
        full_frame_paths, _ = _index_frames(full_frame_dir, ".jpg")
        for index, frame in enumerate(joined_frames):
            if detected[index] is not None or frame not in full_frame_paths:
                continue
            full_path = full_frame_paths[frame]
            full_frame = cv2.imread(str(full_path), cv2.IMREAD_COLOR)
            if full_frame is None or image_shapes[index] == (1, 1):
                continue
            try:
                expanded, match_score = _expand_face_from_full_frame(
                    source_images[index],
                    full_frame,
                )
            except RuntimeError:
                continue
            points = _DETECTOR.detect(expanded)
            if points is None:
                continue
            detected[index] = points
            detected_rotations[index] = _POSE_ESTIMATOR.estimate(points)
            source_images[index] = expanded
            source_paths[index] = full_path
            source_modes[index] = "expanded_full_frame_fallback"
            fallback_match_scores[index] = match_score
            image_shapes[index] = expanded.shape[:2]

    landmarks, valid, max_missing_run = _interpolate_landmarks(detected)
    rotations, rotation_valid, max_rotation_missing_run = (
        interpolate_rotations(detected_rotations)
    )
    if any(height <= 1 or width <= 1 for height, width in image_shapes):
        bad = [
            joined_frames[index]
            for index, (height, width) in enumerate(image_shapes)
            if height <= 1 or width <= 1
        ]
        raise RuntimeError(f"Unreadable source images at frames: {bad}")

    geometries: list[np.ndarray] = []
    poses: list[np.ndarray] = []
    projections: list[np.ndarray] = []
    frontal_landmarks: list[np.ndarray] = []
    direct_landmarks: list[np.ndarray] = []
    reconstructed_landmarks: list[np.ndarray] = []
    mouth_boxes: list[np.ndarray] = []
    roi_images: list[np.ndarray] = []
    reprojection_errors: list[float] = []
    legacy_teeth: list[float] = []

    for sequence_index, frame in enumerate(joined_frames):
        image = source_images[sequence_index]
        height, width = image.shape[:2]
        points = landmarks[sequence_index]
        media_lips_xyz = points[list(MEDIAPIPE_LIP_IDXS_40), :3]
        legacy_lips_xyz = media_lips_xyz[_PERMUTATION]
        legacy_lips_xy = legacy_lips_xyz[:, :2]
        mouth_box = _mouth_rectangle_rect(
            legacy_lips_xy,
            width,
            height,
            args.mouth_width_scale,
            args.mouth_height_scale,
            args.minimum_mouth_ratio,
        )
        x, y, crop_width, crop_height = mouth_box
        roi = cv2.resize(
            image[y : y + crop_height, x : x + crop_width],
            (args.roi_size, args.roi_size),
            interpolation=cv2.INTER_LANCZOS4,
        )
        direct = legacy_lips_xy.copy()
        direct[:, 0] = (
            (direct[:, 0] - x) * args.roi_size / crop_width
        )
        direct[:, 1] = (
            (direct[:, 1] - y) * args.roi_size / crop_height
        )
        original_to_roi = compose_original_to_roi_affine(
            IDENTITY_AFFINE,
            mouth_box,
            args.roi_size,
        )
        canonical, projection = frontalize_lips_to_2d(
            legacy_lips_xyz,
            rotations[sequence_index],
            original_to_roi,
            LEGACY_LEFT_CORNER,
            LEGACY_RIGHT_CORNER,
        )
        old_geometry = _load_legacy_geometry(geometry_paths[frame])
        teeth = float(old_geometry[80])
        geometry81 = np.concatenate(
            [canonical.reshape(-1), np.asarray([teeth], dtype=np.float32)]
        ).astype(np.float32)
        pose6 = _estimate_pose6(points, (height, width))
        reconstructed = project_frontal2d_to_roi_numpy(
            canonical,
            projection,
        )
        rmse = float(
            np.sqrt(np.mean((reconstructed - direct) ** 2))
        )
        output_stem = f"{clip_id}_f{frame:06d}"
        image_out = output_image_dir / f"{output_stem}.jpg"
        if not cv2.imwrite(
            str(image_out),
            roi,
            [cv2.IMWRITE_JPEG_QUALITY, 98],
        ):
            raise RuntimeError(f"Could not write ROI: {image_out}")
        np.save(
            output_geometry_dir / f"{output_stem}_mask.npy",
            geometry81,
        )
        np.save(
            output_pose_dir / f"{output_stem}_mask.npy",
            pose6,
        )

        geometries.append(geometry81)
        poses.append(pose6)
        projections.append(projection)
        frontal_landmarks.append(canonical.astype(np.float32))
        direct_landmarks.append(direct.astype(np.float32))
        reconstructed_landmarks.append(reconstructed.astype(np.float32))
        mouth_boxes.append(np.asarray(mouth_box, dtype=np.int32))
        roi_images.append(roi)
        reprojection_errors.append(rmse)
        legacy_teeth.append(teeth)

    geometry_array = np.stack(geometries).astype(np.float32)
    pose_array = np.stack(poses).astype(np.float32)
    projection_array = np.stack(projections).astype(np.float32)
    frontal_array = np.stack(frontal_landmarks).astype(np.float32)
    direct_array = np.stack(direct_landmarks).astype(np.float32)
    reconstructed_array = np.stack(
        reconstructed_landmarks
    ).astype(np.float32)
    frame_array = np.asarray(joined_frames, dtype=np.int32)
    np.save(metadata_dir / "geometry81.npy", geometry_array)
    np.save(metadata_dir / "pose6.npy", pose_array)
    np.save(metadata_dir / "mouth_projection63.npy", projection_array)
    np.save(
        metadata_dir / "lip_landmarks_frontal2d.npy",
        frontal_array,
    )
    np.save(metadata_dir / "lip_landmarks_roi.npy", direct_array)
    np.save(
        metadata_dir / "lip_landmarks_reprojected.npy",
        reconstructed_array,
    )
    np.save(
        metadata_dir / "face_rotations.npy",
        rotations.astype(np.float32),
    )
    np.save(
        metadata_dir / "mouth_boxes_xywh.npy",
        np.stack(mouth_boxes).astype(np.int32),
    )
    np.save(metadata_dir / "frame_indices.npy", frame_array)
    (metadata_dir / "source_frames.json").write_text(
        json.dumps(
            [
                {
                    "frame": int(frame),
                    "facial_rgb": str(source_paths[index]),
                    "facial_source_mode": source_modes[index],
                    "fallback_template_match": fallback_match_scores[index],
                    "legacy_geometry81": str(geometry_paths[frame]),
                    "legacy_pose6": (
                        str(pose_paths[frame])
                        if frame in pose_paths
                        else None
                    ),
                }
                for index, frame in enumerate(joined_frames)
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    requested_qa = {
        token.strip()
        for token in args.qa_clips.split(",")
        if token.strip()
    }
    qa_path: Path | None = None
    if clip_id in requested_qa:
        qa_path = metadata_dir / "qa_frontal2d_projection63.jpg"
        _write_qa_sheet(
            qa_path,
            frame_array,
            source_paths,
            roi_images,
            frontal_array,
            direct_array,
            reconstructed_array,
        )

    face_frame_set = set(face_paths)
    geometry_frame_set = set(geometry_paths)
    pose_frame_set = set(pose_paths)
    expected_span = set(range(min(joined_frames), max(joined_frames) + 1))
    report: dict[str, object] = {
        "clip_id": clip_id,
        "identity": identity,
        "status": "ok",
        "contract": (
            "MediaPipe XYZ -> inverse head rotation -> frontalized "
            "geometry81 -> native per-frame projection63"
        ),
        "facial_source_directory": str(facial_dir),
        "frame_count": len(joined_frames),
        "first_frame": int(joined_frames[0]),
        "last_frame": int(joined_frames[-1]),
        "missing_inside_joined_span": sorted(expected_span - set(joined_frames)),
        "facial_only_frames": sorted(face_frame_set - geometry_frame_set),
        "geometry_only_frames": sorted(geometry_frame_set - face_frame_set),
        "joined_frames_missing_legacy_pose": sorted(
            set(joined_frames) - pose_frame_set
        ),
        "duplicate_facial_frames": sorted(set(face_duplicates)),
        "duplicate_geometry_frames": sorted(set(geometry_duplicates)),
        "duplicate_pose_frames": sorted(set(pose_duplicates)),
        "landmark_detection_ratio": float(valid.mean()),
        "rotation_detection_ratio": float(rotation_valid.mean()),
        "expanded_full_frame_fallback_frames": [
            int(frame)
            for frame, mode in zip(joined_frames, source_modes)
            if mode == "expanded_full_frame_fallback"
        ],
        "max_landmark_missing_run": int(max_missing_run),
        "max_rotation_missing_run": int(max_rotation_missing_run),
        "reprojection_rmse_mean_px": float(
            np.mean(reprojection_errors)
        ),
        "reprojection_rmse_max_px": float(
            np.max(reprojection_errors)
        ),
        "reprojection_contract_pass": bool(
            float(np.max(reprojection_errors)) < 0.01
        ),
        "finite_geometry81": bool(np.isfinite(geometry_array).all()),
        "finite_pose6": bool(np.isfinite(pose_array).all()),
        "finite_projection63": bool(
            np.isfinite(projection_array).all()
        ),
        "teeth_mean": float(np.mean(legacy_teeth)),
        "teeth_std": float(np.std(legacy_teeth)),
        "temporal": _temporal_summary(geometry_array),
        "frontal_geometry_rotation_correlation": _correlation_summary(
            geometry_array,
            rotations,
        ),
        "image_root": str(output_image_dir),
        "geometry_root": str(output_geometry_dir),
        "pose_root": str(output_pose_dir),
        "metadata_root": str(metadata_dir),
        "qa_sheet": str(qa_path) if qa_path is not None else None,
    }
    marker.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def _process_clip_guarded(
    args: argparse.Namespace,
    clip_id: str,
) -> dict[str, object]:
    try:
        return _process_clip(args, clip_id)
    except Exception as error:
        if not args.continue_on_error:
            raise
        return {
            "clip_id": clip_id,
            "identity": _identity_from_clip(clip_id),
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
        }


def _summarize(
    reports: list[dict[str, object]],
) -> dict[str, object]:
    successful = [
        report for report in reports if report.get("status") == "ok"
    ]
    failures = [
        report for report in reports if report.get("status") != "ok"
    ]
    return {
        "clips": len(reports),
        "successful_clips": len(successful),
        "failed_clips": len(failures),
        "frames": int(
            sum(int(report["frame_count"]) for report in successful)
        ),
        "clips_passing_exact_reprojection": int(
            sum(
                bool(report["reprojection_contract_pass"])
                for report in successful
            )
        ),
        "reprojection_rmse_mean_px": (
            float(
                np.mean(
                    [
                        float(report["reprojection_rmse_mean_px"])
                        for report in successful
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
                        float(report["reprojection_rmse_max_px"])
                        for report in successful
                    ]
                )
            )
            if successful
            else None
        ),
        "failed_clip_ids": [
            str(report["clip_id"]) for report in failures
        ],
        "reports": reports,
    }


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if not args.processed_root.is_dir():
        raise FileNotFoundError(args.processed_root)
    if not args.face_landmarker_model.is_file():
        raise FileNotFoundError(args.face_landmarker_model)
    if not args.permutation.is_file():
        raise FileNotFoundError(args.permutation)
    args.output_root.mkdir(parents=True, exist_ok=True)
    clip_ids = _discover_clips(args)
    print(
        f"clips={len(clip_ids)} workers={args.workers} "
        f"output={args.output_root}",
        flush=True,
    )
    reports: list[dict[str, object]] = []
    if args.workers == 1:
        _worker_init(
            str(args.face_landmarker_model),
            str(args.permutation),
        )
        for index, clip_id in enumerate(clip_ids, start=1):
            report = _process_clip_guarded(args, clip_id)
            reports.append(report)
            print(
                f"[{index}/{len(clip_ids)}] {clip_id}: "
                f"{report.get('status')} "
                f"frames={report.get('frame_count', 0)} "
                f"reproj_max={report.get('reprojection_rmse_max_px')}",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_worker_init,
            initargs=(
                str(args.face_landmarker_model),
                str(args.permutation),
            ),
        ) as executor:
            future_to_clip = {
                executor.submit(_process_clip_guarded, args, clip_id): clip_id
                for clip_id in clip_ids
            }
            for index, future in enumerate(
                concurrent.futures.as_completed(future_to_clip),
                start=1,
            ):
                clip_id = future_to_clip[future]
                report = future.result()
                reports.append(report)
                print(
                    f"[{index}/{len(clip_ids)}] {clip_id}: "
                    f"{report.get('status')} "
                    f"frames={report.get('frame_count', 0)} "
                    f"reproj_max={report.get('reprojection_rmse_max_px')}",
                    flush=True,
                )
    order = {
        clip_id: index for index, clip_id in enumerate(clip_ids)
    }
    reports.sort(key=lambda report: order[str(report["clip_id"])])
    summary = _summarize(reports)
    summary_out = args.summary_out
    if summary_out is None:
        summary_out = args.output_root / "summary.json"
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
