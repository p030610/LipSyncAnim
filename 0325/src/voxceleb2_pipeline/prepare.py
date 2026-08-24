from __future__ import annotations

import concurrent.futures
import json
import math
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from hdtf_pipeline.frontal2d import (
    CanonicalFacePoseEstimator,
    frontalize_lips_to_2d,
    interpolate_rotations,
    project_frontal2d_to_roi_numpy,
)
from hdtf_pipeline.prepare import (
    FaceMeshDetector,
    LEGACY_LEFT_CORNER,
    LEGACY_RIGHT_CORNER,
    MEDIAPIPE_LIP_IDXS_40,
    _estimate_pose6,
    _interpolate_landmarks,
    _teeth_score,
)


DEFAULT_DATA_ROOT = Path(r"C:\LipSyncAnim_VoxCeleb2_Work")
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "checkpoints"
    / "mediapipe"
    / "face_landmarker.task"
)
DEFAULT_PERMUTATION = Path(
    r"D:\LipSyncAnim_HDTF\metadata\mediapipe_to_legacy40_permutation.npy"
)
ROI_SIZE = 192


@dataclass(frozen=True)
class VoxClip:
    clip_id: str
    identity: str
    source_path: Path
    track_path: Path
    frame_count: int
    duration_seconds: float
    youtube_id: str
    utterance_id: str
    source_row: dict[str, Any]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def audit_dataset(data_root: Path = DEFAULT_DATA_ROOT) -> dict[str, Any]:
    for directory in (
        data_root / "processed" / "Image",
        data_root / "processed" / "frontalized2d_geometry81_v3",
        data_root / "processed" / "pose",
        data_root / "processed" / "features_layer6",
        data_root / "processed" / "roi_metadata",
        data_root / "processed" / "roi_metadata_frontal2d_v3",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    source_manifest = data_root / "metadata" / "large_manifest.jsonl"
    rows = _read_jsonl(source_manifest)
    available = [
        row
        for row in rows
        if (data_root / Path(row["clip_relpath"])).is_file()
        and (data_root / Path(row["track_relpath"])).is_file()
    ]
    counters: dict[str, int] = {}
    output_rows: list[dict[str, Any]] = []
    for row in sorted(
        available,
        key=lambda item: (
            item["speaker_id"],
            item["youtube_id"],
            item["utterance_id"],
        ),
    ):
        identity = str(row["speaker_id"]).lower()
        sequence = counters.get(identity, 0)
        counters[identity] = sequence + 1
        output = dict(row)
        output.update(
            {
                "clip_id": f"{identity}_{sequence:06d}",
                "identity": identity,
                "source_clip_relpath": row["clip_relpath"],
                "expected_frame_count": int(row["frame_count"]),
            }
        )
        output_rows.append(output)

    output_manifest = data_root / "metadata" / "available_manifest.jsonl"
    _write_jsonl(output_manifest, output_rows)
    summary = {
        "requested_clips": len(rows),
        "available_clips": len(output_rows),
        "missing_clips": len(rows) - len(output_rows),
        "available_speakers": len(counters),
        "expected_frames": sum(row["expected_frame_count"] for row in output_rows),
        "expected_hours": sum(float(row["duration_sec"]) for row in output_rows)
        / 3600.0,
        "manifest": str(output_manifest),
    }
    _write_json(data_root / "metadata" / "audit_summary.json", summary)
    return summary


def load_available_clips(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    clip_ids: set[str] | None = None,
    max_clips: int = 0,
) -> list[VoxClip]:
    path = data_root / "metadata" / "available_manifest.jsonl"
    if not path.exists():
        audit_dataset(data_root)
    clips: list[VoxClip] = []
    for row in _read_jsonl(path):
        if clip_ids and row["clip_id"] not in clip_ids:
            continue
        clips.append(
            VoxClip(
                clip_id=row["clip_id"],
                identity=row["identity"],
                source_path=data_root / Path(row["source_clip_relpath"]),
                track_path=data_root / Path(row["track_relpath"]),
                frame_count=int(row["expected_frame_count"]),
                duration_seconds=float(row["duration_sec"]),
                youtube_id=str(row["youtube_id"]),
                utterance_id=str(row["utterance_id"]),
                source_row=row,
            )
        )
        if max_clips > 0 and len(clips) >= max_clips:
            break
    return clips


def parse_track(path: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    rows: list[tuple[int, float, float, float, float]] = []
    in_frames = False
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.upper().startswith("FRAME"):
            in_frames = True
            continue
        if not in_frames and ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip().lower().replace(" ", "_")] = value.strip()
            continue
        if in_frames:
            tokens = line.split()
            if len(tokens) >= 5:
                try:
                    rows.append(
                        (
                            int(tokens[0]),
                            float(tokens[1]),
                            float(tokens[2]),
                            float(tokens[3]),
                            float(tokens[4]),
                        )
                    )
                except ValueError:
                    continue
    if not rows:
        raise ValueError(f"No frame bbox rows in {path}")
    metadata["frames"] = rows
    return metadata


def _expanded_track_crop(
    frame: np.ndarray,
    bbox: tuple[int, float, float, float, float],
    expansion: float,
) -> tuple[np.ndarray, tuple[int, int]] | None:
    _, x, y, width, height = bbox
    frame_height, frame_width = frame.shape[:2]
    center_x = (x + 0.5 * width) * frame_width
    center_y = (y + 0.5 * height) * frame_height
    crop_width = width * frame_width * expansion
    crop_height = height * frame_height * expansion
    x1 = max(0, int(math.floor(center_x - 0.5 * crop_width)))
    y1 = max(0, int(math.floor(center_y - 0.5 * crop_height)))
    x2 = min(frame_width, int(math.ceil(center_x + 0.5 * crop_width)))
    y2 = min(frame_height, int(math.ceil(center_y + 0.5 * crop_height)))
    if x2 - x1 < 64 or y2 - y1 < 64:
        return None
    return frame[y1:y2, x1:x2], (x1, y1)


def _detect_target_face(
    detector: FaceMeshDetector,
    frame: np.ndarray,
    bbox: tuple[int, float, float, float, float],
    expansion: float,
) -> np.ndarray | None:
    cropped = _expanded_track_crop(frame, bbox, expansion)
    if cropped is None:
        return None
    image, (x1, y1) = cropped
    points = detector.detect(image)
    if points is None:
        return None
    points[:, 0] += float(x1)
    points[:, 1] += float(y1)
    return points


def _mouth_box(
    lips: np.ndarray,
    *,
    width_scale: float,
    height_scale: float,
    minimum_size: float,
) -> np.ndarray:
    minimum = lips.min(axis=0)
    maximum = lips.max(axis=0)
    center = 0.5 * (minimum + maximum)
    width = max(float(maximum[0] - minimum[0]) * width_scale, minimum_size)
    height = max(float(maximum[1] - minimum[1]) * height_scale, minimum_size)
    return np.asarray(
        [center[0] - width / 2, center[1] - height / 2, width, height],
        dtype=np.float32,
    )


def _smooth_boxes(boxes: np.ndarray, radius: int = 2) -> np.ndarray:
    if radius <= 0 or len(boxes) <= 1:
        return boxes.astype(np.float32)
    kernel = np.ones(2 * radius + 1, dtype=np.float32)
    kernel /= float(kernel.sum())
    padded = np.pad(boxes, ((radius, radius), (0, 0)), mode="edge")
    output = np.empty_like(boxes, dtype=np.float32)
    for column in range(boxes.shape[1]):
        output[:, column] = np.convolve(
            padded[:, column],
            kernel,
            mode="valid",
        )
    return output


def aspect_preserving_roi_affine(
    mouth_box: np.ndarray,
    roi_size: int = ROI_SIZE,
    padding: int = 2,
) -> np.ndarray:
    x, y, width, height = [float(value) for value in mouth_box]
    available = max(float(roi_size - 2 * padding), 1.0)
    scale = min(available / max(width, 1e-6), available / max(height, 1e-6))
    offset_x = 0.5 * (float(roi_size) - width * scale)
    offset_y = 0.5 * (float(roi_size) - height * scale)
    return np.asarray(
        [
            [scale, 0.0, offset_x - x * scale],
            [0.0, scale, offset_y - y * scale],
        ],
        dtype=np.float32,
    )


def _transform_xy(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
    return (
        points[:, :2] @ affine[:, :2].T + affine[:, 2]
    ).astype(np.float32)


def _process_clip(
    clip: VoxClip,
    data_root: Path,
    detector: FaceMeshDetector,
    pose_estimator: CanonicalFacePoseEstimator,
    permutation: np.ndarray,
    *,
    roi_size: int,
    track_expansion: float,
    width_scale: float,
    height_scale: float,
    minimum_mouth_size: float,
    jpeg_quality: int,
    overwrite: bool,
) -> dict[str, Any]:
    identity_roi = f"{clip.identity}_roi"
    roi_dir = data_root / "processed" / "Image" / identity_roi
    compatibility_dir = (
        data_root / "processed" / "roi_metadata" / identity_roi / clip.clip_id
    )
    metadata_dir = (
        data_root
        / "processed"
        / "roi_metadata_frontal2d_v3"
        / identity_roi
        / clip.clip_id
    )
    marker = metadata_dir / "_COMPLETE.json"
    if marker.exists() and not overwrite:
        return json.loads(marker.read_text(encoding="utf-8"))

    track = parse_track(clip.track_path)
    track_rows = track["frames"]
    requested_frames = min(clip.frame_count, len(track_rows))
    capture = cv2.VideoCapture(str(clip.source_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {clip.source_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    detected: list[np.ndarray | None] = []
    rotations: list[np.ndarray | None] = []
    decoded = 0
    while decoded < requested_frames:
        ok, frame = capture.read()
        if not ok:
            break
        points = _detect_target_face(
            detector,
            frame,
            track_rows[decoded],
            track_expansion,
        )
        detected.append(points)
        rotations.append(
            None if points is None else pose_estimator.estimate(points)
        )
        decoded += 1
    capture.release()
    if decoded == 0:
        raise RuntimeError(f"No video frames decoded for {clip.clip_id}")
    requested_frames = decoded

    landmarks, valid, max_missing_run = _interpolate_landmarks(detected)
    face_rotations, rotation_valid, max_rotation_missing = interpolate_rotations(
        rotations
    )
    legacy_lips_original: list[np.ndarray] = []
    boxes: list[np.ndarray] = []
    for points in landmarks:
        lips = points[list(MEDIAPIPE_LIP_IDXS_40), :2][permutation]
        legacy_lips_original.append(lips.astype(np.float32))
        boxes.append(
            _mouth_box(
                lips,
                width_scale=width_scale,
                height_scale=height_scale,
                minimum_size=minimum_mouth_size,
            )
        )
    box_array = _smooth_boxes(np.stack(boxes), radius=2)

    roi_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    compatibility_dir.mkdir(parents=True, exist_ok=True)
    geometries: list[np.ndarray] = []
    poses: list[np.ndarray] = []
    projections: list[np.ndarray] = []
    frontal_landmarks: list[np.ndarray] = []
    roi_landmarks: list[np.ndarray] = []
    affines: list[np.ndarray] = []
    reprojection_errors: list[float] = []
    teeth_scores: list[float] = []

    capture = cv2.VideoCapture(str(clip.source_path))
    for frame_index in range(requested_frames):
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(
                f"Second decode ended at {frame_index}/{requested_frames}"
            )
        affine = aspect_preserving_roi_affine(box_array[frame_index], roi_size)
        roi = cv2.warpAffine(
            frame,
            affine,
            (roi_size, roi_size),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        direct = _transform_xy(legacy_lips_original[frame_index], affine)
        media_lips_xyz = landmarks[frame_index][
            list(MEDIAPIPE_LIP_IDXS_40), :3
        ][permutation]
        canonical, projection = frontalize_lips_to_2d(
            media_lips_xyz,
            face_rotations[frame_index],
            affine,
            LEGACY_LEFT_CORNER,
            LEGACY_RIGHT_CORNER,
        )
        reconstructed = project_frontal2d_to_roi_numpy(canonical, projection)
        error = float(np.sqrt(np.mean((reconstructed - direct) ** 2)))
        teeth = _teeth_score(roi, direct)
        geometry = np.concatenate(
            [canonical.reshape(-1), np.asarray([teeth], dtype=np.float32)]
        ).astype(np.float32)
        pose = _estimate_pose6(
            landmarks[frame_index],
            (frame_height, frame_width),
        )
        stem = f"{clip.clip_id}_f{frame_index:06d}"
        if not cv2.imwrite(
            str(roi_dir / f"{stem}.jpg"),
            roi,
            [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
        ):
            raise RuntimeError(f"Could not write ROI for {stem}")
        geometries.append(geometry)
        poses.append(pose)
        projections.append(projection)
        frontal_landmarks.append(canonical)
        roi_landmarks.append(direct)
        affines.append(affine)
        reprojection_errors.append(error)
        teeth_scores.append(teeth)
    capture.release()

    arrays = {
        "geometry81.npy": np.stack(geometries).astype(np.float32),
        "pose6.npy": np.stack(poses).astype(np.float32),
        "mouth_projection63.npy": np.stack(projections).astype(np.float32),
        "lip_landmarks_frontal2d.npy": np.stack(frontal_landmarks).astype(
            np.float32
        ),
        "lip_landmarks_roi.npy": np.stack(roi_landmarks).astype(np.float32),
        "original_to_roi_affine.npy": np.stack(affines).astype(np.float32),
        "mouth_boxes_original.npy": box_array.astype(np.float32),
        "face_rotations.npy": face_rotations.astype(np.float32),
        "valid_frames.npy": valid.astype(np.uint8),
    }
    for filename, array in arrays.items():
        np.save(metadata_dir / filename, array)

    report: dict[str, Any] = {
        "clip_id": clip.clip_id,
        "identity": clip.identity,
        "status": "ok",
        "frame_count": requested_frames,
        "expected_frame_count": clip.frame_count,
        "frame_count_ratio": requested_frames / max(clip.frame_count, 1),
        "track_frame_count": len(track_rows),
        "source_fps": fps,
        "landmark_detection_ratio": float(valid.mean()),
        "rotation_detection_ratio": float(rotation_valid.mean()),
        "max_landmark_missing_run": int(max_missing_run),
        "max_rotation_missing_run": int(max_rotation_missing),
        "reprojection_rmse_mean_px": float(np.mean(reprojection_errors)),
        "reprojection_rmse_max_px": float(np.max(reprojection_errors)),
        "teeth_score_mean": float(np.mean(teeth_scores)),
        "teeth_score_min": float(np.min(teeth_scores)),
        "teeth_score_max": float(np.max(teeth_scores)),
        "roi_contract": "aspect_preserving_v3",
        "roi_size": int(roi_size),
        "track_metadata": {
            key: value for key, value in track.items() if key != "frames"
        },
    }
    _write_json(marker, report)
    _write_json(compatibility_dir / "_COMPLETE.json", report)
    return report


_WORKER_ROOT: Path | None = None
_WORKER_DETECTOR: FaceMeshDetector | None = None
_WORKER_POSE_ESTIMATOR: CanonicalFacePoseEstimator | None = None
_WORKER_PERMUTATION: np.ndarray | None = None
_WORKER_OPTIONS: dict[str, Any] | None = None


def _worker_init(
    data_root: str,
    model_path: str,
    permutation_path: str,
    options: dict[str, Any],
) -> None:
    global _WORKER_ROOT
    global _WORKER_DETECTOR
    global _WORKER_POSE_ESTIMATOR
    global _WORKER_PERMUTATION
    global _WORKER_OPTIONS
    cv2.setNumThreads(1)
    _WORKER_ROOT = Path(data_root)
    _WORKER_DETECTOR = FaceMeshDetector(Path(model_path))
    _WORKER_POSE_ESTIMATOR = CanonicalFacePoseEstimator(Path(model_path))
    _WORKER_PERMUTATION = np.load(permutation_path).astype(np.int32)
    _WORKER_OPTIONS = options


def _worker_process(clip: VoxClip) -> dict[str, Any]:
    assert _WORKER_ROOT is not None
    assert _WORKER_DETECTOR is not None
    assert _WORKER_POSE_ESTIMATOR is not None
    assert _WORKER_PERMUTATION is not None
    assert _WORKER_OPTIONS is not None
    try:
        return _process_clip(
            clip,
            _WORKER_ROOT,
            _WORKER_DETECTOR,
            _WORKER_POSE_ESTIMATOR,
            _WORKER_PERMUTATION,
            **_WORKER_OPTIONS,
        )
    except Exception as error:
        return {
            "clip_id": clip.clip_id,
            "identity": clip.identity,
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
        }


def preprocess_dataset(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    permutation_path: Path = DEFAULT_PERMUTATION,
    workers: int = 1,
    clip_ids: set[str] | None = None,
    max_clips: int = 0,
    overwrite: bool = False,
    roi_size: int = ROI_SIZE,
) -> dict[str, Any]:
    clips = load_available_clips(
        data_root,
        clip_ids=clip_ids,
        max_clips=max_clips,
    )
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    if not permutation_path.exists():
        raise FileNotFoundError(permutation_path)
    local_permutation = data_root / "metadata" / permutation_path.name
    local_permutation.parent.mkdir(parents=True, exist_ok=True)
    if not local_permutation.exists():
        shutil.copy2(permutation_path, local_permutation)
    options = {
        "roi_size": int(roi_size),
        "track_expansion": 1.2,
        "width_scale": 1.55,
        "height_scale": 1.65,
        "minimum_mouth_size": 48.0,
        "jpeg_quality": 95,
        "overwrite": bool(overwrite),
    }
    reports: list[dict[str, Any]] = []
    workers = max(1, int(workers))
    if workers == 1:
        _worker_init(
            str(data_root),
            str(model_path),
            str(local_permutation),
            options,
        )
        for index, clip in enumerate(clips, start=1):
            report = _worker_process(clip)
            reports.append(report)
            print(
                f"[{index}/{len(clips)}] {clip.clip_id}: "
                f"{report['status']}",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_worker_init,
            initargs=(
                str(data_root),
                str(model_path),
                str(local_permutation),
                options,
            ),
        ) as executor:
            futures = {
                executor.submit(_worker_process, clip): clip for clip in clips
            }
            for index, future in enumerate(
                concurrent.futures.as_completed(futures),
                start=1,
            ):
                clip = futures[future]
                try:
                    report = future.result()
                except Exception as error:
                    report = {
                        "clip_id": clip.clip_id,
                        "identity": clip.identity,
                        "status": "error",
                        "error": f"{type(error).__name__}: {error}",
                    }
                reports.append(report)
                print(
                    f"[{index}/{len(clips)}] {clip.clip_id}: "
                    f"{report['status']}",
                    flush=True,
                )
    summary = {
        "clips": len(clips),
        "ok": sum(report["status"] == "ok" for report in reports),
        "errors": sum(report["status"] != "ok" for report in reports),
    }
    _write_json(data_root / "metadata" / "preprocess_summary.json", summary)
    error_rows = [report for report in reports if report["status"] != "ok"]
    _write_jsonl(data_root / "metadata" / "preprocess_errors.jsonl", error_rows)
    return summary


def _extract_audio_clip(
    clip: VoxClip,
    data_root: Path,
    overwrite: bool,
) -> dict[str, Any]:
    speaker_dir = (
        data_root / "audio_16k" / f"{clip.identity.upper()}_16khz"
    )
    output = speaker_dir / f"{clip.clip_id}.wav"
    if output.exists() and output.stat().st_size > 44 and not overwrite:
        return {"clip_id": clip.clip_id, "status": "skipped"}
    speaker_dir.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pending.wav")
    marker = (
        data_root
        / "processed"
        / "roi_metadata_frontal2d_v3"
        / f"{clip.identity}_roi"
        / clip.clip_id
        / "_COMPLETE.json"
    )
    audio_frame_count = clip.frame_count
    if marker.exists():
        payload = json.loads(marker.read_text(encoding="utf-8"))
        audio_frame_count = int(payload.get("frame_count", audio_frame_count))
    duration = audio_frame_count / 25.0
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(clip.source_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-t",
        f"{duration:.6f}",
        "-c:a",
        "pcm_s16le",
        str(temporary),
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not temporary.exists():
        temporary.unlink(missing_ok=True)
        return {
            "clip_id": clip.clip_id,
            "status": "error",
            "error": result.stdout[-1000:],
        }
    temporary.replace(output)
    return {"clip_id": clip.clip_id, "status": "ok"}


def extract_audio(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    workers: int = 4,
    clip_ids: set[str] | None = None,
    max_clips: int = 0,
    overwrite: bool = False,
) -> dict[str, Any]:
    clips = load_available_clips(
        data_root,
        clip_ids=clip_ids,
        max_clips=max_clips,
    )
    reports: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, int(workers))
    ) as executor:
        futures = {
            executor.submit(_extract_audio_clip, clip, data_root, overwrite): clip
            for clip in clips
        }
        for index, future in enumerate(
            concurrent.futures.as_completed(futures),
            start=1,
        ):
            report = future.result()
            reports.append(report)
            if index % 50 == 0 or report["status"] == "error":
                print(
                    f"[{index}/{len(clips)}] audio {report['clip_id']}: "
                    f"{report['status']}",
                    flush=True,
                )
    summary = {
        "clips": len(clips),
        "ok": sum(report["status"] == "ok" for report in reports),
        "skipped": sum(report["status"] == "skipped" for report in reports),
        "errors": sum(report["status"] == "error" for report in reports),
    }
    _write_json(data_root / "metadata" / "audio_summary.json", summary)
    _write_jsonl(
        data_root / "metadata" / "audio_errors.jsonl",
        [report for report in reports if report["status"] == "error"],
    )
    return summary


def extract_wav2vec_features(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    device: str = "auto",
    batch_size: int = 8,
    local_files_only: bool = False,
    overwrite: bool = False,
    clip_ids: set[str] | None = None,
    max_clips: int = 0,
) -> dict[str, Any]:
    import soundfile as sf
    import torch
    from transformers import Wav2Vec2Model, Wav2Vec2Processor

    if device == "auto":
        torch_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    processor = Wav2Vec2Processor.from_pretrained(
        "facebook/wav2vec2-base",
        local_files_only=local_files_only,
    )
    model = Wav2Vec2Model.from_pretrained(
        "facebook/wav2vec2-base",
        local_files_only=local_files_only,
    )
    model.to(torch_device).eval()
    clips = load_available_clips(
        data_root,
        clip_ids=clip_ids,
        max_clips=max_clips,
    )
    pending: list[tuple[VoxClip, Path, Path]] = []
    skipped = 0
    for clip in clips:
        wav_path = (
            data_root
            / "audio_16k"
            / f"{clip.identity.upper()}_16khz"
            / f"{clip.clip_id}.wav"
        )
        output = (
            data_root
            / "processed"
            / "features_layer6"
            / f"{clip.identity.upper()}_16khz"
            / f"{clip.clip_id}_c.npy"
        )
        if output.exists() and not overwrite:
            try:
                shape = np.load(output, mmap_mode="r").shape
            except Exception:
                shape = ()
            if len(shape) == 2 and shape[1] == 768 and shape[0] > 0:
                skipped += 1
                continue
        pending.append((clip, wav_path, output))

    ok = 0
    errors: list[dict[str, Any]] = []
    batch_size = max(1, int(batch_size))
    for start in range(0, len(pending), batch_size):
        group = pending[start : start + batch_size]
        waveforms: list[np.ndarray] = []
        valid_group: list[tuple[VoxClip, Path]] = []
        for clip, wav_path, output in group:
            try:
                speech, sample_rate = sf.read(wav_path, dtype="float32")
                if sample_rate != 16000:
                    raise ValueError(f"sample_rate={sample_rate}")
                if speech.ndim == 2:
                    speech = speech.mean(axis=1)
                if len(speech) < 400:
                    raise ValueError("audio_too_short")
                waveforms.append(np.asarray(speech, dtype=np.float32))
                valid_group.append((clip, output))
            except Exception as error:
                errors.append(
                    {
                        "clip_id": clip.clip_id,
                        "status": "error",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
        if not waveforms:
            continue
        inputs = processor(
            waveforms,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        lengths = torch.as_tensor(
            [len(waveform) for waveform in waveforms],
            dtype=torch.long,
        )
        with torch.inference_mode():
            outputs = model(
                inputs.input_values.to(torch_device),
                attention_mask=inputs.get("attention_mask", None).to(
                    torch_device
                )
                if inputs.get("attention_mask", None) is not None
                else None,
                output_hidden_states=True,
                return_dict=True,
            )
            features = outputs.hidden_states[6].float().cpu().numpy()
        feature_lengths = model._get_feat_extract_output_lengths(lengths)
        for index, ((clip, output), length) in enumerate(
            zip(valid_group, feature_lengths.tolist())
        ):
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(".pending.npy")
            with temporary.open("wb") as handle:
                np.save(handle, features[index, : int(length)].astype(np.float32))
            temporary.replace(output)
            ok += 1
        completed = min(start + len(group), len(pending))
        print(
            f"[{completed}/{len(pending)}] wav2vec layer6 "
            f"device={torch_device}",
            flush=True,
        )
        del inputs, outputs, features
    summary = {
        "clips": len(clips),
        "ok": ok,
        "skipped": skipped,
        "errors": len(errors),
        "device": str(torch_device),
        "batch_size": batch_size,
    }
    _write_json(data_root / "metadata" / "wav2vec_summary.json", summary)
    _write_jsonl(data_root / "metadata" / "wav2vec_errors.jsonl", errors)
    return summary


def validate_dataset(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    minimum_detection_ratio: float = 0.98,
    maximum_missing_run: int = 5,
    maximum_reprojection_rmse: float = 0.5,
    minimum_frame_count_ratio: float = 0.9,
    require_audio_features: bool = False,
) -> dict[str, Any]:
    clips = load_available_clips(data_root)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for clip in clips:
        metadata_dir = (
            data_root
            / "processed"
            / "roi_metadata_frontal2d_v3"
            / f"{clip.identity}_roi"
            / clip.clip_id
        )
        marker = metadata_dir / "_COMPLETE.json"
        reasons: list[str] = []
        report: dict[str, Any] = {}
        if not marker.exists():
            reasons.append("missing_preprocess")
        else:
            report = json.loads(marker.read_text(encoding="utf-8"))
            if report.get("status") != "ok":
                reasons.append("preprocess_error")
            if float(report.get("landmark_detection_ratio", 0.0)) < float(
                minimum_detection_ratio
            ):
                reasons.append("low_detection_ratio")
            if int(report.get("max_landmark_missing_run", 999999)) > int(
                maximum_missing_run
            ):
                reasons.append("long_missing_run")
            if float(report.get("reprojection_rmse_max_px", math.inf)) > float(
                maximum_reprojection_rmse
            ):
                reasons.append("reprojection_error")
            if float(report.get("frame_count_ratio", 1.0)) < float(
                minimum_frame_count_ratio
            ):
                reasons.append("short_video")
        audio_path = (
            data_root
            / "audio_16k"
            / f"{clip.identity.upper()}_16khz"
            / f"{clip.clip_id}.wav"
        )
        if not audio_path.exists():
            reasons.append("missing_audio")
        feature_path = (
            data_root
            / "processed"
            / "features_layer6"
            / f"{clip.identity.upper()}_16khz"
            / f"{clip.clip_id}_c.npy"
        )
        if require_audio_features and not feature_path.exists():
            reasons.append("missing_audio_feature")
        elif require_audio_features and marker.exists() and feature_path.exists():
            feature_shape = np.load(feature_path, mmap_mode="r").shape
            frame_count = int(report.get("frame_count", 0))
            if (
                len(feature_shape) != 2
                or feature_shape[1] != 768
                or abs(int(feature_shape[0]) - 2 * frame_count) > 3
            ):
                reasons.append("audio_video_length_mismatch")
        row = dict(clip.source_row)
        row["qa_reasons"] = reasons
        row["qa_report"] = report
        if reasons:
            rejected.append(row)
        else:
            accepted.append(row)
    _write_jsonl(data_root / "metadata" / "qa_accepted.jsonl", accepted)
    _write_jsonl(data_root / "metadata" / "qa_rejected.jsonl", rejected)
    summary = {
        "clips": len(clips),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "acceptance_ratio": len(accepted) / max(len(clips), 1),
        "require_audio_features": bool(require_audio_features),
    }
    _write_json(data_root / "metadata" / "qa_summary.json", summary)
    return summary


def build_identity_split(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    seed: int = 42,
    val_fraction: float = 0.05,
    test_fraction: float = 0.05,
) -> dict[str, Any]:
    accepted_path = data_root / "metadata" / "qa_accepted.jsonl"
    rows = _read_jsonl(accepted_path)
    identities = sorted({row["identity"] for row in rows})
    rng = random.Random(seed)
    rng.shuffle(identities)
    val_count = max(1, int(round(len(identities) * val_fraction)))
    test_count = max(1, int(round(len(identities) * test_fraction)))
    val_ids = set(identities[:val_count])
    test_ids = set(identities[val_count : val_count + test_count])
    train_ids = set(identities) - val_ids - test_ids
    split = {
        "train": sorted(
            row["clip_id"] for row in rows if row["identity"] in train_ids
        ),
        "val": sorted(
            row["clip_id"] for row in rows if row["identity"] in val_ids
        ),
        "test": sorted(
            row["clip_id"] for row in rows if row["identity"] in test_ids
        ),
        "metadata": {
            "seed": seed,
            "train_identities": len(train_ids),
            "val_identities": len(val_ids),
            "test_identities": len(test_ids),
        },
    }
    output = data_root / "splits" / "voxceleb2_identity_split_v1.json"
    _write_json(output, split)
    return {
        "output": str(output),
        "train_clips": len(split["train"]),
        "val_clips": len(split["val"]),
        "test_clips": len(split["test"]),
        **split["metadata"],
    }
