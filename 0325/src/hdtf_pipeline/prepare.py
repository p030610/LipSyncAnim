from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .metadata import HDTFClip, load_manifest


MEDIAPIPE_LIP_IDXS_40 = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 308, 324, 318, 402, 317, 14, 87, 178, 88,
    95, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    415, 310, 311, 312, 13, 82, 81, 80, 191, 78,
)
MP_LEFT_CORNER_POS = MEDIAPIPE_LIP_IDXS_40.index(61)
MP_RIGHT_CORNER_POS = MEDIAPIPE_LIP_IDXS_40.index(291)
LEGACY_LEFT_CORNER = 7
LEGACY_RIGHT_CORNER = 25


@dataclass(frozen=True)
class ProcessResult:
    clip_id: str
    identity: str
    category: str
    status: str
    frame_count: int
    detected_frames: int
    detection_ratio: float
    max_missing_run: int
    source_fps: float
    output_fps: float
    message: str = ""


def _run(command: list[str]) -> None:
    print(" ".join(f'"{token}"' if " " in token else token for token in command))
    subprocess.run(command, check=True)


def select_clips(
    clips: Iterable[HDTFClip],
    categories: set[str] | None = None,
    identities: set[str] | None = None,
    max_clips: int = 0,
) -> list[HDTFClip]:
    selected = [
        clip
        for clip in clips
        if (not categories or clip.category.upper() in categories)
        and (not identities or clip.identity in identities or clip.clip_id in identities)
    ]
    return selected[:max_clips] if max_clips > 0 else selected


def _yt_dlp_command() -> list[str]:
    executable = shutil.which("yt-dlp")
    if executable:
        return [executable]
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    raise RuntimeError(
        "yt-dlp is required for HDTF acquisition. Install it with "
        "`python -m pip install -U yt-dlp`."
    )


def download_sources(
    clips: Iterable[HDTFClip],
    data_root: str | Path,
    max_height: int = 1080,
    overwrite: bool = False,
) -> None:
    data_root = Path(data_root)
    output_root = data_root / "raw" / "sources"
    qa_path = data_root / "metadata" / "download_qa.jsonl"
    output_root.mkdir(parents=True, exist_ok=True)
    by_source = {clip.source_id: clip for clip in clips}
    command_prefix = _yt_dlp_command()
    javascript_args = (
        ["--js-runtimes", f"node:{shutil.which('node')}"]
        if shutil.which("node")
        else []
    )
    previous_results: dict[str, dict] = {}
    if qa_path.exists():
        for line in qa_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                previous_results[str(row["source_id"])] = row

    def save_result(row: dict) -> None:
        previous_results[str(row["source_id"])] = row
        _write_jsonl(
            qa_path,
            (previous_results[key] for key in sorted(previous_results)),
        )

    for source_id, clip in sorted(by_source.items()):
        existing = [
            path
            for path in output_root.glob(f"{source_id}.*")
            if path.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}
            and path.stem == source_id
        ]
        if existing and not overwrite:
            print(f"skip existing source: {existing[0]}")
            save_result(
                {
                    "source_id": source_id,
                    "category": clip.category,
                    "status": "existing",
                    "path": str(existing[0]),
                    "size_bytes": existing[0].stat().st_size,
                    "message": "",
                }
            )
            continue
        output_template = output_root / f"{source_id}.%(ext)s"
        video_format = (
            f"bestvideo[height<={int(max_height)}]+bestaudio/"
            f"best[height<={int(max_height)}]"
        )
        try:
            _run(
                command_prefix
                + javascript_args
                + [
                    "--no-playlist",
                    "--continue",
                    "--retries",
                    "5",
                    "--fragment-retries",
                    "5",
                    "--concurrent-fragments",
                    "4",
                    "--format",
                    video_format,
                    "--merge-output-format",
                    "mp4",
                    "--remux-video",
                    "mp4",
                    "--output",
                    str(output_template),
                    clip.url,
                ]
            )
            downloaded = _find_source(data_root, source_id)
            save_result(
                {
                    "source_id": source_id,
                    "category": clip.category,
                    "status": "downloaded",
                    "path": str(downloaded),
                    "size_bytes": downloaded.stat().st_size,
                    "message": "",
                }
            )
        except Exception as error:
            print(f"download failed {source_id}: {error}")
            save_result(
                {
                    "source_id": source_id,
                    "category": clip.category,
                    "status": "failed",
                    "path": "",
                    "size_bytes": 0,
                    "message": str(error),
                }
            )


def _find_source(data_root: Path, source_id: str) -> Path:
    candidates = [
        path
        for path in (data_root / "raw" / "sources").glob(f"{source_id}.*")
        if path.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}
        and path.stem == source_id
    ]
    if not candidates:
        raise FileNotFoundError(f"Downloaded HDTF source is missing: {source_id}")
    return sorted(candidates)[0]


def normalize_clips(
    clips: Iterable[HDTFClip],
    data_root: str | Path,
    fps: float = 25.0,
    crf: int = 18,
    preset: str = "slow",
    video_encoder: str = "libx264",
    overwrite: bool = False,
) -> None:
    root = Path(data_root)
    clip_root = root / "clips_cfr25"
    audio_root = root / "raw" / "audio"
    clip_root.mkdir(parents=True, exist_ok=True)
    if video_encoder == "libx264":
        video_encode_args = [
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
        ]
    elif video_encoder == "h264_nvenc":
        video_encode_args = [
            "-c:v",
            "h264_nvenc",
            "-preset",
            preset,
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            str(crf),
            "-b:v",
            "0",
        ]
    else:
        raise ValueError(f"Unsupported video encoder: {video_encoder}")

    for clip in clips:
        clip_path = clip_root / f"{clip.clip_id}.mp4"
        speaker_audio_root = audio_root / f"{clip.identity}_16khz"
        audio_path = speaker_audio_root / f"{clip.clip_id}.wav"
        speaker_audio_root.mkdir(parents=True, exist_ok=True)
        duration = clip.duration_seconds
        if overwrite or not clip_path.exists():
            try:
                source = _find_source(root, clip.source_id)
            except FileNotFoundError as error:
                print(f"normalize skipped {clip.clip_id}: {error}")
                continue
            temporary = clip_path.with_name(f"{clip_path.stem}.tmp.mp4")
            _run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "warning",
                    "-y",
                    "-ss",
                    f"{clip.start_seconds:.3f}",
                    "-i",
                    str(source),
                    "-t",
                    f"{duration:.3f}",
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-vf",
                    f"fps={fps:g}",
                    *video_encode_args,
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-ac",
                    "1",
                    "-movflags",
                    "+faststart",
                    str(temporary),
                ]
            )
            temporary.replace(clip_path)
        if overwrite or not audio_path.exists():
            _run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "warning",
                    "-y",
                    "-i",
                    str(clip_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(audio_path),
                ]
            )


def _download_face_landmarker_model(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    )
    print(f"downloading MediaPipe Face Landmarker: {url}")
    urllib.request.urlretrieve(url, path)
    return path


class FaceMeshDetector:
    def __init__(self, model_path: Path):
        import mediapipe as mp

        self.mp = mp
        self.mesh = None
        self.landmarker = None
        self.vision = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core import base_options

            model_path = _download_face_landmarker_model(model_path)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(options)
            self.vision = vision

    def close(self) -> None:
        if self.mesh is not None:
            self.mesh.close()
        if self.landmarker is not None:
            self.landmarker.close()

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.mesh is not None:
            result = self.mesh.process(rgb)
            if not result.multi_face_landmarks:
                return None
            landmarks = result.multi_face_landmarks[0].landmark
        else:
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            result = self.landmarker.detect(image)
            if not result.face_landmarks:
                return None
            landmarks = result.face_landmarks[0]
        points = np.empty((len(landmarks), 3), dtype=np.float32)
        for index, landmark in enumerate(landmarks):
            points[index] = (
                float(landmark.x * width),
                float(landmark.y * height),
                float(landmark.z * width),
            )
        return points

    def __enter__(self) -> "FaceMeshDetector":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def canonical_align(
    points: np.ndarray,
    left_corner: int,
    right_corner: int,
) -> np.ndarray:
    canonical, _ = canonical_align_with_transform(
        points,
        left_corner,
        right_corner,
    )
    return canonical


def canonical_align_with_transform(
    points: np.ndarray,
    left_corner: int,
    right_corner: int,
) -> tuple[np.ndarray, np.ndarray]:
    points = points.astype(np.float32).reshape(-1, 2)
    center = 0.5 * (points[left_corner] + points[right_corner])
    delta = points[right_corner] - points[left_corner]
    angle = math.atan2(float(delta[1]), float(delta[0]))
    cosine, sine = math.cos(-angle), math.sin(-angle)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float32)
    width = max(float(np.linalg.norm(delta)), 1e-6)
    canonical = ((points - center) @ rotation.T) / width
    transform5 = np.asarray(
        [
            float(center[0]),
            float(center[1]),
            width,
            math.sin(angle),
            math.cos(angle),
        ],
        dtype=np.float32,
    )
    return canonical, transform5


def compute_legacy_permutation(
    legacy_template: np.ndarray,
    mediapipe_lips: np.ndarray,
) -> np.ndarray:
    legacy = canonical_align(
        legacy_template.reshape(40, 2),
        LEGACY_LEFT_CORNER,
        LEGACY_RIGHT_CORNER,
    )
    media = canonical_align(
        mediapipe_lips.reshape(40, 2),
        MP_LEFT_CORNER_POS,
        MP_RIGHT_CORNER_POS,
    )
    cost = np.linalg.norm(legacy[:, None, :] - media[None, :, :], axis=2)
    rows, columns = linear_sum_assignment(cost)
    permutation = np.empty(40, dtype=np.int32)
    permutation[rows] = columns
    if len(set(permutation.tolist())) != 40:
        raise RuntimeError("MediaPipe to legacy lip permutation is not one-to-one")
    return permutation


def _interpolate_landmarks(
    detected: list[np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray, int]:
    valid = np.asarray([points is not None for points in detected], dtype=bool)
    if not valid.any():
        raise RuntimeError("MediaPipe did not detect a face in any frame")
    template = next(points for points in detected if points is not None)
    stacked = np.full((len(detected), *template.shape), np.nan, dtype=np.float32)
    for index, points in enumerate(detected):
        if points is not None:
            stacked[index] = points
    frame_axis = np.arange(len(detected), dtype=np.float32)
    valid_indices = np.flatnonzero(valid)
    flat = stacked.reshape(len(detected), -1)
    for column in range(flat.shape[1]):
        flat[:, column] = np.interp(
            frame_axis,
            valid_indices.astype(np.float32),
            flat[valid, column],
        )

    max_run = 0
    run = 0
    for is_valid in valid:
        if is_valid:
            max_run = max(max_run, run)
            run = 0
        else:
            run += 1
    max_run = max(max_run, run)
    return stacked, valid, max_run


def _stable_face_square(
    landmarks: np.ndarray,
    valid: np.ndarray,
    crop_ratio: float,
) -> tuple[float, float, float]:
    face_points = landmarks[valid, :468, :2]
    frame_min = face_points.min(axis=1)
    frame_max = face_points.max(axis=1)
    minimum = np.quantile(frame_min, 0.02, axis=0)
    maximum = np.quantile(frame_max, 0.98, axis=0)
    center = 0.5 * (minimum + maximum)
    side = max(float(maximum[0] - minimum[0]), float(maximum[1] - minimum[1]))
    side *= max(1.0, float(crop_ratio))
    return float(center[0] - side / 2), float(center[1] - side / 2), side


def _face_affine(
    box: tuple[float, float, float],
    output_size: int,
) -> np.ndarray:
    x1, y1, side = box
    scale = float(output_size) / max(side, 1.0)
    return np.asarray(
        [[scale, 0.0, -x1 * scale], [0.0, scale, -y1 * scale]],
        dtype=np.float32,
    )


def _warp_face(
    frame: np.ndarray,
    box: tuple[float, float, float],
    output_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = _face_affine(box, output_size)
    image = cv2.warpAffine(
        frame,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return image, matrix


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    output = points.copy()
    output[:, :2] = points[:, :2] @ matrix[:, :2].T + matrix[:, 2]
    return output


def _mouth_rectangle(
    lip_points: np.ndarray,
    image_size: int,
    width_scale: float,
    height_scale: float,
    minimum_size: int,
) -> tuple[int, int, int, int]:
    minimum = lip_points.min(axis=0)
    maximum = lip_points.max(axis=0)
    center = 0.5 * (minimum + maximum)
    width = float(maximum[0] - minimum[0])
    height = float(maximum[1] - minimum[1])
    crop_width = min(
        int(math.ceil(max(width * width_scale, minimum_size))),
        image_size,
    )
    crop_height = min(
        int(math.ceil(max(height * height_scale, minimum_size))),
        image_size,
    )
    x1 = int(round(float(center[0]) - crop_width / 2))
    y1 = int(round(float(center[1]) - crop_height / 2))
    x1 = min(max(x1, 0), image_size - crop_width)
    y1 = min(max(y1, 0), image_size - crop_height)
    return x1, y1, crop_width, crop_height


def _estimate_pose6(points: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape
    indices = (1, 152, 33, 263, 61, 291)
    if points.shape[0] <= max(indices):
        return np.asarray([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    image_points = points[list(indices), :2].astype(np.float64)
    model_points = np.asarray(
        [
            (0.0, 0.0, 0.0),
            (0.0, -63.6, -12.5),
            (-43.3, 32.7, -26.0),
            (43.3, 32.7, -26.0),
            (-28.9, -28.9, -24.1),
            (28.9, -28.9, -24.1),
        ],
        dtype=np.float64,
    )
    camera = np.asarray(
        [[width, 0.0, width / 2], [0.0, width, height / 2], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ok, rotation_vector, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera,
        np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return np.asarray([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    rotation, _ = cv2.Rodrigues(rotation_vector)
    angles = cv2.RQDecomp3x3(rotation)[0]
    pitch, yaw, roll = [math.radians(float(value)) for value in angles]
    # This generic 3D template faces the opposite camera-z convention used by
    # OpenCV. Recenter pitch so a frontal face is represented around zero.
    pitch = (pitch + math.pi + math.pi) % (2.0 * math.pi) - math.pi
    return np.asarray(
        [
            math.sin(yaw), math.cos(yaw),
            math.sin(pitch), math.cos(pitch),
            math.sin(roll), math.cos(roll),
        ],
        dtype=np.float32,
    )


_TEETH_DETECTOR = None


def _teeth_score(image: np.ndarray, legacy_lips: np.ndarray) -> float:
    global _TEETH_DETECTOR
    if _TEETH_DETECTOR is None:
        from multimodal_embedding.image_embedding.calculate_teeth_score import (
            TeethDetector,
        )

        _TEETH_DETECTOR = TeethDetector()
    return float(_TEETH_DETECTOR.get_robust_teeth_score(image, legacy_lips))


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def preprocess_clip(
    clip: HDTFClip,
    clip_path: Path,
    data_root: Path,
    detector: FaceMeshDetector,
    legacy_permutation: np.ndarray | None,
    legacy_template: np.ndarray,
    face_size: int = 512,
    roi_size: int = 192,
    mouth_width_scale: float = 1.5,
    mouth_height_scale: float = 1.5,
    mouth_minimum_size: int = 64,
    jpeg_quality: int = 95,
    overwrite: bool = False,
) -> tuple[ProcessResult, np.ndarray]:
    processed = data_root / "processed"
    roi_dir = processed / "Image" / f"{clip.identity}_roi"
    geometry_dir = (
        processed
        / "frontalized_facial81_with_only_trainsets"
        / clip.clip_id
    )
    pose_dir = processed / "pose" / clip.clip_id
    face_dir = processed / "facial" / clip.clip_id
    metadata_dir = processed / "roi_metadata" / f"{clip.identity}_roi" / clip.clip_id
    marker = metadata_dir / "_COMPLETE.json"
    landmarks_path = metadata_dir / "lip_landmarks_roi.npy"
    alignment_path = metadata_dir / "mouth_alignment5.npy"
    if (
        marker.exists()
        and landmarks_path.exists()
        and alignment_path.exists()
        and not overwrite
    ):
        previous = json.loads(marker.read_text(encoding="utf-8"))
        result = ProcessResult(**previous)
        if legacy_permutation is None:
            raise RuntimeError("A saved legacy permutation is required when skipping clips")
        return result, legacy_permutation

    capture = cv2.VideoCapture(str(clip_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open normalized HDTF clip: {clip_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    detected: list[np.ndarray | None] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        detected.append(detector.detect(frame))
    capture.release()
    if not detected:
        raise RuntimeError(f"No decoded frames in {clip_path}")

    landmarks, valid, max_missing_run = _interpolate_landmarks(detected)
    detection_ratio = float(valid.mean())
    first_valid = landmarks[np.flatnonzero(valid)[0]]
    media_lips = first_valid[list(MEDIAPIPE_LIP_IDXS_40), :2]
    if legacy_permutation is None:
        legacy_permutation = compute_legacy_permutation(legacy_template, media_lips)
    face_box = _stable_face_square(landmarks, valid, clip.crop_ratio)

    for directory in (roi_dir, geometry_dir, pose_dir, face_dir, metadata_dir):
        directory.mkdir(parents=True, exist_ok=True)
    boxes: list[tuple[int, int, int, int]] = []
    roi_landmarks: list[np.ndarray] = []
    mouth_alignments: list[np.ndarray] = []
    meta_rows: list[dict[str, object]] = []

    capture = cv2.VideoCapture(str(clip_path))
    frame_idx = 0
    while frame_idx < len(landmarks):
        ok, frame = capture.read()
        if not ok:
            break
        points = landmarks[frame_idx]
        face, affine = _warp_face(frame, face_box, face_size)
        face_points = _transform_points(points, affine)
        media_lips_face = face_points[list(MEDIAPIPE_LIP_IDXS_40), :2]
        legacy_lips_face = media_lips_face[legacy_permutation]
        x, y, width, height = _mouth_rectangle(
            legacy_lips_face,
            face_size,
            mouth_width_scale,
            mouth_height_scale,
            mouth_minimum_size,
        )
        roi = face[y : y + height, x : x + width]
        roi = cv2.resize(roi, (roi_size, roi_size), interpolation=cv2.INTER_LANCZOS4)
        roi_points = legacy_lips_face.copy()
        roi_points[:, 0] = (roi_points[:, 0] - x) * roi_size / width
        roi_points[:, 1] = (roi_points[:, 1] - y) * roi_size / height
        canonical, mouth_alignment = canonical_align_with_transform(
            roi_points,
            LEGACY_LEFT_CORNER,
            LEGACY_RIGHT_CORNER,
        )
        teeth = _teeth_score(roi, roi_points)
        geometry81 = np.concatenate(
            [canonical.reshape(-1), np.asarray([teeth], dtype=np.float32)]
        ).astype(np.float32)
        pose6 = _estimate_pose6(points, (frame_height, frame_width))

        roi_name = f"{clip.clip_id}_f{frame_idx:06d}.jpg"
        array_name = f"{clip.clip_id}_f{frame_idx:06d}_mask.npy"
        face_name = f"{clip.clip_id}_f{frame_idx:06d}.jpg"
        cv2.imwrite(
            str(roi_dir / roi_name),
            roi,
            [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
        )
        cv2.imwrite(
            str(face_dir / face_name),
            face,
            [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
        )
        np.save(geometry_dir / array_name, geometry81)
        np.save(pose_dir / array_name, pose6)
        boxes.append((x, y, width, height))
        roi_landmarks.append(roi_points.astype(np.float32))
        mouth_alignments.append(mouth_alignment)
        meta_rows.append(
            {
                "frame_idx": frame_idx,
                "filename": face_name,
                "ok": 1,
                "detected": int(valid[frame_idx]),
            }
        )
        frame_idx += 1
    capture.release()
    if frame_idx != len(landmarks):
        raise RuntimeError(
            f"Second decode pass ended early for {clip.clip_id}: "
            f"{frame_idx}/{len(landmarks)}"
        )

    np.save(metadata_dir / "lip_rois.npy", np.asarray(boxes, dtype=np.int32))
    np.save(landmarks_path, np.asarray(roi_landmarks, dtype=np.float32))
    np.save(alignment_path, np.asarray(mouth_alignments, dtype=np.float32))
    with (metadata_dir / "meta.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["frame_idx", "filename", "ok", "detected"],
        )
        writer.writeheader()
        writer.writerows(meta_rows)
    result = ProcessResult(
        clip_id=clip.clip_id,
        identity=clip.identity,
        category=clip.category,
        status="ok",
        frame_count=len(landmarks),
        detected_frames=int(valid.sum()),
        detection_ratio=detection_ratio,
        max_missing_run=max_missing_run,
        source_fps=source_fps,
        output_fps=25.0,
    )
    marker.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return result, legacy_permutation


_WORKER_DATA_ROOT: Path | None = None
_WORKER_DETECTOR: FaceMeshDetector | None = None
_WORKER_PERMUTATION: np.ndarray | None = None
_WORKER_TEMPLATE: np.ndarray | None = None


def _failed_process_result(clip: HDTFClip, error: Exception) -> ProcessResult:
    return ProcessResult(
        clip_id=clip.clip_id,
        identity=clip.identity,
        category=clip.category,
        status="failed",
        frame_count=0,
        detected_frames=0,
        detection_ratio=0.0,
        max_missing_run=0,
        source_fps=0.0,
        output_fps=25.0,
        message=str(error),
    )


def _preprocess_worker_init(
    data_root: str,
    landmarker_path: str,
    permutation: np.ndarray,
    template: np.ndarray,
) -> None:
    global _WORKER_DATA_ROOT
    global _WORKER_DETECTOR
    global _WORKER_PERMUTATION
    global _WORKER_TEMPLATE
    _WORKER_DATA_ROOT = Path(data_root)
    _WORKER_DETECTOR = FaceMeshDetector(Path(landmarker_path))
    _WORKER_PERMUTATION = permutation.astype(np.int32)
    _WORKER_TEMPLATE = template.astype(np.float32)


def _preprocess_clip_worker(
    clip: HDTFClip,
    overwrite: bool,
) -> ProcessResult:
    if (
        _WORKER_DATA_ROOT is None
        or _WORKER_DETECTOR is None
        or _WORKER_PERMUTATION is None
        or _WORKER_TEMPLATE is None
    ):
        raise RuntimeError("HDTF preprocessing worker was not initialized")
    clip_path = _WORKER_DATA_ROOT / "clips_cfr25" / f"{clip.clip_id}.mp4"
    try:
        result, _ = preprocess_clip(
            clip,
            clip_path,
            _WORKER_DATA_ROOT,
            _WORKER_DETECTOR,
            _WORKER_PERMUTATION,
            _WORKER_TEMPLATE,
            overwrite=overwrite,
        )
        return result
    except Exception as error:
        return _failed_process_result(clip, error)


def preprocess_clips(
    clips: Iterable[HDTFClip],
    data_root: str | Path,
    legacy_template_path: str | Path,
    model_path: str | Path | None = None,
    overwrite: bool = False,
    workers: int = 1,
) -> list[ProcessResult]:
    root = Path(data_root)
    selected_clips = list(clips)
    clip_list = list(selected_clips)
    worker_count = max(1, int(workers))
    qa_path = root / "metadata" / "preprocess_qa.jsonl"
    merged_results: dict[str, ProcessResult] = {}
    if qa_path.exists():
        for line in qa_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                previous = ProcessResult(**json.loads(line))
                merged_results[previous.clip_id] = previous
    template = np.load(Path(legacy_template_path)).astype(np.float32).reshape(-1)
    if template.size < 80:
        raise ValueError(f"Legacy lip template must contain at least 80 values")
    template = template[:80].reshape(40, 2)
    permutation_path = root / "metadata" / "mediapipe_to_legacy40_permutation.npy"
    permutation = (
        np.load(permutation_path).astype(np.int32)
        if permutation_path.exists()
        else None
    )
    landmarker_path = (
        Path(model_path)
        if model_path
        else root / "models" / "face_landmarker.task"
    )
    results_by_clip: dict[str, ProcessResult] = {}

    def record_result(result: ProcessResult) -> None:
        results_by_clip[result.clip_id] = result
        merged_results[result.clip_id] = result
        _write_jsonl(
            qa_path,
            (
                asdict(merged_results[clip_id])
                for clip_id in sorted(merged_results)
            ),
        )
        if result.status != "ok":
            print(f"failed {result.clip_id}: {result.message}")
        else:
            print(
                f"processed {result.clip_id}: "
                f"{result.frame_count} frames, "
                f"detection={result.detection_ratio:.4f}"
            )

    if worker_count > 1 and permutation is None and clip_list:
        seed_clip = clip_list.pop(0)
        seed_path = root / "clips_cfr25" / f"{seed_clip.clip_id}.mp4"
        with FaceMeshDetector(landmarker_path) as detector:
            try:
                result, permutation = preprocess_clip(
                    seed_clip,
                    seed_path,
                    root,
                    detector,
                    permutation,
                    template,
                    overwrite=overwrite,
                )
            except Exception as error:
                result = _failed_process_result(seed_clip, error)
        record_result(result)
        if permutation is not None:
            permutation_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(permutation_path, permutation)

    if worker_count > 1 and clip_list:
        if permutation is None:
            raise RuntimeError(
                "Cannot start parallel preprocessing without a legacy permutation"
            )
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_preprocess_worker_init,
            initargs=(
                str(root),
                str(landmarker_path),
                permutation,
                template,
            ),
        ) as executor:
            futures = {
                executor.submit(
                    _preprocess_clip_worker,
                    clip,
                    overwrite,
                ): clip
                for clip in clip_list
            }
            for future in as_completed(futures):
                clip = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = _failed_process_result(clip, error)
                record_result(result)
    else:
        with FaceMeshDetector(landmarker_path) as detector:
            for clip in clip_list:
                clip_path = root / "clips_cfr25" / f"{clip.clip_id}.mp4"
                try:
                    result, permutation = preprocess_clip(
                        clip,
                        clip_path,
                        root,
                        detector,
                        permutation,
                        template,
                        overwrite=overwrite,
                    )
                except Exception as error:
                    result = _failed_process_result(clip, error)
                record_result(result)
                if permutation is not None and not permutation_path.exists():
                    permutation_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(permutation_path, permutation)

    return [
        results_by_clip[clip.clip_id]
        for clip in selected_clips
        if clip.clip_id in results_by_clip
    ]


def build_identity_split(
    qa_manifest: str | Path,
    output_path: str | Path,
    seed: int = 42,
    val_fraction: float = 0.05,
    test_fraction: float = 0.05,
    minimum_detection_ratio: float = 0.98,
    maximum_missing_run: int = 5,
) -> dict[str, list[str]]:
    rows = [
        json.loads(line)
        for line in Path(qa_manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    accepted = [
        row
        for row in rows
        if row.get("status") == "ok"
        and float(row.get("detection_ratio", 0.0)) >= minimum_detection_ratio
        and int(row.get("max_missing_run", 999999)) <= maximum_missing_run
    ]
    by_identity: dict[str, list[str]] = {}
    for row in accepted:
        by_identity.setdefault(str(row["identity"]), []).append(str(row["clip_id"]))
    identities = sorted(by_identity)
    random.Random(seed).shuffle(identities)
    count = len(identities)
    test_count = max(1, round(count * test_fraction)) if count >= 3 else 0
    val_count = max(1, round(count * val_fraction)) if count >= 2 else 0
    test_identities = set(identities[:test_count])
    val_identities = set(identities[test_count : test_count + val_count])
    train_identities = set(identities) - test_identities - val_identities

    def clips_for(selected: set[str]) -> list[str]:
        return sorted(
            clip_id
            for identity in selected
            for clip_id in by_identity[identity]
        )

    payload = {
        "train": clips_for(train_identities),
        "val": clips_for(val_identities),
        "test": clips_for(test_identities),
        "train_identities": sorted(train_identities),
        "val_identities": sorted(val_identities),
        "test_identities": sorted(test_identities),
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
