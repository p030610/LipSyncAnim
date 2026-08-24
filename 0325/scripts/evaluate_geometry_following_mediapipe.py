from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from pose_aware_roi_generator.rasterizer import INNER_LIP_ORDER, OUTER_LIP_ORDER


def read_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


def target_opening(geometry: np.ndarray) -> np.ndarray:
    points = geometry[:, :80].reshape(-1, 40, 2)
    outer = points[:, list(OUTER_LIP_ORDER)]
    inner = points[:, list(INNER_LIP_ORDER)]
    outer_width = np.ptp(outer[..., 0], axis=1).clip(1e-6)
    inner_height = np.ptp(inner[..., 1], axis=1)
    return inner_height / outer_width


def detected_opening(frames: list[np.ndarray], model_path: Path) -> np.ndarray:
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path.resolve())),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.35,
    )
    values = np.full(len(frames), np.nan, dtype=np.float32)
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for index, frame in enumerate(frames):
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not result.face_landmarks:
                continue
            landmarks = result.face_landmarks[0]
            point = lambda i: np.asarray([landmarks[i].x, landmarks[i].y], dtype=np.float32)
            width = float(np.linalg.norm(point(61) - point(291)))
            opening = float(np.linalg.norm(point(13) - point(14)))
            values[index] = opening / max(width, 1e-6)
    return values


def correlation(target: np.ndarray, detected: np.ndarray) -> float:
    valid = np.isfinite(target) & np.isfinite(detected)
    if int(valid.sum()) < 3:
        return float("nan")
    return float(np.corrcoef(target[valid], detected[valid])[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Independently measure target-geometry mouth following.")
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--face-landmarker", type=Path, required=True)
    parser.add_argument("--video", action="append", nargs=2, metavar=("NAME", "PATH"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    geometry = np.load(args.geometry).astype(np.float32)
    geometry = geometry[None] if geometry.ndim == 1 else geometry
    target = target_opening(geometry)
    detected_by_name: dict[str, np.ndarray] = {}
    summary: dict[str, object] = {
        "geometry": str(args.geometry),
        "target_frames": int(len(target)),
        "target_opening_std": float(np.std(target)),
        "videos": {},
    }
    for name, value in args.video:
        path = Path(value)
        frames = read_frames(path)
        detected = detected_opening(frames[: len(target)], args.face_landmarker)
        length = min(len(target), len(detected))
        detected_by_name[name] = detected[:length]
        valid = np.isfinite(detected[:length])
        summary["videos"][name] = {
            "path": str(path),
            "frames": int(length),
            "detected_frames": int(valid.sum()),
            "pearson_target_opening": correlation(target[:length], detected[:length]),
            "detected_opening_std": float(np.nanstd(detected[:length])),
        }

    with (args.out_dir / "frame_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        names = list(detected_by_name)
        writer.writerow(["frame", "target_opening", *[f"{name}_detected_opening" for name in names]])
        for index in range(len(target)):
            writer.writerow(
                [index, float(target[index])]
                + [float(detected_by_name[name][index]) if index < len(detected_by_name[name]) else "" for name in names]
            )

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
