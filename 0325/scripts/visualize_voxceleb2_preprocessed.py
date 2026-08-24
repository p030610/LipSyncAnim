from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from voxceleb2_pipeline.prepare import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    _expanded_track_crop,
    load_available_clips,
    parse_track,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--cell-size", type=int, default=320)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def fit_image(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(size / max(width, 1), size / max(height, 1))
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4,
    )
    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def geometry_panel(points: np.ndarray, size: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(40, 2)
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = 0.5 * (minimum + maximum)
    span = max(float(np.max(maximum - minimum)), 1e-6)
    mapped = (points - center) * (size * 0.7 / span) + size / 2
    panel = np.full((size, size, 3), 24, dtype=np.uint8)
    for index, point in enumerate(mapped):
        color = (70, 210, 255) if index < 20 else (255, 150, 80)
        cv2.circle(
            panel,
            tuple(np.round(point).astype(int)),
            max(2, size // 100),
            color,
            -1,
            cv2.LINE_AA,
        )
    return panel


def label(panel: np.ndarray, text: str) -> np.ndarray:
    output = panel.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(
        output,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return output


def main() -> None:
    args = parse_args()
    clips = load_available_clips(
        args.data_root,
        clip_ids={args.clip_id},
    )
    if not clips:
        raise ValueError(f"Unknown clip: {args.clip_id}")
    clip = clips[0]
    metadata_dir = (
        args.data_root
        / "processed"
        / "roi_metadata_frontal2d_v3"
        / f"{clip.identity}_roi"
        / clip.clip_id
    )
    frontal = np.load(metadata_dir / "lip_landmarks_frontal2d.npy")
    projected = np.load(metadata_dir / "lip_landmarks_roi.npy")
    track = parse_track(clip.track_path)
    count = len(frontal)
    indices = np.unique(
        np.linspace(0, count - 1, min(args.rows, count), dtype=np.int32)
    )
    wanted = set(int(index) for index in indices)
    frames: dict[int, np.ndarray] = {}
    capture = cv2.VideoCapture(str(clip.source_path))
    frame_index = 0
    while wanted:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index in wanted:
            frames[frame_index] = frame
            wanted.remove(frame_index)
        frame_index += 1
    capture.release()

    rows: list[np.ndarray] = []
    roi_dir = args.data_root / "processed" / "Image" / f"{clip.identity}_roi"
    for index in indices:
        index = int(index)
        frame = frames[index]
        tracked = _expanded_track_crop(frame, track["frames"][index], 1.2)
        if tracked is None:
            raise RuntimeError(f"Invalid tracked crop at frame {index}")
        tracked_face = fit_image(tracked[0], args.cell_size)
        roi = cv2.imread(
            str(roi_dir / f"{clip.clip_id}_f{index:06d}.jpg"),
            cv2.IMREAD_COLOR,
        )
        if roi is None:
            raise FileNotFoundError(f"Missing ROI at frame {index}")
        roi = fit_image(roi, args.cell_size)
        frontal_panel = geometry_panel(frontal[index], args.cell_size)
        projected_panel = roi.copy()
        point_scale = args.cell_size / 192.0
        for point in projected[index] * point_scale:
            cv2.circle(
                projected_panel,
                tuple(np.round(point).astype(int)),
                max(2, args.cell_size // 100),
                (40, 255, 80),
                -1,
                cv2.LINE_AA,
            )
        rows.append(
            np.concatenate(
                [
                    label(tracked_face, f"Tracked face | f{index:04d}"),
                    label(roi, "Aspect-preserved ROI"),
                    label(frontal_panel, "Frontal geometry80"),
                    label(projected_panel, "Projected geometry"),
                ],
                axis=1,
            )
        )
    sheet = np.concatenate(rows, axis=0)
    output = args.output or (
        args.data_root / "qa" / f"{clip.clip_id}_preprocess_sheet.jpg"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(
        str(output),
        sheet,
        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
    ):
        raise RuntimeError(f"Could not write {output}")
    print(output)


if __name__ == "__main__":
    main()
