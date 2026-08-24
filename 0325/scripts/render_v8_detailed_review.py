from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from pose_aware_roi_generator.rasterizer import (
    INNER_LIP_ORDER,
    INNER_LIP_NODES,
    OUTER_LIP_ORDER,
)


CANVAS_SIZE = (1280, 720)
MAIN_SIZE = 720
TILE_SIZE = 280


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a detailed V8 cross-drive review video."
    )
    parser.add_argument("--generated-video", type=Path, required=True)
    parser.add_argument("--source-video", type=Path, required=True)
    parser.add_argument("--driver-video", type=Path, default=None)
    parser.add_argument("--driver-label", default="REAL DRIVER GT")
    parser.add_argument("--geometry-sequence", type=Path, required=True)
    parser.add_argument("--pose-sequence", type=Path, required=True)
    parser.add_argument("--alignment-sequence", type=Path, required=True)
    parser.add_argument("--audio-fusion-weights", type=Path, required=True)
    parser.add_argument("--source-frame-count", type=int, default=140)
    parser.add_argument("--driver-frame-start", type=int, default=3900)
    parser.add_argument("--checkpoint-label", default="epoch 10 best")
    parser.add_argument("--canonical-geometry-scale", type=float, default=0.6667)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def open_capture(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    return capture


def read_frame(capture: cv2.VideoCapture, path: Path) -> np.ndarray:
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f"Video ended unexpectedly: {path}")
    return frame


def fit_square(frame: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(frame, (size, size), interpolation=cv2.INTER_LANCZOS4)


def add_label(frame: np.ndarray, text: str) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    thickness = 1
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = max(8, (frame.shape[1] - width) // 2)
    cv2.rectangle(
        frame,
        (x - 7, 7),
        (x + width + 7, 14 + height + baseline),
        (25, 25, 25),
        -1,
    )
    cv2.putText(
        frame,
        text,
        (x, 11 + height),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def put_info(
    canvas: np.ndarray,
    x: int,
    y: int,
    lines: list[str],
    color: tuple[int, int, int] = (235, 235, 235),
) -> None:
    for offset, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (x, y + offset * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            color,
            1,
            cv2.LINE_AA,
        )


def angle_degrees(sine: float, cosine: float) -> float:
    return math.degrees(math.atan2(float(sine), float(cosine)))


def render_landmark_geometry(
    pixels: np.ndarray,
    size: int,
    show_axes: bool,
) -> np.ndarray:
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    if show_axes:
        center = size // 2
        cv2.line(frame, (center, 0), (center, size - 1), (45, 45, 45), 1)
        cv2.line(frame, (0, center), (size - 1, center), (45, 45, 45), 1)
    points_i = np.rint(pixels).astype(np.int32)
    outer = points_i[np.asarray(OUTER_LIP_ORDER)]
    inner = points_i[np.asarray(INNER_LIP_ORDER)]
    cv2.polylines(frame, [outer], True, (255, 220, 70), 2, cv2.LINE_AA)
    cv2.polylines(frame, [inner], True, (255, 90, 220), 2, cv2.LINE_AA)
    for point in points_i:
        cv2.circle(frame, tuple(point), 2, (245, 245, 245), -1, cv2.LINE_AA)
    return frame


def render_audio_condition(
    size: int,
    teeth: float,
    opening: float,
) -> np.ndarray:
    frame = np.full((size, size, 3), 22, dtype=np.uint8)
    lines = [
        "KOREAN VOCALS",
        "Demucs htdemucs",
        "wav2vec2 layer 6",
        "A3 -> geometry81",
    ]
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (20, 72 + index * 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    bar_x, bar_y, bar_w, bar_h = 20, 213, size - 40, 18
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), 1)
    cv2.rectangle(
        frame,
        (bar_x + 1, bar_y + 1),
        (bar_x + 1 + int((bar_w - 2) * float(np.clip(teeth, 0.0, 1.0))), bar_y + bar_h - 1),
        (80, 210, 255),
        -1,
    )
    cv2.putText(
        frame,
        f"teeth {teeth:.3f}   opening {opening:.4f}",
        (20, 257),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return frame


def canonical_pixels(
    geometry81: np.ndarray,
    size: int,
    geometry_scale: float,
) -> np.ndarray:
    points = geometry81[:80].reshape(40, 2)
    return (0.5 + points * float(geometry_scale)) * float(size - 1)


def roi_pixels(
    geometry81: np.ndarray,
    alignment5: np.ndarray,
    size: int,
    source_size: int = 192,
) -> np.ndarray:
    points = geometry81[:80].reshape(40, 2)
    cx, cy, scale, sine, cosine = alignment5
    norm = max(float(math.hypot(sine, cosine)), 1e-6)
    sine, cosine = float(sine) / norm, float(cosine) / norm
    x = points[:, 0] * cosine - points[:, 1] * sine
    y = points[:, 0] * sine + points[:, 1] * cosine
    pixels = np.stack([cx + scale * x, cy + scale * y], axis=1)
    return pixels * float(size - 1) / float(source_size - 1)


def main() -> None:
    args = parse_args()
    geometry = np.load(args.geometry_sequence).astype(np.float32)
    pose = np.load(args.pose_sequence).astype(np.float32)
    alignment = np.load(args.alignment_sequence).astype(np.float32)
    fusion = np.load(args.audio_fusion_weights).astype(np.float32)
    frame_count = min(len(geometry), len(pose), len(alignment), len(fusion))
    if frame_count <= 0:
        raise ValueError("No diagnostic frames are available")

    source_indices = np.rint(
        np.linspace(0, args.source_frame_count - 1, frame_count)
    ).astype(np.int64)
    captures: dict[str, cv2.VideoCapture] = {
        "generated": open_capture(args.generated_video),
        "source": open_capture(args.source_video),
    }
    video_paths: dict[str, Path] = {
        "generated": args.generated_video,
        "source": args.source_video,
    }
    if args.driver_video is not None:
        captures["driver"] = open_capture(args.driver_video)
        video_paths["driver"] = args.driver_video

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        CANVAS_SIZE,
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {args.output}")

    inner_indices = np.asarray(INNER_LIP_NODES, dtype=np.int64)
    try:
        for frame_index in range(frame_count):
            frames = {
                name: read_frame(capture, video_paths[name])
                for name, capture in captures.items()
            }
            generated = fit_square(frames["generated"], MAIN_SIZE)
            add_label(generated, "CROSS-DRIVEN ANIMATION ROI")

            source = fit_square(frames["source"], TILE_SIZE)
            points = geometry[frame_index, :80].reshape(40, 2)
            inner = points[inner_indices]
            opening = float(inner[:, 1].max() - inner[:, 1].min())
            teeth = float(geometry[frame_index, 80])
            if "driver" in frames:
                driver = fit_square(frames["driver"], TILE_SIZE)
            else:
                driver = render_audio_condition(TILE_SIZE, teeth, opening)
            canonical_geometry = render_landmark_geometry(
                canonical_pixels(
                    geometry[frame_index],
                    TILE_SIZE,
                    args.canonical_geometry_scale,
                ),
                TILE_SIZE,
                show_axes=True,
            )
            roi_geometry = render_landmark_geometry(
                roi_pixels(
                    geometry[frame_index],
                    alignment[frame_index],
                    TILE_SIZE,
                ),
                TILE_SIZE,
                show_axes=False,
            )
            add_label(source, "ANIMATION SOURCE")
            add_label(driver, args.driver_label)
            add_label(canonical_geometry, "2D CANONICAL LANDMARKS")
            add_label(roi_geometry, "ROI-SPACE LANDMARKS")

            canvas = np.full((CANVAS_SIZE[1], CANVAS_SIZE[0], 3), 16, np.uint8)
            canvas[:, :MAIN_SIZE] = generated
            canvas[0:TILE_SIZE, 720:1000] = source
            canvas[0:TILE_SIZE, 1000:1280] = driver
            canvas[280:560, 720:1000] = canonical_geometry
            canvas[280:560, 1000:1280] = roi_geometry

            yaw = angle_degrees(pose[frame_index, 0], pose[frame_index, 1])
            pitch = angle_degrees(pose[frame_index, 2], pose[frame_index, 3])
            roll = angle_degrees(pose[frame_index, 4], pose[frame_index, 5])
            cx, cy, scale, sine, cosine = alignment[frame_index]
            align_angle = angle_degrees(sine, cosine)
            weights = fusion[frame_index]

            put_info(
                canvas,
                735,
                590,
                [
                    f"FRAME {frame_index:04d}/{frame_count - 1:04d}",
                    f"Source P1_1 f{source_indices[frame_index]:04d}",
                    (
                        f"Driver f{args.driver_frame_start + frame_index:06d}"
                        if args.driver_video is not None
                        else f"Korean audio t={frame_index / args.fps:05.2f}s"
                    ),
                    f"Checkpoint {args.checkpoint_label}",
                    "Alignment5: estimated for animation",
                ],
            )
            put_info(
                canvas,
                1010,
                590,
                [
                    f"teeth={teeth:.3f}  opening={opening:.4f}",
                    f"pose y/p/r={yaw:+.1f}/{pitch:+.1f}/{roll:+.1f} deg",
                    f"align center={cx:.1f}/{cy:.1f}",
                    f"align scale={scale:.1f} angle={align_angle:+.1f}",
                    f"audio c1/c2/c3={weights[0]:.3f}/{weights[1]:.3f}/{weights[2]:.3f}",
                ],
            )
            writer.write(canvas)
    finally:
        writer.release()
        for capture in captures.values():
            capture.release()

    print(f"Wrote {frame_count} frames to {args.output}")


if __name__ == "__main__":
    main()
