from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from face_ai_blender.infer import mux_audio, write_video  # noqa: E402
from hdtf_pipeline.frontal2d import (  # noqa: E402
    project_frontal2d_to_roi_numpy,
)
from pose_aware_roi_generator.rasterizer import (  # noqa: E402
    INNER_LIP_NODES,
    INNER_LIP_ORDER,
    OUTER_LIP_ORDER,
)


FRAME_RE = re.compile(
    r"crop_f(?P<frame>\d+)_p\d+_mask\.jpg",
    re.IGNORECASE,
)
TILE = 384


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render geometry-rich review for animation cross-audio V8 output."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "animation_cross_audio_direct_hdtf_v8_p1_1_by_debbiedingell_epoch19",
    )
    parser.add_argument(
        "--source-original-dir",
        type=Path,
        default=Path(
            r"C:\LipSyncAnim\data\processed"
            r"\masked_landmark_out\P1_1\original"
        ),
    )
    parser.add_argument(
        "--driver-video",
        type=Path,
        default=Path(r"D:\LipSyncAnim_HDTF\clips_cfr25\DebbieDingell0_0.mp4"),
    )
    parser.add_argument("--driver-frame-start", type=int, default=3900)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def frame_index(path: Path) -> int:
    match = FRAME_RE.match(path.name)
    if match is None:
        raise ValueError(path)
    return int(match.group("frame"))


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def fit_tile(rgb: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    scale = max(TILE / max(width, 1), TILE / max(height, 1))
    resized = cv2.resize(
        rgb,
        (
            max(1, int(round(width * scale))),
            max(1, int(round(height * scale))),
        ),
        interpolation=cv2.INTER_LANCZOS4,
    )
    x = max(0, (resized.shape[1] - TILE) // 2)
    y = max(0, (resized.shape[0] - TILE) // 2)
    return resized[y : y + TILE, x : x + TILE].copy()


def add_header(tile: np.ndarray, title: str) -> None:
    cv2.rectangle(tile, (0, 0), (TILE, 34), (8, 8, 8), -1)
    cv2.putText(
        tile,
        title,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.51,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def add_lines(
    tile: np.ndarray,
    lines: list[str],
    x: int = 12,
    y: int = 58,
    step: int = 23,
) -> None:
    for index, line in enumerate(lines):
        cv2.putText(
            tile,
            line,
            (x, y + index * step),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (238, 238, 238),
            1,
            cv2.LINE_AA,
        )


def draw_contours(
    tile: np.ndarray,
    points: np.ndarray,
    thickness: int = 2,
) -> None:
    pixels = np.rint(points).astype(np.int32)
    cv2.polylines(
        tile,
        [pixels[np.asarray(OUTER_LIP_ORDER)]],
        True,
        (255, 145, 50),
        thickness,
        cv2.LINE_AA,
    )
    cv2.polylines(
        tile,
        [pixels[np.asarray(INNER_LIP_ORDER)]],
        True,
        (70, 235, 255),
        thickness,
        cv2.LINE_AA,
    )
    for point in pixels:
        cv2.circle(
            tile,
            tuple(point),
            2,
            (245, 245, 245),
            -1,
            cv2.LINE_AA,
        )


def render_canonical(
    geometry81: np.ndarray,
    global_scale: float,
) -> np.ndarray:
    tile = np.full((TILE, TILE, 3), 13, dtype=np.uint8)
    center = np.asarray([TILE * 0.5, TILE * 0.53], dtype=np.float32)
    points = (
        geometry81[:80].reshape(40, 2) * global_scale
        + center[None]
    )
    cv2.line(tile, (TILE // 2, 36), (TILE // 2, TILE - 1), (45, 45, 45), 1)
    cv2.line(tile, (0, int(center[1])), (TILE - 1, int(center[1])), (45, 45, 45), 1)
    draw_contours(tile, points)
    add_header(tile, "AUDIO-PREDICTED FRONTALIZED GEOMETRY81")
    return tile


def pose_degrees(pose6: np.ndarray) -> tuple[float, float, float]:
    return (
        math.degrees(math.atan2(float(pose6[0]), float(pose6[1]))),
        math.degrees(math.atan2(float(pose6[2]), float(pose6[3]))),
        math.degrees(math.atan2(float(pose6[4]), float(pose6[5]))),
    )


def read_video_frames(path: Path, count: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    frames: list[np.ndarray] = []
    try:
        for _ in range(count):
            ok, bgr = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if len(frames) != count:
        raise RuntimeError(f"{path} decoded {len(frames)}/{count} frames")
    return frames


def read_driver_frames(path: Path, start: int, count: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open driver: {path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames: list[np.ndarray] = []
    try:
        for _ in range(count):
            ok, bgr = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if len(frames) != count:
        raise RuntimeError(f"Driver decoded {len(frames)}/{count} frames")
    return frames


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    inputs = run_dir / "inputs"
    rgb_dir = run_dir / "rgb_generator"
    outputs = run_dir / "outputs"
    output = (
        args.output.resolve()
        if args.output is not None
        else outputs / "geometry_detailed_3x2_h264.mp4"
    )
    silent = output.with_name(output.stem + "_silent.mp4")

    geometry = np.load(inputs / "audio_predicted_geometry81.npy").astype(
        np.float32
    )
    pose = np.load(inputs / "source_pose6.npy").astype(np.float32)
    projection = np.load(inputs / "animation_projection63.npy").astype(
        np.float32
    )
    raw_rois = np.load(rgb_dir / "pred_roi_rgb.npy").astype(np.float32)
    frame_count = min(len(geometry), len(pose), len(projection), len(raw_rois))

    source_paths = sorted(
        [
            path
            for path in args.source_original_dir.glob("*.jpg")
            if FRAME_RE.match(path.name)
        ],
        key=lambda path: (frame_index(path), path.name),
    )[:frame_count]
    if len(source_paths) != frame_count:
        raise RuntimeError(
            f"Source has {len(source_paths)} frames, expected {frame_count}"
        )
    direct_frames = read_video_frames(
        outputs / "direct_with_audio_h264.mp4",
        frame_count,
    )
    final_frames = read_video_frames(
        outputs / "final_with_audio_h264.mp4",
        frame_count,
    )
    driver_frames = read_driver_frames(
        args.driver_video,
        args.driver_frame_start,
        frame_count,
    )

    all_points = geometry[:, :80].reshape(-1, 40, 2)
    span = float(np.max(np.abs(all_points)))
    canonical_scale = 0.39 * TILE / max(span, 1e-5)
    inner_indices = np.asarray(INNER_LIP_NODES, dtype=np.int64)

    review_frames: list[np.ndarray] = []
    for index in range(frame_count):
        source = fit_tile(read_rgb(source_paths[index]))
        driver = fit_tile(driver_frames[index])
        final = fit_tile(final_frames[index])
        direct = fit_tile(direct_frames[index])
        roi = fit_tile(
            np.uint8(np.clip(raw_rois[index], 0.0, 1.0) * 255.0 + 0.5)
        )
        canonical = render_canonical(geometry[index], canonical_scale)

        roi_points = project_frontal2d_to_roi_numpy(
            geometry[index, :80].reshape(40, 2),
            projection[index],
        )
        roi_points = roi_points * (TILE / 192.0)
        draw_contours(roi, roi_points)

        add_header(source, "ANIMATION SOURCE")
        add_header(driver, "HUMAN AUDIO DRIVER")
        add_header(final, "FINAL CROSS-AUDIO OUTPUT")
        add_header(roi, "RGB ROI + PROJECTED GEOMETRY")
        add_header(direct, "DIRECT SEMANTIC COMPOSITE")

        points = geometry[index, :80].reshape(40, 2)
        inner = points[inner_indices]
        opening = float(np.ptp(inner[:, 1]))
        yaw, pitch, roll = pose_degrees(pose[index])
        info_backdrop = direct.copy()
        cv2.rectangle(
            info_backdrop,
            (5, 38),
            (TILE - 5, 294),
            (0, 0, 0),
            -1,
        )
        direct = cv2.addWeighted(info_backdrop, 0.58, direct, 0.42, 0.0)
        add_lines(
            direct,
            [
                f"FRAME {index:04d}/{frame_count - 1:04d}",
                f"driver frame {args.driver_frame_start + index:06d}",
                f"teeth score {geometry[index, 80]:.4f}",
                f"canonical inner opening {opening:.4f}",
                f"source pose yaw   {yaw:+.2f} deg",
                f"source pose pitch {pitch:+.2f} deg",
                f"source pose roll  {roll:+.2f} deg",
                "geometry: audio regressor epoch 16",
                "RGB ROI: HDTF V8 epoch 19",
                "orange outer / cyan inner contour",
            ],
            y=62,
        )

        top = np.concatenate([source, driver, final], axis=1)
        bottom = np.concatenate([canonical, roi, direct], axis=1)
        review_frames.append(np.concatenate([top, bottom], axis=0))

    write_video(silent, review_frames, args.fps)
    mux_audio(
        silent,
        inputs / "driver_audio.wav",
        output,
    )
    for index in {0, frame_count // 2, frame_count - 1}:
        cv2.imwrite(
            str(outputs / f"geometry_detailed_preview_f{index:04d}.jpg"),
            cv2.cvtColor(review_frames[index], cv2.COLOR_RGB2BGR),
        )
    print(f"Wrote {frame_count} frames to {output}")


if __name__ == "__main__":
    main()
