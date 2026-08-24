from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from lipsync_postprocess.masks import build_feather_alpha
from lipsync_postprocess.mouth_removal_diagnostic import mask_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize predicted-mouth clean-plate compositing stages.")
    parser.add_argument("--composite-run", type=Path, required=True)
    parser.add_argument("--mask-run", type=Path, required=True)
    parser.add_argument("--source-video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feather-radius", type=int, default=2)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--size", type=int, default=260)
    parser.add_argument("--figure-frames", default="16,70,105,139")
    parser.add_argument("--crf", type=int, default=14)
    return parser.parse_args()


def read_video(path: Path, size: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA))
    capture.release()
    return frames


def load_color(path: Path, size: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def load_mask(path: Path, size: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255.0


def panel(image: np.ndarray, label: str, panel_size: tuple[int, int] | None = None) -> np.ndarray:
    if panel_size is not None:
        image = cv2.resize(image, panel_size, interpolation=cv2.INTER_AREA)
    header = np.full((28, image.shape[1], 3), 16, dtype=np.uint8)
    cv2.putText(header, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([header, image])


def scalar_heatmap(values: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap(np.uint8(np.clip(values, 0.0, 1.0) * 255), cv2.COLORMAP_TURBO)


def crop_around_mask(image: np.ndarray, mask: np.ndarray, margin: int = 14) -> np.ndarray:
    points = cv2.findNonZero((mask > 0.01).astype(np.uint8))
    if points is None:
        return image
    x, y, w, h = cv2.boundingRect(points)
    x0 = max(0, x - margin)
    y0 = max(0, y - margin)
    x1 = min(image.shape[1], x + w + margin)
    y1 = min(image.shape[0], y + h + margin)
    return image[y0:y1, x0:x1]


def encode(frame_dir: Path, output: Path, fps: float, crf: int) -> None:
    command = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-framerate", f"{fps:.8f}", "-i", str(frame_dir / "%06d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def main() -> None:
    args = parse_args()
    composite_run = args.composite_run.resolve()
    mask_run = args.mask_run.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    render_dir = output_dir / "frames_process"
    render_dir.mkdir(parents=True, exist_ok=True)

    sources = read_video(args.source_video.resolve(), args.size)
    count = len(sources)
    selected_ids = {int(value.strip()) for value in args.figure_frames.split(",") if value.strip()}
    zoom_rows: dict[int, np.ndarray] = {}

    for index, source in enumerate(sources):
        original = load_color(mask_run / "frames_original" / f"{index:06d}.png", args.size)
        cleanplate = load_color(mask_run / "frames_cleanplate" / f"{index:06d}.png", args.size)
        final = load_color(composite_run / "frames_final" / f"{index:06d}.png", args.size)
        erase = load_mask(mask_run / "masks_erase" / f"frame_{index:04d}.png", args.size)
        core = load_mask(composite_run / "masks_insert" / f"frame_{index:04d}.png", args.size)

        core_binary = (core > 0.5).astype(np.uint8)
        radius = max(0, int(args.feather_radius))
        if radius > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
            outer = cv2.dilate(core_binary, kernel)
        else:
            outer = core_binary.copy()
        ring = np.logical_and(outer > 0, core_binary == 0).astype(np.float32)
        alpha = build_feather_alpha(core, radius)

        difference = cv2.absdiff(source, cleanplate).astype(np.float32).mean(axis=2) / 255.0
        ring_difference = difference * ring
        mismatch_heat = scalar_heatmap(np.clip(ring_difference * 3.0, 0.0, 1.0))
        mismatch_heat[ring <= 0.0] = 0

        stages = [
            original,
            mask_overlay(original, erase, (255, 128, 0)),
            cleanplate,
            source,
            mask_overlay(source, core, (0, 255, 0)),
            mask_overlay(source, ring, (0, 165, 255)),
            scalar_heatmap(alpha),
            mismatch_heat,
            final,
        ]
        labels = [
            "Original",
            "Old-mouth erase",
            "Clean plate",
            "Predicted+GFPGAN",
            "Opaque insert core",
            "2px outer ring",
            "Alpha matte",
            "Ring RGB mismatch x3",
            "Final composite",
        ]
        row = np.hstack([panel(stage, label) for stage, label in zip(stages, labels)])
        frame_header = np.full((34, row.shape[1], 3), 10, dtype=np.uint8)
        cv2.putText(frame_header, f"FRAME {index:04d}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (0, 255, 255), 2, cv2.LINE_AA)
        rendered = np.vstack([frame_header, row])
        cv2.imwrite(str(render_dir / f"{index:06d}.png"), rendered)

        if index in selected_ids:
            support = np.maximum(erase, outer.astype(np.float32))
            zoomed = [crop_around_mask(stage, support) for stage in stages]
            zoom_labels = labels.copy()
            zoom_labels[0] = f"Frame {index:04d} Original"
            zoom_rows[index] = np.hstack(
                [panel(stage, label, panel_size=(190, 150)) for stage, label in zip(zoomed, zoom_labels)]
            )

    video = output_dir / "P1_1_predicted_mouth_composite_process_visualization_h264.mp4"
    encode(render_dir, video, args.fps, args.crf)

    ordered = [zoom_rows[index] for index in sorted(zoom_rows)]
    figure = np.vstack(ordered)
    figure_path = output_dir / "P1_1_predicted_mouth_composite_process_zoom_figure.jpg"
    cv2.imwrite(str(figure_path), figure, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(f"video={video}")
    print(f"figure={figure_path}")


if __name__ == "__main__":
    main()
