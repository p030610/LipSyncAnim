from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extend a mouth mask only toward temporally stabilized lip corners.")
    parser.add_argument("--original-dir", type=Path, required=True)
    parser.add_argument("--mouth-mask-dir", type=Path, required=True)
    parser.add_argument("--lip-hull-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--video-id", default="P1_1")
    parser.add_argument("--size", type=int, default=260)
    parser.add_argument("--corner-length", type=float, default=0.45, help="Outward extension as lip width.")
    parser.add_argument("--corner-rise", type=float, default=0.15, help="Upward endpoint shift as lip height.")
    parser.add_argument("--inner-half-height", type=float, default=0.55)
    parser.add_argument("--outer-half-height", type=float, default=0.30)
    parser.add_argument("--smooth-passes", type=int, default=3)
    parser.add_argument("--temporal-union-radius", type=int, default=2)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--crf", type=int, default=14)
    return parser.parse_args()


def sorted_pngs(directory: Path) -> list[Path]:
    paths = sorted(directory.resolve().glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG files under {directory}")
    return paths


def read_image(path: Path, size: int, grayscale: bool = False) -> np.ndarray:
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(path)
    interpolation = cv2.INTER_NEAREST if grayscale else cv2.INTER_AREA
    return cv2.resize(image, (size, size), interpolation=interpolation)


def lip_parameters(mask: np.ndarray) -> np.ndarray | None:
    points = cv2.findNonZero((mask > 0).astype(np.uint8))
    if points is None:
        return None
    points = points[:, 0].astype(np.float32)
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    width = max(1.0, x_max - x_min + 1.0)
    height = max(1.0, y_max - y_min + 1.0)
    edge_width = max(1.0, width * 0.08)
    left_y = float(np.median(points[points[:, 0] <= x_min + edge_width, 1]))
    right_y = float(np.median(points[points[:, 0] >= x_max - edge_width, 1]))
    return np.array([x_min, left_y, x_max, right_y, width, height], dtype=np.float32)


def interpolate_and_smooth(values: list[np.ndarray | None], passes: int) -> np.ndarray:
    valid = np.array([value is not None for value in values])
    if not np.any(valid):
        raise RuntimeError("No MediaPipe lip hull was available")
    indices = np.arange(len(values), dtype=np.float32)
    stacked = np.full((len(values), 6), np.nan, dtype=np.float32)
    for index, value in enumerate(values):
        if value is not None:
            stacked[index] = value
    valid_indices = indices[valid]
    for channel in range(stacked.shape[1]):
        stacked[:, channel] = np.interp(indices, valid_indices, stacked[valid, channel])
    for _ in range(max(0, passes)):
        padded = np.pad(stacked, ((1, 1), (0, 0)), mode="edge")
        stacked = padded[:-2] * 0.25 + padded[1:-1] * 0.50 + padded[2:] * 0.25
    return stacked


def tapered_corner_lobes(shape: tuple[int, int], params: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    height, width = shape
    left_x, left_y, right_x, right_y, lip_width, lip_height = params
    extension = lip_width * args.corner_length
    rise = lip_height * args.corner_rise
    inner_half = max(2.0, lip_height * args.inner_half_height)
    outer_half = max(1.0, lip_height * args.outer_half_height)

    left_end_x = max(0.0, left_x - extension)
    right_end_x = min(float(width - 1), right_x + extension)
    left_end_y = np.clip(left_y - rise, 0.0, height - 1.0)
    right_end_y = np.clip(right_y - rise, 0.0, height - 1.0)
    polygons = [
        np.array(
            [
                [left_x + 1.0, left_y - inner_half],
                [left_end_x, left_end_y - outer_half],
                [left_end_x, left_end_y + outer_half],
                [left_x + 1.0, left_y + inner_half],
            ],
            dtype=np.float32,
        ),
        np.array(
            [
                [right_x - 1.0, right_y - inner_half],
                [right_end_x, right_end_y - outer_half],
                [right_end_x, right_end_y + outer_half],
                [right_x - 1.0, right_y + inner_half],
            ],
            dtype=np.float32,
        ),
    ]
    mask = np.zeros(shape, dtype=np.uint8)
    for polygon in polygons:
        polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
        polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
        cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3)))
    rounded = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=1.4, sigmaY=1.1)
    mask = np.uint8(rounded >= 0.25)
    return mask


def overlay(frame: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    selected = mask > 0
    result = frame.copy()
    if not np.any(selected):
        return result
    tint = np.zeros_like(frame)
    tint[:] = color
    result[selected] = cv2.addWeighted(result[selected], 0.42, tint[selected], 0.58, 0.0)
    contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, color, 1, cv2.LINE_AA)
    return result


def header(panels: list[np.ndarray], labels: list[str], frame_index: int) -> np.ndarray:
    body = np.hstack(panels)
    panel_width = panels[0].shape[1]
    top = np.full((34, body.shape[1], 3), 14, dtype=np.uint8)
    for index, label in enumerate(labels):
        cv2.putText(top, label, (index * panel_width + 7, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(top, f"FRAME {frame_index:04d}", (body.shape[1] - 110, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([top, body])


def encode(frames: Path, output: Path, fps: float, crf: int) -> None:
    command = [
        "ffmpeg", "-loglevel", "error", "-y", "-framerate", f"{fps:.8f}",
        "-i", str(frames / "%06d.png"), "-c:v", "libx264", "-preset", "slow",
        "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def main() -> None:
    args = parse_args()
    originals = sorted_pngs(args.original_dir)
    mouth_masks = sorted_pngs(args.mouth_mask_dir)
    lip_hulls = sorted_pngs(args.lip_hull_dir)
    if len({len(originals), len(mouth_masks), len(lip_hulls)}) != 1:
        raise ValueError(f"Input count mismatch: {len(originals)}, {len(mouth_masks)}, {len(lip_hulls)}")

    lip_masks = [read_image(path, args.size, grayscale=True) for path in lip_hulls]
    raw_parameters = [lip_parameters(mask) for mask in lip_masks]
    parameters = interpolate_and_smooth(raw_parameters, args.smooth_passes)
    mouth_binary = [np.uint8(read_image(path, args.size, grayscale=True) > 0) for path in mouth_masks]
    raw_lobe_masks = [
        tapered_corner_lobes(mouth.shape, params, args)
        for mouth, params in zip(mouth_binary, parameters)
    ]
    temporal_radius = max(0, int(args.temporal_union_radius))
    expression_masks = []
    for index in range(len(raw_lobe_masks)):
        start = max(0, index - temporal_radius)
        end = min(len(raw_lobe_masks), index + temporal_radius + 1)
        stable_lobes = np.maximum.reduce(raw_lobe_masks[start:end])
        expression_masks.append(np.maximum(mouth_binary[index], stable_lobes))

    output_dir = args.output_dir.resolve()
    mask_dir = output_dir / "masks_perioral_expression"
    diagnostic_dir = output_dir / "frames_mask_diagnostic"
    for directory in (mask_dir, diagnostic_dir):
        directory.mkdir(parents=True, exist_ok=True)

    selected = {0, 16, 39, 70, 121, 126, len(originals) - 1}
    selected_rows: list[np.ndarray] = []
    added_ratios: list[float] = []
    for index, (original_path, mouth, lip_mask, params, expression) in enumerate(
        tqdm(
            zip(originals, mouth_binary, lip_masks, parameters, expression_masks),
            total=len(originals),
            desc="Perioral corner masks",
        )
    ):
        original = read_image(original_path, args.size)
        lip = np.uint8(lip_mask > 0)
        lobes = tapered_corner_lobes(mouth.shape, params, args)
        expression = cv2.morphologyEx(expression, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        added = np.logical_and(expression > 0, mouth == 0)
        added_ratios.append(float(added.sum()) / max(1.0, float(mouth.sum())))

        diagnostic = header(
            [
                original,
                overlay(original, mouth, (0, 0, 255)),
                overlay(original, lip, (0, 255, 255)),
                overlay(original, lobes, (255, 128, 0)),
                overlay(original, expression, (255, 0, 255)),
            ],
            ["Original", "Current mouth mask", "MediaPipe lip contour", "Corner-only lobes", "Perioral expression mask"],
            index,
        )
        cv2.imwrite(str(mask_dir / f"{index:04d}.png"), expression * 255)
        cv2.imwrite(str(diagnostic_dir / f"{index:06d}.png"), diagnostic)
        if index in selected:
            selected_rows.append(diagnostic)

    figure_path = output_dir / f"{args.video_id}_perioral_expression_mask_figure.jpg"
    cv2.imwrite(str(figure_path), np.vstack(selected_rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    video_path = output_dir / f"{args.video_id}_perioral_expression_mask_diagnostic_h264.mp4"
    encode(diagnostic_dir, video_path, args.fps, args.crf)
    summary = {
        "frames": len(originals),
        "video_id": args.video_id,
        "failed_lip_hulls_interpolated": [index for index, value in enumerate(raw_parameters) if value is None],
        "corner_length_as_lip_width": args.corner_length,
        "corner_rise_as_lip_height": args.corner_rise,
        "temporal_union_radius": temporal_radius,
        "mean_added_area_vs_mouth_mask": float(np.mean(added_ratios)),
        "mask_dir": str(mask_dir),
        "diagnostic_video": str(video_path),
        "figure": str(figure_path),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
