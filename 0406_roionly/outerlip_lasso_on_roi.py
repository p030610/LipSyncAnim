from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "0404_landmark_teacherembed" / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "0404_landmark_teacherembed" / "src"))

from stage1_0319.topology import MouthTopology


OUTER_LIP_ORDER = [0, 4, 5, 6, 20, 7, 17, 15, 19, 12, 3, 30, 37, 33, 35, 25, 38, 24, 23, 22]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay enlarged outer-lip lasso on predicted ROI.")
    parser.add_argument("--roi-npy", type=Path, required=True)
    parser.add_argument("--geometry81-npy", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--scale", type=float, default=1.12)
    parser.add_argument("--mirror-zero-over-line-24", action="store_true")
    parser.add_argument("--mirror-zero-over-line-4-22", action="store_true")
    parser.add_argument("--preview-frame", type=int, default=80)
    return parser.parse_args()


def transform_points_to_canvas(points: np.ndarray, canvas_size: int, margin: int = 14) -> np.ndarray:
    min_xy = points.min(axis=0)
    max_xy = points.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-6)
    scale = min((canvas_size - 2 * margin) / span[0], (canvas_size - 2 * margin) / span[1])
    centered = points - (min_xy + max_xy) / 2.0
    transformed = centered * scale
    transformed[:, 0] += canvas_size / 2.0
    transformed[:, 1] += canvas_size / 2.0
    return transformed


def reflect_point_across_line(point: np.ndarray, line_a: np.ndarray, line_b: np.ndarray) -> tuple[np.ndarray, float]:
    ab = line_b - line_a
    denom = float(np.dot(ab, ab))
    if denom < 1e-8:
        return point.copy(), 0.0
    t = float(np.dot(point - line_a, ab) / denom)
    foot = line_a + t * ab
    reflected = 2.0 * foot - point
    distance = float(np.linalg.norm(point - foot))
    return reflected.astype(np.float32), distance


def enlarged_outerlip_polygon(points40: np.ndarray, scale: float, mirror_zero_over_line_24: bool = False) -> tuple[np.ndarray, float | None]:
    outer = points40[OUTER_LIP_ORDER].astype(np.float32).copy()
    mirror_distance = None
    if mirror_zero_over_line_24:
        reflected_zero, mirror_distance = reflect_point_across_line(points40[0], points40[2], points40[4])
        outer[0] = reflected_zero
    center = outer.mean(axis=0, keepdims=True)
    return (center + (outer - center) * float(scale)).astype(np.float32), mirror_distance


def enlarged_outerlip_polygon_custom(
    points40: np.ndarray,
    scale: float,
    mirror_zero_over_line_24: bool = False,
    mirror_zero_over_line_422: bool = False,
) -> tuple[np.ndarray, float | None]:
    outer = points40[OUTER_LIP_ORDER].astype(np.float32).copy()
    mirror_distance = None
    if mirror_zero_over_line_422:
        reflected_zero, mirror_distance = reflect_point_across_line(points40[0], points40[4], points40[22])
        outer[0] = reflected_zero
    elif mirror_zero_over_line_24:
        reflected_zero, mirror_distance = reflect_point_across_line(points40[0], points40[2], points40[4])
        outer[0] = reflected_zero
    center = outer.mean(axis=0, keepdims=True)
    return (center + (outer - center) * float(scale)).astype(np.float32), mirror_distance


def draw_lasso_overlay(
    roi_frame: np.ndarray,
    points40: np.ndarray,
    scale: float,
    mirror_zero_over_line_24: bool = False,
    mirror_zero_over_line_422: bool = False,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    canvas_pts = transform_points_to_canvas(points40, roi_frame.shape[0])
    poly, mirror_distance = enlarged_outerlip_polygon_custom(
        canvas_pts,
        scale,
        mirror_zero_over_line_24=mirror_zero_over_line_24,
        mirror_zero_over_line_422=mirror_zero_over_line_422,
    )
    poly_i = np.round(poly).astype(np.int32)

    overlay = roi_frame.copy()
    mask = np.zeros(roi_frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [poly_i], 255)
    cv2.polylines(overlay, [poly_i], isClosed=True, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
    return overlay, mask, mirror_distance


def mux_audio(silent_mp4: Path, wav_path: Path, out_mp4: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(silent_mp4),
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out_mp4),
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    roi_seq = np.load(args.roi_npy).astype(np.uint8)
    geometry81 = np.load(args.geometry81_npy).astype(np.float32)
    if len(roi_seq) != len(geometry81):
        raise ValueError(f"Length mismatch: roi={len(roi_seq)} geometry={len(geometry81)}")

    h, w = roi_seq.shape[1:3]
    silent_mp4 = args.out_dir / "outerlip_lasso_overlay_silent.mp4"
    audio_mp4 = args.out_dir / "outerlip_lasso_overlay_with_audio.mp4"
    writer = cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (w * 2, h))

    preview_mask = None
    preview_png = args.out_dir / "outerlip_lasso_preview.png"
    mirror_distance = None
    for frame_idx, (roi_frame, geo) in enumerate(zip(roi_seq, geometry81)):
        points40 = geo[:80].reshape(40, 2)
        overlay, mask, frame_mirror_distance = draw_lasso_overlay(
            roi_frame,
            points40,
            float(args.scale),
            mirror_zero_over_line_24=bool(args.mirror_zero_over_line_24),
            mirror_zero_over_line_422=bool(args.mirror_zero_over_line_4_22),
        )
        side_by_side = np.concatenate([roi_frame, overlay], axis=1)
        writer.write(cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))
        preview_mask = mask
        if frame_idx == int(args.preview_frame):
            cv2.imwrite(str(preview_png), cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))
            mirror_distance = frame_mirror_distance
    writer.release()

    if preview_mask is not None:
        cv2.imwrite(str(args.out_dir / "outerlip_lasso_mask_preview.png"), preview_mask)

    if args.wav_path is not None:
        mux_audio(silent_mp4, args.wav_path, audio_mp4)

    summary = {
        "roi_npy": str(args.roi_npy),
        "geometry81_npy": str(args.geometry81_npy),
        "fps": float(args.fps),
        "scale": float(args.scale),
        "mirror_zero_over_line_24": bool(args.mirror_zero_over_line_24),
        "mirror_zero_over_line_4_22": bool(args.mirror_zero_over_line_4_22),
        "preview_frame": int(args.preview_frame),
        "silent_mp4": str(silent_mp4),
        "audio_mp4": str(audio_mp4) if args.wav_path is not None else None,
        "mask_preview_png": str(args.out_dir / "outerlip_lasso_mask_preview.png"),
        "preview_png": str(preview_png),
        "mirror_distance_px": mirror_distance,
        "frames": int(len(roi_seq)),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
