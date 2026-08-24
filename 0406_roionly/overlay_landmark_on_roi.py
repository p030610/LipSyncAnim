from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "0404_landmark_teacherembed" / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "0404_landmark_teacherembed" / "src"))

from stage1_0319.topology import MouthTopology


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay predicted landmarks on predicted ROI video.")
    parser.add_argument("--roi-npy", type=Path, required=True)
    parser.add_argument("--geometry81-npy", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--draw-indices", action="store_true")
    parser.add_argument("--preview-frame", type=int, default=0)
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


def draw_overlay(roi_frame: np.ndarray, points: np.ndarray, topo: MouthTopology, draw_indices: bool = False) -> np.ndarray:
    canvas = roi_frame.copy()
    pts = transform_points_to_canvas(points, roi_frame.shape[0])
    for i, j in topo.outer_loop:
        p1 = tuple(np.round(pts[i]).astype(int))
        p2 = tuple(np.round(pts[j]).astype(int))
        cv2.line(canvas, p1, p2, (255, 170, 40), 1, lineType=cv2.LINE_AA)
    for i, j in topo.inner_loop:
        p1 = tuple(np.round(pts[i]).astype(int))
        p2 = tuple(np.round(pts[j]).astype(int))
        cv2.line(canvas, p1, p2, (40, 255, 120), 1, lineType=cv2.LINE_AA)
    for i, j in topo.cross_edges:
        p1 = tuple(np.round(pts[i]).astype(int))
        p2 = tuple(np.round(pts[j]).astype(int))
        cv2.line(canvas, p1, p2, (80, 160, 255), 1, lineType=cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(canvas, (int(round(x)), int(round(y))), 2, (255, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (int(round(x)), int(round(y))), 1, (18, 18, 18), thickness=-1, lineType=cv2.LINE_AA)
    if draw_indices:
        for idx, (x, y) in enumerate(pts):
            anchor = (int(round(x)) + 2, int(round(y)) - 2)
            cv2.putText(canvas, str(idx), anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, str(idx), anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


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

    topo = MouthTopology()
    h, w = roi_seq.shape[1:3]
    silent_mp4 = args.out_dir / "roi_landmark_overlay_silent.mp4"
    audio_mp4 = args.out_dir / "roi_landmark_overlay_with_audio.mp4"
    writer = cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (w * 2, h))

    preview_png = args.out_dir / "landmark_indices_preview.png"
    for frame_idx, (roi_frame, geo) in enumerate(zip(roi_seq, geometry81)):
        points = geo[:80].reshape(40, 2)
        overlay = draw_overlay(roi_frame, points, topo, draw_indices=args.draw_indices)
        composed = np.concatenate([roi_frame, overlay], axis=1)
        writer.write(cv2.cvtColor(composed, cv2.COLOR_RGB2BGR))
        if frame_idx == int(args.preview_frame):
            cv2.imwrite(str(preview_png), cv2.cvtColor(composed, cv2.COLOR_RGB2BGR))
    writer.release()

    if args.wav_path is not None:
        mux_audio(silent_mp4, args.wav_path, audio_mp4)

    summary = {
        "roi_npy": str(args.roi_npy),
        "geometry81_npy": str(args.geometry81_npy),
        "fps": float(args.fps),
        "draw_indices": bool(args.draw_indices),
        "preview_frame": int(args.preview_frame),
        "silent_mp4": str(silent_mp4),
        "audio_mp4": str(audio_mp4) if args.wav_path is not None else None,
        "preview_png": str(preview_png),
        "frames": int(len(roi_seq)),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
