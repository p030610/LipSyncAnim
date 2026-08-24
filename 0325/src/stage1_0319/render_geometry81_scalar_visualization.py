from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .topology import MouthTopology


RUN_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a geometry81 sequence with mouth vertices and teeth scalar timeline.")
    parser.add_argument("--geometry", type=Path, required=True, help="Numpy array shaped [T, 81].")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=str, required=True)
    parser.add_argument("--title", type=str, default="geometry81 scalar visualization")
    parser.add_argument("--note", type=str, default="")
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--grid-samples", type=int, default=12)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    if path.exists():
        return path
    candidate = RUN_ROOT / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(path)


def output_dir(path: Path) -> Path:
    return path if path.is_absolute() else RUN_ROOT / path


def load_geometry(path: Path) -> tuple[np.ndarray, np.ndarray]:
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] < 81:
        raise ValueError(f"Expected [T, >=81] geometry, got {arr.shape}")
    coords = arr[:, :80].reshape(arr.shape[0], 40, 2)
    teeth = np.clip(arr[:, 80], 0.0, 1.0)
    return coords, teeth


def transform_points(pts: np.ndarray, center: np.ndarray, scale: float, offset: tuple[int, int]) -> np.ndarray:
    out = (pts.astype(np.float32) - center) * scale
    out[:, 0] += offset[0]
    out[:, 1] += offset[1]
    return out


def geometry_transform(coords: np.ndarray, panel_w: int, panel_h: int, margin: int = 80) -> tuple[np.ndarray, float]:
    flat = coords.reshape(-1, 2)
    min_xy = flat.min(axis=0)
    max_xy = flat.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-6)
    scale = min((panel_w - 2 * margin) / span[0], (panel_h - 2 * margin) / span[1])
    center = ((min_xy + max_xy) / 2.0).astype(np.float32)
    return center, float(scale)


def draw_edges(img: np.ndarray, pts: np.ndarray, edges: list[tuple[int, int]], color: tuple[int, int, int], thickness: int) -> None:
    for i, j in edges:
        p1 = tuple(np.rint(pts[i]).astype(int))
        p2 = tuple(np.rint(pts[j]).astype(int))
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def draw_mouth_panel(
    img: np.ndarray,
    coords: np.ndarray,
    frame_idx: int,
    total_frames: int,
    teeth_value: float,
    topo: MouthTopology,
    center: np.ndarray,
    scale: float,
    panel: tuple[int, int, int, int],
    title: str,
) -> None:
    x0, y0, w, h = panel
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (30, 24, 22), -1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (72, 58, 50), 1)

    pts = transform_points(coords, center, scale, (x0 + w // 2, y0 + h // 2 + 24))
    draw_edges(img, pts, topo.outer_loop, (226, 151, 72), 2)
    draw_edges(img, pts, topo.inner_loop, (144, 215, 101), 2)
    draw_edges(img, pts, topo.cross_edges, (90, 150, 235), 1)
    for idx, (x, y) in enumerate(pts):
        cv2.circle(img, (int(round(x)), int(round(y))), 3, (235, 235, 235), -1, cv2.LINE_AA)
        if idx % 2 == 0:
            cv2.putText(img, str(idx), (int(round(x)) + 4, int(round(y)) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (175, 175, 175), 1, cv2.LINE_AA)

    cv2.putText(img, title, (x0 + 18, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (238, 238, 238), 2, cv2.LINE_AA)
    cv2.putText(img, "outer lip", (x0 + 18, y0 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (226, 151, 72), 1, cv2.LINE_AA)
    cv2.putText(img, "inner lip", (x0 + 102, y0 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (144, 215, 101), 1, cv2.LINE_AA)
    cv2.putText(img, "cross edges", (x0 + 184, y0 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 150, 235), 1, cv2.LINE_AA)
    cv2.putText(img, f"frame {frame_idx + 1:03d}/{total_frames:03d}", (x0 + 18, y0 + h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (205, 205, 205), 1, cv2.LINE_AA)
    cv2.putText(img, f"teeth scalar {teeth_value:.4f}", (x0 + w - 230, y0 + h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (105, 190, 255), 1, cv2.LINE_AA)


def draw_scalar_panel(
    img: np.ndarray,
    teeth: np.ndarray,
    frame_idx: int,
    panel: tuple[int, int, int, int],
    note: str,
) -> None:
    x0, y0, w, h = panel
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (30, 24, 22), -1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (72, 58, 50), 1)
    cv2.putText(img, "Independent teeth scalar", (x0 + 18, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (238, 238, 238), 2, cv2.LINE_AA)
    cv2.putText(img, f"current: {float(teeth[frame_idx]):.4f}", (x0 + 18, y0 + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (95, 190, 255), 2, cv2.LINE_AA)

    plot_x0, plot_y0 = x0 + 40, y0 + 92
    plot_w, plot_h = w - 80, h - 190
    cv2.rectangle(img, (plot_x0, plot_y0), (plot_x0 + plot_w, plot_y0 + plot_h), (44, 34, 30), -1)
    for i in range(6):
        y = int(plot_y0 + plot_h * i / 5)
        cv2.line(img, (plot_x0, y), (plot_x0 + plot_w, y), (62, 49, 44), 1, cv2.LINE_AA)
    for i in range(5):
        x = int(plot_x0 + plot_w * i / 4)
        cv2.line(img, (x, plot_y0), (x, plot_y0 + plot_h), (55, 44, 40), 1, cv2.LINE_AA)

    xs = np.linspace(plot_x0, plot_x0 + plot_w, len(teeth)).astype(np.int32)
    ys = (plot_y0 + plot_h - np.clip(teeth, 0.0, 1.0) * plot_h).astype(np.int32)
    for i in range(1, len(teeth)):
        cv2.line(img, (int(xs[i - 1]), int(ys[i - 1])), (int(xs[i]), int(ys[i])), (58, 205, 255), 2, cv2.LINE_AA)
    cur_x, cur_y = int(xs[frame_idx]), int(ys[frame_idx])
    cv2.line(img, (cur_x, plot_y0), (cur_x, plot_y0 + plot_h), (85, 95, 255), 1, cv2.LINE_AA)
    cv2.circle(img, (cur_x, cur_y), 6, (70, 220, 255), -1, cv2.LINE_AA)

    cv2.putText(img, "1.0", (plot_x0 - 34, plot_y0 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 175, 175), 1, cv2.LINE_AA)
    cv2.putText(img, "0.0", (plot_x0 - 34, plot_y0 + plot_h + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 175, 175), 1, cv2.LINE_AA)
    stats = f"min={float(teeth.min()):.4f}  max={float(teeth.max()):.4f}  mean={float(teeth.mean()):.4f}  std={float(teeth.std()):.4f}"
    cv2.putText(img, stats, (x0 + 18, y0 + h - 68), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
    if note:
        cv2.putText(img, note[:90], (x0 + 18, y0 + h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (110, 150, 255), 1, cv2.LINE_AA)


def make_frame(
    coords: np.ndarray,
    teeth: np.ndarray,
    frame_idx: int,
    topo: MouthTopology,
    center: np.ndarray,
    scale: float,
    width: int,
    height: int,
    title: str,
    note: str,
) -> np.ndarray:
    img = np.full((height, width, 3), (18, 14, 12), dtype=np.uint8)
    margin = 18
    left_w = int(width * 0.57) - margin
    right_w = width - left_w - margin * 3
    panel_h = height - 2 * margin
    draw_mouth_panel(img, coords[frame_idx], frame_idx, len(coords), float(teeth[frame_idx]), topo, center, scale, (margin, margin, left_w, panel_h), title)
    draw_scalar_panel(img, teeth, frame_idx, (left_w + 2 * margin, margin, right_w, panel_h), note)
    return img


def write_video(frames: list[np.ndarray], path: Path, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {path}")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def mux_audio(silent_video: Path, wav_path: Path, output_video: Path) -> bool:
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(silent_video),
        "-i",
        str(wav_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(output_video),
    ]
    try:
        subprocess.run(cmd, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False
    return True


def main() -> None:
    args = parse_args()
    geometry_path = resolve(args.geometry)
    out_dir = output_dir(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coords, teeth = load_geometry(geometry_path)

    topo = MouthTopology()
    panel_w = int(args.width * 0.57) - 18
    center, scale = geometry_transform(coords, panel_w=panel_w, panel_h=args.height - 36)
    frames = [
        make_frame(coords, teeth, i, topo, center, scale, args.width, args.height, args.title, args.note)
        for i in range(len(coords))
    ]

    silent_path = out_dir / f"{args.prefix}_silent.mp4"
    with_audio_path = out_dir / f"{args.prefix}_with_audio.mp4"
    grid_path = out_dir / f"{args.prefix}_grid.png"
    write_video(frames, silent_path, fps=float(args.fps))

    if args.wav_path is not None:
        mux_audio(silent_path, resolve(args.wav_path), with_audio_path)

    sample_indices = np.linspace(0, len(frames) - 1, num=min(args.grid_samples, len(frames)), dtype=np.int64)
    thumbs = [cv2.resize(frames[int(i)], (args.width // 2, args.height // 2), interpolation=cv2.INTER_AREA) for i in sample_indices]
    cols = 3
    rows = int(np.ceil(len(thumbs) / cols))
    grid = np.full((rows * args.height // 2, cols * args.width // 2, 3), (18, 14, 12), dtype=np.uint8)
    for idx, thumb in enumerate(thumbs):
        r, c = divmod(idx, cols)
        y0, x0 = r * thumb.shape[0], c * thumb.shape[1]
        grid[y0 : y0 + thumb.shape[0], x0 : x0 + thumb.shape[1]] = thumb
    cv2.imwrite(str(grid_path), grid)

    print(f"geometry={geometry_path}")
    print(f"frames={len(frames)} fps={args.fps}")
    print(f"teeth_min={float(teeth.min()):.6f} teeth_max={float(teeth.max()):.6f} teeth_mean={float(teeth.mean()):.6f}")
    print(f"silent_video={silent_path}")
    if with_audio_path.exists():
        print(f"with_audio_video={with_audio_path}")
    print(f"grid={grid_path}")


if __name__ == "__main__":
    main()
