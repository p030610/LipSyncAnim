from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .topology import MouthTopology


RUN_ROOT = Path(__file__).resolve().parents[2]
PAT_LANDMARK = re.compile(r"^crop_f(?P<frame>\d+)_p\d+_mask\.npy$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render GT vs predicted geometry81 comparison with teeth scalar timeline.")
    parser.add_argument("--pred-geometry", type=Path, required=True, help="Predicted geometry81 sequence, shaped [T, 81].")
    parser.add_argument("--gt-dir", type=Path, required=True, help="Directory containing GT crop_f*_p*_mask.npy files.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=str, default="gt_pred_geometry81_compare")
    parser.add_argument("--title", type=str, default="A3_arch + independent teeth scalar vs GT")
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--grid-samples", type=int, default=12)
    parser.add_argument("--no-flip-y", action="store_true", help="Disable y-axis flip for landmark drawing.")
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


def load_pred(path: Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] < 81:
        raise ValueError(f"Expected predicted geometry [T, >=81], got {arr.shape}")
    return arr[:, :81].astype(np.float32)


def load_gt(gt_dir: Path, total_frames: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    gt = np.full((total_frames, 81), np.nan, dtype=np.float32)
    for path in sorted(gt_dir.glob("crop_f*_p*_mask.npy")):
        match = PAT_LANDMARK.match(path.name)
        if match is None:
            continue
        frame_idx = int(match.group("frame"))
        if 0 <= frame_idx < total_frames:
            arr = np.load(path).astype(np.float32).reshape(-1)
            if arr.shape[0] >= 81:
                gt[frame_idx] = arr[:81]
    valid = np.isfinite(gt[:, 0])
    missing = [int(i) for i in np.where(~valid)[0]]
    return gt, valid, missing


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if float(a.std()) < 1e-12 or float(b.std()) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def compute_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> dict[str, object]:
    pred_v = pred[valid]
    gt_v = gt[valid]
    coord_diff = pred_v[:, :80] - gt_v[:, :80]
    teeth_diff = pred_v[:, 80] - gt_v[:, 80]
    per_frame_coord_mse = np.mean(coord_diff.reshape(len(pred_v), 40, 2) ** 2, axis=(1, 2))
    return {
        "frames_total": int(len(pred)),
        "frames_with_gt": int(valid.sum()),
        "frames_missing_gt": int((~valid).sum()),
        "coord_mse": float(np.mean(coord_diff**2)) if len(pred_v) else float("nan"),
        "coord_mae": float(np.mean(np.abs(coord_diff))) if len(pred_v) else float("nan"),
        "per_frame_coord_mse_mean": float(np.mean(per_frame_coord_mse)) if len(pred_v) else float("nan"),
        "per_frame_coord_mse_max": float(np.max(per_frame_coord_mse)) if len(pred_v) else float("nan"),
        "teeth_mae": float(np.mean(np.abs(teeth_diff))) if len(pred_v) else float("nan"),
        "teeth_mse": float(np.mean(teeth_diff**2)) if len(pred_v) else float("nan"),
        "teeth_corr": pearson(pred_v[:, 80], gt_v[:, 80]) if len(pred_v) else float("nan"),
        "pred_teeth_mean": float(np.mean(pred_v[:, 80])) if len(pred_v) else float("nan"),
        "gt_teeth_mean": float(np.mean(gt_v[:, 80])) if len(pred_v) else float("nan"),
    }


def geometry_transform(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, panel_w: int, panel_h: int, margin: int = 76) -> tuple[np.ndarray, float]:
    coords = [pred[:, :80].reshape(len(pred), 40, 2)]
    if valid.any():
        coords.append(gt[valid, :80].reshape(int(valid.sum()), 40, 2))
    flat = np.concatenate([c.reshape(-1, 2) for c in coords], axis=0)
    min_xy = np.nanmin(flat, axis=0)
    max_xy = np.nanmax(flat, axis=0)
    span = np.maximum(max_xy - min_xy, 1e-6)
    scale = min((panel_w - 2 * margin) / span[0], (panel_h - 2 * margin) / span[1])
    center = ((min_xy + max_xy) / 2.0).astype(np.float32)
    return center, float(scale)


def transform_points(pts: np.ndarray, center: np.ndarray, scale: float, offset: tuple[int, int], flip_y: bool) -> np.ndarray:
    rel = pts.astype(np.float32) - center
    out = np.empty_like(rel)
    out[:, 0] = rel[:, 0] * scale + offset[0]
    out[:, 1] = (-rel[:, 1] if flip_y else rel[:, 1]) * scale + offset[1]
    return out


def draw_edges(img: np.ndarray, pts: np.ndarray, edges: list[tuple[int, int]], color: tuple[int, int, int], thickness: int) -> None:
    for i, j in edges:
        p1 = tuple(np.rint(pts[i]).astype(int))
        p2 = tuple(np.rint(pts[j]).astype(int))
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def draw_geometry(
    img: np.ndarray,
    coords: np.ndarray | None,
    panel: tuple[int, int, int, int],
    center: np.ndarray,
    scale: float,
    topo: MouthTopology,
    title: str,
    color_outer: tuple[int, int, int],
    color_inner: tuple[int, int, int],
    flip_y: bool,
    subtitle: str = "",
) -> None:
    x0, y0, w, h = panel
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (28, 24, 22), -1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (74, 64, 58), 1)
    cv2.putText(img, title, (x0 + 18, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (238, 238, 238), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(img, subtitle, (x0 + 18, y0 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 185, 185), 1, cv2.LINE_AA)
    if coords is None:
        cv2.putText(img, "GT missing", (x0 + w // 2 - 92, y0 + h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 110, 240), 2, cv2.LINE_AA)
        return
    pts = transform_points(coords, center, scale, (x0 + w // 2, y0 + h // 2 + 26), flip_y)
    draw_edges(img, pts, topo.outer_loop, color_outer, 2)
    draw_edges(img, pts, topo.inner_loop, color_inner, 2)
    draw_edges(img, pts, topo.cross_edges, (95, 150, 235), 1)
    for x, y in pts:
        cv2.circle(img, (int(round(x)), int(round(y))), 3, (235, 235, 235), -1, cv2.LINE_AA)


def draw_overlay(
    img: np.ndarray,
    gt_coords: np.ndarray | None,
    pred_coords: np.ndarray,
    panel: tuple[int, int, int, int],
    center: np.ndarray,
    scale: float,
    topo: MouthTopology,
    flip_y: bool,
    coord_mse: float | None,
) -> None:
    x0, y0, w, h = panel
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (28, 24, 22), -1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (74, 64, 58), 1)
    cv2.putText(img, "Overlay", (x0 + 18, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (238, 238, 238), 2, cv2.LINE_AA)
    cv2.putText(img, "GT green / Pred magenta", (x0 + 18, y0 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 185, 185), 1, cv2.LINE_AA)
    if coord_mse is not None:
        cv2.putText(img, f"coord MSE/frame {coord_mse:.6f}", (x0 + 18, y0 + h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
    pred_pts = transform_points(pred_coords, center, scale, (x0 + w // 2, y0 + h // 2 + 26), flip_y)
    if gt_coords is not None:
        gt_pts = transform_points(gt_coords, center, scale, (x0 + w // 2, y0 + h // 2 + 26), flip_y)
        draw_edges(img, gt_pts, topo.all_edges, (90, 225, 120), 2)
        for p, q in zip(gt_pts, pred_pts):
            cv2.line(img, tuple(np.rint(p).astype(int)), tuple(np.rint(q).astype(int)), (80, 90, 120), 1, cv2.LINE_AA)
    draw_edges(img, pred_pts, topo.all_edges, (225, 90, 215), 2)


def draw_scalar_plot(
    img: np.ndarray,
    pred_teeth: np.ndarray,
    gt_teeth: np.ndarray,
    valid: np.ndarray,
    frame_idx: int,
    panel: tuple[int, int, int, int],
    metrics: dict[str, object],
) -> None:
    x0, y0, w, h = panel
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (28, 24, 22), -1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (74, 64, 58), 1)
    cv2.putText(img, "Teeth scalar timeline", (x0 + 18, y0 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (238, 238, 238), 2, cv2.LINE_AA)
    pred_now = float(pred_teeth[frame_idx])
    if valid[frame_idx]:
        gt_now = float(gt_teeth[frame_idx])
        err_now = abs(pred_now - gt_now)
        now_text = f"frame {frame_idx:03d} | pred={pred_now:.3f} gt={gt_now:.3f} abs_err={err_now:.3f}"
    else:
        now_text = f"frame {frame_idx:03d} | pred={pred_now:.3f} gt=missing"
    cv2.putText(img, now_text, (x0 + 18, y0 + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (215, 215, 215), 1, cv2.LINE_AA)

    plot_x0, plot_y0 = x0 + 44, y0 + 90
    plot_w, plot_h = w - 88, h - 142
    cv2.rectangle(img, (plot_x0, plot_y0), (plot_x0 + plot_w, plot_y0 + plot_h), (43, 36, 32), -1)
    for i in range(6):
        y = int(plot_y0 + plot_h * i / 5)
        cv2.line(img, (plot_x0, y), (plot_x0 + plot_w, y), (64, 54, 49), 1, cv2.LINE_AA)
    xs = np.linspace(plot_x0, plot_x0 + plot_w, len(pred_teeth)).astype(np.int32)
    pred_y = (plot_y0 + plot_h - np.clip(pred_teeth, 0.0, 1.0) * plot_h).astype(np.int32)
    for i in range(1, len(pred_teeth)):
        cv2.line(img, (int(xs[i - 1]), int(pred_y[i - 1])), (int(xs[i]), int(pred_y[i])), (65, 210, 255), 2, cv2.LINE_AA)
    valid_idx = np.where(valid)[0]
    if len(valid_idx) > 1:
        gt_y_float = plot_y0 + plot_h - np.clip(gt_teeth[valid_idx], 0.0, 1.0) * plot_h
        gt_y_by_frame = {int(frame): int(round(y)) for frame, y in zip(valid_idx, gt_y_float)}
        for a, b in zip(valid_idx[:-1], valid_idx[1:]):
            if b == a + 1:
                cv2.line(img, (int(xs[a]), gt_y_by_frame[int(a)]), (int(xs[b]), gt_y_by_frame[int(b)]), (90, 225, 120), 2, cv2.LINE_AA)
    cur_x = int(xs[frame_idx])
    cv2.line(img, (cur_x, plot_y0), (cur_x, plot_y0 + plot_h), (95, 105, 255), 1, cv2.LINE_AA)
    cv2.circle(img, (cur_x, int(pred_y[frame_idx])), 5, (65, 210, 255), -1, cv2.LINE_AA)
    if valid[frame_idx]:
        gt_y_now = int(plot_y0 + plot_h - np.clip(gt_teeth[frame_idx], 0.0, 1.0) * plot_h)
        cv2.circle(img, (cur_x, gt_y_now), 5, (90, 225, 120), -1, cv2.LINE_AA)

    cv2.putText(img, "pred", (x0 + w - 180, y0 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (65, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "gt", (x0 + w - 110, y0 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 225, 120), 1, cv2.LINE_AA)
    stat = f"coord_mse={metrics['coord_mse']:.6f} | teeth_mae={metrics['teeth_mae']:.4f} | teeth_corr={metrics['teeth_corr']:.4f} | GT frames={metrics['frames_with_gt']}/{metrics['frames_total']}"
    cv2.putText(img, stat, (x0 + 18, y0 + h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (215, 215, 215), 1, cv2.LINE_AA)


def make_frame(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    frame_idx: int,
    topo: MouthTopology,
    center: np.ndarray,
    scale: float,
    width: int,
    height: int,
    title: str,
    flip_y: bool,
    metrics: dict[str, object],
) -> np.ndarray:
    img = np.full((height, width, 3), (18, 14, 12), dtype=np.uint8)
    margin = 18
    header_h = 70
    cv2.putText(img, title, (margin, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (242, 242, 242), 2, cv2.LINE_AA)
    cv2.putText(img, "A3_arch geometry + independent teeth scalar regression", (margin, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 180, 210), 1, cv2.LINE_AA)
    top_y = header_h + margin
    top_h = int(height * 0.61)
    panel_w = (width - margin * 4) // 3
    gt_coords = gt[frame_idx, :80].reshape(40, 2) if valid[frame_idx] else None
    pred_coords = pred[frame_idx, :80].reshape(40, 2)
    gt_teeth = float(gt[frame_idx, 80]) if valid[frame_idx] else None
    pred_teeth = float(pred[frame_idx, 80])
    draw_geometry(
        img,
        gt_coords,
        (margin, top_y, panel_w, top_h),
        center,
        scale,
        topo,
        "GT geometry81",
        (226, 151, 72),
        (90, 225, 120),
        flip_y,
        subtitle="" if gt_teeth is None else f"teeth={gt_teeth:.3f}",
    )
    draw_geometry(
        img,
        pred_coords,
        (margin * 2 + panel_w, top_y, panel_w, top_h),
        center,
        scale,
        topo,
        "Pred geometry81",
        (226, 151, 72),
        (65, 210, 255),
        flip_y,
        subtitle=f"teeth={pred_teeth:.3f}",
    )
    coord_mse = None
    if gt_coords is not None:
        coord_mse = float(np.mean((pred[frame_idx, :80] - gt[frame_idx, :80]) ** 2))
    draw_overlay(
        img,
        gt_coords,
        pred_coords,
        (margin * 3 + panel_w * 2, top_y, panel_w, top_h),
        center,
        scale,
        topo,
        flip_y,
        coord_mse,
    )
    bottom_y = top_y + top_h + margin
    draw_scalar_plot(
        img,
        pred[:, 80],
        gt[:, 80],
        valid,
        frame_idx,
        (margin, bottom_y, width - margin * 2, height - bottom_y - margin),
        metrics,
    )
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
    pred_path = resolve(args.pred_geometry)
    gt_dir = resolve(args.gt_dir)
    out_dir = output_dir(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = load_pred(pred_path)
    gt, valid, missing = load_gt(gt_dir, total_frames=len(pred))
    metrics = compute_metrics(pred, gt, valid)
    center, scale = geometry_transform(pred, gt, valid, panel_w=(args.width - 18 * 4) // 3, panel_h=int(args.height * 0.61))
    topo = MouthTopology()
    flip_y = not args.no_flip_y
    frames = [
        make_frame(pred, gt, valid, i, topo, center, scale, args.width, args.height, args.title, flip_y, metrics)
        for i in range(len(pred))
    ]

    silent_path = out_dir / f"{args.prefix}_silent.mp4"
    with_audio_path = out_dir / f"{args.prefix}_with_audio.mp4"
    grid_path = out_dir / f"{args.prefix}_grid.png"
    summary_path = out_dir / f"{args.prefix}_summary.json"
    write_video(frames, silent_path, fps=float(args.fps))
    if args.wav_path is not None:
        mux_audio(silent_path, resolve(args.wav_path), with_audio_path)

    sample_indices = np.linspace(0, len(frames) - 1, num=min(args.grid_samples, len(frames)), dtype=np.int64)
    thumb_w, thumb_h = args.width // 2, args.height // 2
    thumbs = [cv2.resize(frames[int(i)], (thumb_w, thumb_h), interpolation=cv2.INTER_AREA) for i in sample_indices]
    cols = 2
    rows = int(np.ceil(len(thumbs) / cols))
    grid = np.full((rows * thumb_h, cols * thumb_w, 3), (18, 14, 12), dtype=np.uint8)
    for idx, thumb in enumerate(thumbs):
        r, c = divmod(idx, cols)
        y0, x0 = r * thumb_h, c * thumb_w
        grid[y0 : y0 + thumb_h, x0 : x0 + thumb_w] = thumb
    cv2.imwrite(str(grid_path), grid)

    summary = {
        "pred_geometry": str(pred_path),
        "gt_dir": str(gt_dir),
        "silent_video": str(silent_path),
        "with_audio_video": str(with_audio_path) if with_audio_path.exists() else None,
        "grid": str(grid_path),
        "flip_y": bool(flip_y),
        "missing_gt_frames": missing,
        **metrics,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
