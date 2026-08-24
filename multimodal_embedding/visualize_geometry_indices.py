import argparse
import math
from functools import lru_cache
from pathlib import Path
from typing import List

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANUAL_OUTER_CONTOUR_IDXS = [0, 22, 23, 24, 38, 25, 35, 33, 37, 30, 3, 12, 19, 15, 17, 7, 20, 6, 5, 4]
MANUAL_INNER_CONTOUR_IDXS = [1, 29, 28, 27, 39, 26, 34, 32, 36, 31, 2, 13, 18, 14, 16, 8, 21, 9, 10, 11]


@lru_cache(maxsize=1)
def load_legacy40_to_mediapipe_permutation() -> np.ndarray | None:
    processed_root = PROJECT_ROOT / "data/processed"
    preferred_candidates = [
        processed_root / "actual_views_cdefghi_v5(epoch=500)" / "mediapipe_to_legacy40_permutation.npy",
        processed_root / "actual_views_cdefghi_v4(epoch=300)" / "mediapipe_to_legacy40_permutation.npy",
        processed_root / "actual_views_cdefghi_v3(max_frames=20)" / "mediapipe_to_legacy40_permutation.npy",
        processed_root / "actual_views_cdefghi_v2(k=64)" / "mediapipe_to_legacy40_permutation.npy",
    ]
    candidates = [p for p in preferred_candidates if p.exists()]
    if not candidates and processed_root.exists():
        candidates = sorted(processed_root.rglob("mediapipe_to_legacy40_permutation.npy"))

    for path in candidates:
        try:
            perm = np.load(path).astype(np.int32).reshape(-1)
        except Exception:
            continue
        if perm.size != 40 or len(set(perm.tolist())) != 40:
            continue
        inv = np.empty_like(perm)
        inv[perm] = np.arange(perm.size, dtype=np.int32)
        return inv
    return None


def reorder_points_to_mediapipe_order(pts: np.ndarray) -> np.ndarray:
    inv_perm = load_legacy40_to_mediapipe_permutation()
    if inv_perm is None or pts.shape[0] != 40:
        return pts
    return pts[inv_perm]


def parse_frame_indices(raw: str) -> List[int]:
    values: List[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        values.append(int(token))
    if not values:
        raise ValueError("frame-indices is empty")
    return values


def load_geometry_frames(geometry_path: Path, frame_indices: List[int]) -> np.ndarray:
    array = np.load(geometry_path).astype(np.float32)
    if array.ndim == 1:
        if len(frame_indices) != 1 or frame_indices[0] != 0:
            raise ValueError("Single-frame geometry only supports --frame-indices 0")
        return array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"Unsupported geometry shape: {array.shape}")
    max_idx = array.shape[0] - 1
    bad = [idx for idx in frame_indices if idx < 0 or idx > max_idx]
    if bad:
        raise IndexError(f"Frame indices out of range for {geometry_path}: {bad} (max={max_idx})")
    return array[frame_indices]


def scale_points_to_canvas(pts: np.ndarray, canvas_size: int, top_margin: int = 44) -> np.ndarray:
    finite = np.isfinite(pts).all(axis=1)
    if not finite.any():
        return np.zeros((pts.shape[0], 2), dtype=np.int32)
    valid_pts = pts[finite]
    min_xy = valid_pts.min(axis=0)
    max_xy = valid_pts.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1.0)
    draw_h = max(64, canvas_size - top_margin - 24)
    draw_w = max(64, canvas_size - 24)
    scale = 0.76 * min(draw_w, draw_h) / float(max(span))
    offset = np.array([canvas_size * 0.12, float(top_margin) + 8.0], dtype=np.float32)
    pts_scaled = (pts - min_xy) * scale + offset
    return np.round(pts_scaled).astype(np.int32)


def render_indexed_geometry_panel(
    geometry: np.ndarray,
    canvas_size: int,
    title: str,
    reorder_to_mediapipe: bool,
    draw_loop: bool,
) -> np.ndarray:
    pts = np.asarray(geometry[:80], dtype=np.float32).reshape(40, 2)
    if reorder_to_mediapipe:
        pts = reorder_points_to_mediapipe_order(pts)
    teeth = float(geometry[80]) if geometry.shape[0] > 80 else 0.0

    canvas = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
    cv2.putText(canvas, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "order=" + ("mediapipe" if reorder_to_mediapipe else "stored"),
        (16, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    pts_scaled = scale_points_to_canvas(pts, canvas_size)

    if draw_loop:
        if reorder_to_mediapipe:
            outer = pts_scaled[:20].reshape(-1, 1, 2)
            inner = pts_scaled[20:40].reshape(-1, 1, 2)
            cv2.polylines(canvas, [outer], True, (0, 220, 220), 2, cv2.LINE_AA)
            cv2.polylines(canvas, [inner], True, (0, 220, 0), 2, cv2.LINE_AA)
        else:
            outer = pts_scaled[MANUAL_OUTER_CONTOUR_IDXS].reshape(-1, 1, 2)
            inner = pts_scaled[MANUAL_INNER_CONTOUR_IDXS].reshape(-1, 1, 2)
            cv2.polylines(canvas, [outer], True, (0, 220, 220), 2, cv2.LINE_AA)
            cv2.polylines(canvas, [inner], True, (0, 220, 0), 2, cv2.LINE_AA)

    center = pts_scaled.mean(axis=0)
    for idx, point in enumerate(pts_scaled):
        px, py = int(point[0]), int(point[1])
        color = (255, 255, 255)
        if reorder_to_mediapipe and idx < 20:
            color = (0, 220, 220)
        elif reorder_to_mediapipe and idx >= 20:
            color = (0, 220, 0)
        elif not reorder_to_mediapipe and idx in MANUAL_OUTER_CONTOUR_IDXS:
            color = (0, 220, 220)
        elif not reorder_to_mediapipe and idx in MANUAL_INNER_CONTOUR_IDXS:
            color = (0, 220, 0)
        cv2.circle(canvas, (px, py), 4, color, -1, cv2.LINE_AA)
        dx = 8 if px < center[0] else -28
        dy = -8 if py > center[1] else 16
        label_pos = (int(np.clip(px + dx, 4, canvas_size - 36)), int(np.clip(py + dy, 20, canvas_size - 4)))
        cv2.putText(canvas, str(idx), label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        cv2.putText(canvas, str(idx), label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"teeth={teeth:.2f}",
        (16, canvas_size - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return canvas


def build_grid(panels: List[np.ndarray], columns: int, panel_size: int) -> np.ndarray:
    rows = int(math.ceil(len(panels) / float(columns)))
    grid = np.zeros((rows * panel_size, columns * panel_size, 3), dtype=np.uint8)
    for idx, panel in enumerate(panels):
        row = idx // columns
        col = idx % columns
        y0 = row * panel_size
        x0 = col * panel_size
        grid[y0 : y0 + panel_size, x0 : x0 + panel_size] = panel
    return grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render mouth geometry with vertex indices for manual contour ordering.")
    parser.add_argument("--geometry-path", type=Path, required=True, help="Path to a single geometry .npy or sequence .npy")
    parser.add_argument("--out-path", type=Path, required=True, help="PNG output path")
    parser.add_argument("--frame-indices", type=str, default="0", help="Comma-separated frame indices for sequence input")
    parser.add_argument("--canvas-size", type=int, default=900)
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument("--title-prefix", type=str, default="geom")
    parser.add_argument("--reorder-to-mediapipe", action="store_true", help="Show indices after converting stored order back to mediapipe order")
    parser.add_argument("--draw-loop", action="store_true", help="Draw current loop order on top of the indexed points")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame_indices = parse_frame_indices(args.frame_indices)
    geometry_frames = load_geometry_frames(args.geometry_path, frame_indices)

    panels: List[np.ndarray] = []
    for local_idx, (frame_idx, geometry) in enumerate(zip(frame_indices, geometry_frames)):
        title = f"{args.title_prefix} frame={frame_idx}"
        if len(frame_indices) == 1 and geometry_frames.shape[0] == 1:
            title = args.title_prefix
        panels.append(
            render_indexed_geometry_panel(
                geometry=geometry,
                canvas_size=int(args.canvas_size),
                title=title,
                reorder_to_mediapipe=bool(args.reorder_to_mediapipe),
                draw_loop=bool(args.draw_loop),
            )
        )

    grid = build_grid(panels, max(1, int(args.columns)), int(args.canvas_size))
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(args.out_path), grid)
    if not ok:
        raise RuntimeError(f"Failed to write image: {args.out_path}")
    print(f"Saved indexed geometry debug image: {args.out_path}")


if __name__ == "__main__":
    main()
