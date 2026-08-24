from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "0406_face") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "0406_face"))

from infer_face_from_roionly import sorted_masked_frames
from multimodal_embedding.fullface_compositor_utils import load_rgb
from precompute_training_assets import build_roi_lookup, extract_precise_hole_mask, find_coord_meta


OUTER_LIP_ORDER = [0, 4, 5, 6, 20, 7, 17, 15, 19, 12, 3, 30, 37, 33, 35, 25, 38, 24, 23, 22]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export lasso foreground assets and ROI stats.")
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--base-video-id", type=str, default="P8_101")
    parser.add_argument("--frame-idx", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--scale", type=float, default=1.18)
    parser.add_argument("--mirror-zero-over-line-4-22", action="store_true")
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


def build_lasso_mask(
    points40: np.ndarray,
    image_size: int,
    scale: float,
    mirror_zero_over_line_422: bool,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    canvas_pts = transform_points_to_canvas(points40, image_size)
    outer = canvas_pts[OUTER_LIP_ORDER].astype(np.float32).copy()
    mirror_distance = None
    if mirror_zero_over_line_422:
        reflected_zero, mirror_distance = reflect_point_across_line(canvas_pts[0], canvas_pts[4], canvas_pts[22])
        outer[0] = reflected_zero
    center = outer.mean(axis=0, keepdims=True)
    poly = center + (outer - center) * float(scale)
    poly_i = np.round(poly).astype(np.int32)
    mask = np.zeros((image_size, image_size), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_i], 255)
    return mask > 0, poly_i, mirror_distance


def build_direct_paste(original: np.ndarray, pred_roi: np.ndarray, roi_mask: np.ndarray, cx: int, cy: int) -> np.ndarray:
    out = original.copy()
    rh, rw = pred_roi.shape[:2]
    x0 = cx - rh // 2
    y0 = cy - rw // 2
    x1 = x0 + rh
    y1 = y0 + rw
    xx0 = max(0, x0)
    yy0 = max(0, y0)
    xx1 = min(out.shape[0], x1)
    yy1 = min(out.shape[1], y1)
    if xx1 <= xx0 or yy1 <= yy0:
        return out
    sx0 = xx0 - x0
    sy0 = yy0 - y0
    sx1 = sx0 + (xx1 - xx0)
    sy1 = sy0 + (yy1 - yy0)
    patch = pred_roi[sx0:sx1, sy0:sy1]
    patch_mask = roi_mask[sx0:sx1, sy0:sy1]
    region = out[xx0:xx1, yy0:yy1]
    region[patch_mask] = patch[patch_mask]
    out[xx0:xx1, yy0:yy1] = region
    return out


def bbox_stats(mask: np.ndarray) -> dict[str, int | float]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return {"count": 0, "x0": 0, "y0": 0, "x1": 0, "y1": 0, "width": 0, "height": 0}
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return {
        "count": int(len(ys)),
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "width": int(x1 - x0),
        "height": int(y1 - y0),
    }


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pred_roi_npy = args.result_root / "stage2_roionly" / "stage3_roionly" / f"{args.base_video_id}_roionly" / "pred_roi.npy"
    geometry81_npy = args.result_root / "stage2_roionly" / "pred_geometry81_sequence.npy"
    roi_seq = np.load(pred_roi_npy).astype(np.uint8)
    geometry81 = np.load(geometry81_npy).astype(np.float32)

    pred_roi = roi_seq[int(args.frame_idx)]
    if pred_roi.shape[0] != args.image_size or pred_roi.shape[1] != args.image_size:
        pred_roi = np.asarray(
            Image.fromarray(pred_roi).resize((args.image_size, args.image_size), Image.Resampling.BICUBIC)
        )
    points40 = geometry81[int(args.frame_idx), :80].reshape(40, 2)

    base_frames = sorted_masked_frames(PROJECT_ROOT / "data/processed/masked_landmark", args.base_video_id)
    masked_path = base_frames[int(args.frame_idx)]
    coord_info = find_coord_meta(PROJECT_ROOT / "mask_coordinates", args.base_video_id)
    if coord_info is None:
        raise FileNotFoundError(f"No mask_coordinates entry for {args.base_video_id}")
    meta_path, rois = coord_info
    roi_lookup = build_roi_lookup(meta_path, rois)
    frame_key = masked_path.stem[:-5] if masked_path.stem.endswith("_mask") else masked_path.stem
    roi_ids = roi_lookup.get(frame_key, [])
    if not roi_ids:
        raise KeyError(f"No roi id for {frame_key}")

    masked_rgb = load_rgb(masked_path)
    original_full = load_rgb(PROJECT_ROOT / "data/processed/masked_landmark" / args.base_video_id / "original" / masked_path.name)
    hole_mask = extract_precise_hole_mask(masked_rgb, rois[roi_ids[0]])
    ys, xs = np.where(hole_mask)
    cx = float((ys.min() + ys.max() + 1) * 0.5)
    cy = float((xs.min() + xs.max() + 1) * 0.5)
    oh, ow = original_full.shape[:2]
    original = np.asarray(Image.fromarray(original_full).resize((args.image_size, args.image_size), Image.Resampling.BICUBIC))
    cx = int(round(cx * (args.image_size / oh)))
    cy = int(round(cy * (args.image_size / ow)))

    roi_mask = pred_roi.max(axis=2) > 12
    lasso_mask, poly_i, mirror_distance = build_lasso_mask(
        points40,
        args.image_size,
        float(args.scale),
        mirror_zero_over_line_422=bool(args.mirror_zero_over_line_4_22),
    )
    lasso_foreground = np.zeros_like(pred_roi)
    lasso_foreground[lasso_mask] = pred_roi[lasso_mask]
    direct_paste_lasso = build_direct_paste(original, lasso_foreground, lasso_mask, cx, cy)

    overlay = pred_roi.copy()
    cv2.polylines(overlay, [poly_i], isClosed=True, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)

    Image.fromarray(original).save(args.out_dir / "original.png")
    Image.fromarray(pred_roi).save(args.out_dir / "pred_roi.png")
    Image.fromarray((roi_mask.astype(np.uint8) * 255)).save(args.out_dir / "pred_roi_mask.png")
    Image.fromarray(overlay).save(args.out_dir / "lasso_overlay.png")
    Image.fromarray((lasso_mask.astype(np.uint8) * 255)).save(args.out_dir / "lasso_mask.png")
    Image.fromarray(lasso_foreground).save(args.out_dir / "lasso_foreground.png")
    Image.fromarray(direct_paste_lasso).save(args.out_dir / "direct_paste_lasso.png")

    roi_stats = bbox_stats(roi_mask)
    lasso_stats = bbox_stats(lasso_mask)
    payload = {
        "result_root": str(args.result_root),
        "base_video_id": args.base_video_id,
        "frame_idx": int(args.frame_idx),
        "scale": float(args.scale),
        "mirror_zero_over_line_4_22": bool(args.mirror_zero_over_line_4_22),
        "mirror_distance_px": mirror_distance,
        "paste_center_x": int(cx),
        "paste_center_y": int(cy),
        "roi_stats": roi_stats,
        "lasso_stats": lasso_stats,
        "lasso_vs_roi_area_ratio": float(lasso_stats["count"] / max(1, roi_stats["count"])),
        "original_png": str(args.out_dir / "original.png"),
        "pred_roi_png": str(args.out_dir / "pred_roi.png"),
        "pred_roi_mask_png": str(args.out_dir / "pred_roi_mask.png"),
        "lasso_overlay_png": str(args.out_dir / "lasso_overlay.png"),
        "lasso_mask_png": str(args.out_dir / "lasso_mask.png"),
        "lasso_foreground_png": str(args.out_dir / "lasso_foreground.png"),
        "direct_paste_lasso_png": str(args.out_dir / "direct_paste_lasso.png"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
