from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

PROJECT_ROOT = Path("/home/ser/Wav2vec2.0")
SCALE = 1.20
OUT_DIR = PROJECT_ROOT / "0506_image_editing/mirror_zero_line422_range_preview/outputs/fixed10_roi_lip_skin_split_s120"
PRED_ROI_NPY = PROJECT_ROOT / "0409_roionly_quality_plus/compare_ref144_vs_ref192/P8_101_from_P1_33/ref144_out144/P8_101_roionly/pred_roi.npy"
GEOM81_NPY = PROJECT_ROOT / "0409_roionly_quality_plus/fresh_compare_for_user/P8_101_from_P1_33/pred_geometry81_sequence.npy"
FRAME_INDICES = [0, 31, 62, 92, 123, 154, 185, 215, 246, 277]

MANUAL_OUTER_CONTOUR_IDXS = [0, 22, 23, 24, 38, 25, 35, 33, 37, 30, 3, 12, 19, 15, 17, 7, 20, 6, 5, 4]
MANUAL_INNER_CONTOUR_IDXS = [1, 29, 28, 27, 39, 26, 34, 32, 36, 31, 2, 13, 18, 14, 16, 8, 21, 9, 10, 11]
OUTER_LIP_ORDER = [0, 4, 5, 6, 20, 7, 17, 15, 19, 12, 3, 30, 37, 33, 35, 25, 38, 24, 23, 22]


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


def reflect_point_across_line(point: np.ndarray, line_a: np.ndarray, line_b: np.ndarray) -> np.ndarray:
    ab = line_b - line_a
    denom = float(np.dot(ab, ab))
    if denom < 1e-8:
        return point.copy()
    t = float(np.dot(point - line_a, ab) / denom)
    foot = line_a + t * ab
    return (2.0 * foot - point).astype(np.float32)


def build_locked_mask(points40: np.ndarray, roi_shape: tuple[int, int], scale: float = SCALE) -> np.ndarray:
    canvas_pts = transform_points_to_canvas(points40, roi_shape[0])
    outer = canvas_pts[OUTER_LIP_ORDER].astype(np.float32).copy()
    outer[0] = reflect_point_across_line(canvas_pts[0], canvas_pts[4], canvas_pts[22])
    center = outer.mean(axis=0, keepdims=True)
    poly = center + (outer - center) * float(scale)
    poly_i = np.round(poly).astype(np.int32)
    mask = np.zeros(roi_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [poly_i], 255)
    return mask > 0


def build_lip_masks(points40: np.ndarray, canvas_size: int) -> tuple[np.ndarray, np.ndarray]:
    pts = transform_points_to_canvas(points40, canvas_size)
    outer = np.round(pts[MANUAL_OUTER_CONTOUR_IDXS]).astype(np.int32)
    inner = np.round(pts[MANUAL_INNER_CONTOUR_IDXS]).astype(np.int32)
    outer_mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    inner_mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    cv2.fillPoly(outer_mask, [outer], 255)
    cv2.fillPoly(inner_mask, [inner], 255)
    lip_fill = (outer_mask > 0) & (~(inner_mask > 0))
    lip_protect = binary_dilation(lip_fill, iterations=2, border_value=0)
    return lip_fill, lip_protect


def roi_bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        h, w = mask.shape
        return 0, 0, h, w
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def trim_roi_top_bottom(pred_roi: np.ndarray, roi_mask: np.ndarray, top: int = 3, bottom: int = 3) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    y0, x0, y1, x1 = roi_bbox_from_mask(roi_mask)
    y0t = min(max(0, y0 + top), pred_roi.shape[0] - 1)
    y1t = max(y0t + 1, min(pred_roi.shape[0], y1 - bottom))
    return pred_roi[y0t:y1t, x0:x1], (y0t, x0, y1t, x1)


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    out = image.copy().astype(np.float32)
    tint = np.array(color, dtype=np.float32)
    out[mask] = out[mask] * (1.0 - alpha) + tint * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def make_panel(roi: np.ndarray, locked_overlay: np.ndarray, lip_overlay: np.ndarray, skin_overlay: np.ndarray, title: str) -> np.ndarray:
    panels = [("roi", roi), ("locked_range", locked_overlay), ("lip_zone", lip_overlay), ("skin_zone", skin_overlay)]
    margin = 16
    header = 42
    h, w = roi.shape[:2]
    sheet = Image.new("RGB", (margin * (len(panels) + 1) + w * len(panels), header + margin * 2 + h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 10), title, fill=(235, 235, 235))
    for i, (label, panel) in enumerate(panels):
        x = margin + i * (w + margin)
        sheet.paste(Image.fromarray(panel), (x, header + margin))
        draw.text((x, header - 18), label, fill=(220, 220, 220))
    return np.asarray(sheet)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_roi_seq = np.load(PRED_ROI_NPY).astype(np.uint8)
    geom81 = np.load(GEOM81_NPY).astype(np.float32)

    for frame_idx in FRAME_INDICES:
        pred_roi = pred_roi_seq[frame_idx]
        roi_mask = pred_roi.max(axis=2) > 12
        trimmed_roi, trim_box = trim_roi_top_bottom(pred_roi, roi_mask, top=3, bottom=3)

        points40 = geom81[frame_idx, :80].reshape(40, 2)
        locked_mask_full = build_locked_mask(points40, pred_roi.shape[:2], scale=SCALE)
        lip_fill_full, lip_protect_full = build_lip_masks(points40, pred_roi.shape[0])
        y0, x0, y1, x1 = trim_box
        locked_mask = locked_mask_full[y0:y1, x0:x1]
        lip_fill = lip_fill_full[y0:y1, x0:x1]
        lip_protect = lip_protect_full[y0:y1, x0:x1]

        if locked_mask.shape[:2] != trimmed_roi.shape[:2]:
            new_size = (trimmed_roi.shape[1], trimmed_roi.shape[0])
            locked_mask = np.asarray(Image.fromarray((locked_mask.astype(np.uint8) * 255)).resize(new_size, Image.Resampling.NEAREST)) > 0
            lip_fill = np.asarray(Image.fromarray((lip_fill.astype(np.uint8) * 255)).resize(new_size, Image.Resampling.NEAREST)) > 0
            lip_protect = np.asarray(Image.fromarray((lip_protect.astype(np.uint8) * 255)).resize(new_size, Image.Resampling.NEAREST)) > 0

        lip_zone = locked_mask & lip_protect
        skin_zone = locked_mask & (~lip_protect)

        locked_overlay = overlay_mask(trimmed_roi, locked_mask, (255, 120, 20))
        lip_overlay = overlay_mask(trimmed_roi, lip_zone, (255, 60, 60), alpha=0.60)
        skin_overlay = overlay_mask(trimmed_roi, skin_zone, (0, 220, 255), alpha=0.60)
        panel = make_panel(trimmed_roi, locked_overlay, lip_overlay, skin_overlay, title=f"frame{frame_idx:03d} lip-skin split s120")
        Image.fromarray(panel).save(OUT_DIR / f"frame{frame_idx:03d}_panel.png")
        print(f"frame{frame_idx:03d}")


if __name__ == "__main__":
    main()
