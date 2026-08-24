from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes

PROJECT_ROOT = Path("/home/ser/Wav2vec2.0")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "0406_face") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "0406_face"))
if str(PROJECT_ROOT / "0406_roionly") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "0406_roionly"))

from infer_face_from_roionly import sorted_masked_frames
from multimodal_embedding.fullface_compositor_utils import load_rgb
from poisson_edge_ring_blend import build_direct_paste, poisson_blend
from precompute_training_assets import build_roi_lookup, extract_precise_hole_mask, find_coord_meta
from outerlip_lasso_on_roi import (
    OUTER_LIP_ORDER,
    reflect_point_across_line,
    transform_points_to_canvas,
)


RESULT_ROOT = PROJECT_ROOT / "0406_face/inference_audio_swap_fixedfps_nostretch_more/P8_101_from_P1_33"
OUT_ROOT = PROJECT_ROOT / "0408_image_editing/output/P8_101_from_P1_33_poisson_video_union_outer15/0000analysis"
FRAME_IDX = 0
IMAGE_SIZE = 192


def save_rgb(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8)).save(path)


def save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def fill_inside_outermost(line_mask: np.ndarray) -> np.ndarray:
    return binary_fill_holes(line_mask)


def build_contact_sheet(title: str, panels: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    margin = 16
    header = 42
    h, w = panels[0][1].shape[:2]
    sheet = Image.new("RGB", (margin * (len(panels) + 1) + w * len(panels), header + margin * 2 + h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 10), title, fill=(235, 235, 235))
    for i, (label, panel) in enumerate(panels):
        x = margin + i * (w + margin)
        sheet.paste(Image.fromarray(panel), (x, header + margin))
        draw.text((x, header - 18), label, fill=(220, 220, 220))
    sheet.save(out_path)


def build_mirror_inward_mask(points40: np.ndarray, roi_shape: tuple[int, int], scale: float = 0.94) -> np.ndarray:
    canvas_pts = transform_points_to_canvas(points40, roi_shape[0])
    outer = canvas_pts[OUTER_LIP_ORDER].astype(np.float32).copy()
    reflected_zero, _ = reflect_point_across_line(canvas_pts[0], canvas_pts[4], canvas_pts[22])
    outer[0] = reflected_zero
    center = outer.mean(axis=0, keepdims=True)
    poly = center + (outer - center) * float(scale)
    poly_i = np.round(poly).astype(np.int32)
    mask = np.zeros(roi_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [poly_i], 255)
    return mask > 0


def roi_bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def scale_roi_about_center(pred_roi: np.ndarray, roi_mask: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = roi_mask.shape
    y0, x0, y1, x1 = roi_bbox_from_mask(roi_mask)
    patch = pred_roi[y0:y1, x0:x1]
    patch_mask = roi_mask[y0:y1, x0:x1]
    ph, pw = patch.shape[:2]
    nh = max(1, int(round(ph * scale)))
    nw = max(1, int(round(pw * scale)))
    patch_resized = np.asarray(Image.fromarray(patch).resize((nw, nh), Image.Resampling.BICUBIC))
    mask_resized = np.asarray(
        Image.fromarray((patch_mask.astype(np.uint8) * 255)).resize((nw, nh), Image.Resampling.NEAREST)
    ) > 0

    canvas = np.zeros_like(pred_roi)
    canvas_mask = np.zeros_like(roi_mask)
    cy = (y0 + y1) // 2
    cx = (x0 + x1) // 2
    yy0 = cy - nh // 2
    xx0 = cx - nw // 2
    yy1 = yy0 + nh
    xx1 = xx0 + nw
    sy0 = max(0, -yy0)
    sx0 = max(0, -xx0)
    sy1 = nh - max(0, yy1 - h)
    sx1 = nw - max(0, xx1 - w)
    dy0 = max(0, yy0)
    dx0 = max(0, xx0)
    dy1 = dy0 + (sy1 - sy0)
    dx1 = dx0 + (sx1 - sx0)
    canvas[dy0:dy1, dx0:dx1] = patch_resized[sy0:sy1, sx0:sx1]
    canvas_mask[dy0:dy1, dx0:dx1] = mask_resized[sy0:sy1, sx0:sx1]
    return canvas, canvas_mask


def paste_mask_to_target(mask96: np.ndarray, target_shape: tuple[int, int], cy: int, cx: int) -> np.ndarray:
    th, tw = target_shape
    rh, rw = mask96.shape
    y0 = cy - rh // 2
    x0 = cx - rw // 2
    y1 = y0 + rh
    x1 = x0 + rw
    out = np.zeros((th, tw), dtype=bool)
    yy0 = max(0, y0)
    xx0 = max(0, x0)
    yy1 = min(th, y1)
    xx1 = min(tw, x1)
    if yy1 <= yy0 or xx1 <= xx0:
        return out
    sy0 = yy0 - y0
    sx0 = xx0 - x0
    sy1 = sy0 + (yy1 - yy0)
    sx1 = sx0 + (xx1 - xx0)
    out[yy0:yy1, xx0:xx1] = mask96[sy0:sy1, sx0:sx1]
    return out


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    pred_roi_seq = np.load(RESULT_ROOT / "stage2_roionly/stage3_roionly/P8_101_roionly/pred_roi.npy").astype(np.uint8)
    geometry81 = np.load(RESULT_ROOT / "stage2_roionly/pred_geometry81_sequence.npy").astype(np.float32)
    pred_roi = pred_roi_seq[FRAME_IDX]
    roi_mask = pred_roi.max(axis=2) > 12
    inward_mask = build_mirror_inward_mask(geometry81[FRAME_IDX][:80].reshape(40, 2), pred_roi.shape[:2], scale=0.94)

    base_frames = sorted_masked_frames(PROJECT_ROOT / "data/processed/masked_landmark", "P8_101")
    masked_path = base_frames[FRAME_IDX]
    coord_info = find_coord_meta(PROJECT_ROOT / "mask_coordinates", "P8_101")
    if coord_info is None:
        raise FileNotFoundError("mask_coordinates for P8_101 not found")
    meta_path, rois = coord_info
    roi_lookup = build_roi_lookup(meta_path, rois)
    frame_key = masked_path.stem[:-5] if masked_path.stem.endswith("_mask") else masked_path.stem
    roi_ids = roi_lookup.get(frame_key, [])
    if not roi_ids:
        raise KeyError(frame_key)

    masked_rgb = load_rgb(masked_path)
    original_full = load_rgb(PROJECT_ROOT / "data/processed/masked_landmark" / "P8_101" / "original" / masked_path.name)
    hole_mask_full = extract_precise_hole_mask(masked_rgb, rois[roi_ids[0]])

    oh, ow = original_full.shape[:2]
    original = np.asarray(Image.fromarray(original_full).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
    hole_mask = np.asarray(
        Image.fromarray((hole_mask_full.astype(np.uint8) * 255)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
    ) > 0
    ys, xs = np.where(hole_mask)
    cy = int(round((ys.min() + ys.max() + 1) * 0.5))
    cx = int(round((xs.min() + xs.max() + 1) * 0.5))

    raw_y0, raw_x0, raw_y1, raw_x1 = roi_bbox_from_mask(roi_mask)
    raw_h = raw_y1 - raw_y0
    raw_w = raw_x1 - raw_x0
    hole_y0, hole_x0, hole_y1, hole_x1 = roi_bbox_from_mask(hole_mask)
    hole_h = hole_y1 - hole_y0
    hole_w = hole_x1 - hole_x0
    fit_scale = min(hole_h / max(1, raw_h), hole_w / max(1, raw_w))

    variants = [
        ("gentle60", max(0.2, 1.0 - (1.0 - fit_scale) * 0.60)),
        ("fit", fit_scale),
    ]

    summary: dict[str, object] = {
        "frame_idx": FRAME_IDX,
        "masked_path": str(masked_path),
        "hole_size": [int(hole_w), int(hole_h)],
        "raw_roi_size": [int(raw_w), int(raw_h)],
        "fit_scale": float(fit_scale),
        "variants": [],
    }

    row_panels: list[tuple[str, np.ndarray]] = []
    save_rgb(OUT_ROOT / "0000_original.png", original)
    save_mask(OUT_ROOT / "0000_hole_mask.png", hole_mask)
    inward_mask_192 = paste_mask_to_target(inward_mask, hole_mask.shape, cx, cy)
    save_mask(OUT_ROOT / "0000_inward_landmark_fill_mask.png", inward_mask)
    save_mask(OUT_ROOT / "0000_inward_landmark_fill_mask_192.png", inward_mask_192)

    for name, scale in variants:
        roi_canvas, roi_canvas_mask = scale_roi_about_center(pred_roi, roi_mask, float(scale))
        paste = build_direct_paste(original, roi_canvas, roi_canvas_mask, cx, cy)
        roi_canvas_mask_192 = paste_mask_to_target(roi_canvas_mask, hole_mask.shape, cx, cy)
        union_mask = np.logical_or(hole_mask, roi_canvas_mask_192)
        union_outer = binary_dilation(union_mask, iterations=15)
        outermost_line = np.logical_and(union_outer, np.logical_not(binary_erosion(union_outer, iterations=1)))
        outermost_fill = fill_inside_outermost(outermost_line)
        poisson_region = np.logical_and(outermost_fill, np.logical_not(inward_mask_192))
        poisson = poisson_blend(
            source=original,
            target=paste,
            mask=poisson_region,
            mode="seamless",
            solver_iter=12000,
            atol=1e-8,
            btol=1e-8,
        )

        vis = paste.copy()
        vis[poisson_region] = (0.65 * vis[poisson_region] + 0.35 * np.array([0, 220, 255])).astype(np.uint8)

        save_rgb(OUT_ROOT / f"0000_{name}_roi_canvas.png", roi_canvas)
        save_mask(OUT_ROOT / f"0000_{name}_roi_canvas_mask.png", roi_canvas_mask)
        save_mask(OUT_ROOT / f"0000_{name}_roi_canvas_mask_192.png", roi_canvas_mask_192)
        save_rgb(OUT_ROOT / f"0000_{name}_paste.png", paste)
        save_mask(OUT_ROOT / f"0000_{name}_union_mask.png", union_mask)
        save_mask(OUT_ROOT / f"0000_{name}_poisson_region_mask.png", poisson_region)
        save_rgb(OUT_ROOT / f"0000_{name}_region_vis.png", vis)
        save_rgb(OUT_ROOT / f"0000_{name}_poisson.png", poisson)

        build_contact_sheet(
            f"0000 underfill {name}",
            [("paste", paste), ("region", vis), ("poisson", poisson)],
            OUT_ROOT / f"0000_{name}_contact_sheet.png",
        )
        row_panels.extend([(f"{name} paste", paste), (f"{name} poisson", poisson)])
        summary["variants"].append(
            {
                "name": name,
                "scale": float(scale),
                "poisson_region_pixels": int(poisson_region.sum()),
                "roi_canvas_pixels": int(roi_canvas_mask_192.sum()),
                "paste_png": str(OUT_ROOT / f"0000_{name}_paste.png"),
                "poisson_png": str(OUT_ROOT / f"0000_{name}_poisson.png"),
            }
        )

    build_contact_sheet("0000 underfill: paste vs poisson", row_panels, OUT_ROOT / "0000_underfill_compare_contact_sheet.png")
    (OUT_ROOT / "0000_underfill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
