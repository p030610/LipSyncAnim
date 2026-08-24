from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr

PROJECT_ROOT = Path("/home/ser/Wav2vec2.0")
SKINFILL_CODE = PROJECT_ROOT / "0506_image_editing/fast_coherence_transport/skinfill_only/code"
sys.path.insert(0, str(SKINFILL_CODE))

from coherence_transport_inpainter import (  # noqa: E402
    CoherenceTransportInpainter,
    build_roi_lookup,
    expand_hole_mask_for_fill,
    extract_precise_hole_mask,
    find_coord_meta,
    load_rgb,
    masked_frame_lookup,
    refine_hole_mask_contour,
    sorted_masked_frames,
)


EXPERIMENT_ROOT = PROJECT_ROOT / "0506_image_editing/fast_coherence_transport/roi_edge_poisson"
OUT_DIR = EXPERIMENT_ROOT / "outputs/v3_fixed10_roi_edge_poisson"
DEFAULT_PRED_ROI = PROJECT_ROOT / "0409_roionly_quality_plus/compare_ref144_vs_ref192/P8_101_from_P1_33/ref144_out144/P8_101_roionly/pred_roi.npy"
BASE_VIDEO_ID = "P8_101"
IMAGE_SIZE = 192
FRAME_INDICES = [0, 31, 62, 92, 123, 154, 185, 215, 246, 277]


def roi_bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        h, w = mask.shape
        return 0, 0, h, w
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def trim_roi_top_bottom(pred_roi: np.ndarray, roi_mask: np.ndarray, top: int = 3, bottom: int = 3) -> tuple[np.ndarray, np.ndarray]:
    y0, x0, y1, x1 = roi_bbox_from_mask(roi_mask)
    y0 = min(max(0, y0 + max(0, int(top))), pred_roi.shape[0] - 1)
    y1 = max(y0 + 1, min(pred_roi.shape[0], y1 - max(0, int(bottom))))
    return pred_roi[y0:y1, x0:x1], roi_mask[y0:y1, x0:x1]


def compute_fit_scale(roi_mask: np.ndarray, hole_mask: np.ndarray) -> tuple[float, tuple[int, int, int, int]]:
    ry0, rx0, ry1, rx1 = roi_bbox_from_mask(roi_mask)
    hy0, hx0, hy1, hx1 = roi_bbox_from_mask(hole_mask)
    roi_h = max(1, ry1 - ry0)
    roi_w = max(1, rx1 - rx0)
    hole_h = max(1, hy1 - hy0)
    hole_w = max(1, hx1 - hx0)
    scale = min(hole_h / roi_h, hole_w / roi_w)
    return float(scale), (hy0, hx0, hy1, hx1)


def resize_roi_patch(pred_roi: np.ndarray, roi_mask: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    ph, pw = pred_roi.shape[:2]
    nh = max(1, int(round(ph * scale)))
    nw = max(1, int(round(pw * scale)))
    patch_resized = np.asarray(Image.fromarray(pred_roi).resize((nw, nh), Image.Resampling.BICUBIC))
    mask_resized = np.asarray(Image.fromarray((roi_mask.astype(np.uint8) * 255)).resize((nw, nh), Image.Resampling.NEAREST)) > 0
    return patch_resized, mask_resized


def place_roi_center(canvas: np.ndarray, pred_roi: np.ndarray, roi_mask: np.ndarray, hole_bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    out = canvas.copy()
    placed_mask = np.zeros(canvas.shape[:2], dtype=bool)
    ry0, rx0, ry1, rx1 = roi_bbox_from_mask(roi_mask)
    hy0, hx0, hy1, hx1 = hole_bbox
    roi_cy = (ry0 + ry1) * 0.5
    roi_cx = (rx0 + rx1) * 0.5
    hole_cy = (hy0 + hy1) * 0.5
    hole_cx = (hx0 + hx1) * 0.5
    top = int(round(hole_cy - roi_cy))
    left = int(round(hole_cx - roi_cx))

    ph, pw = pred_roi.shape[:2]
    y0 = max(0, top)
    x0 = max(0, left)
    y1 = min(out.shape[0], top + ph)
    x1 = min(out.shape[1], left + pw)
    if y1 <= y0 or x1 <= x0:
        return out, placed_mask

    sy0 = y0 - top
    sx0 = x0 - left
    sy1 = sy0 + (y1 - y0)
    sx1 = sx0 + (x1 - x0)
    patch = pred_roi[sy0:sy1, sx0:sx1]
    patch_mask = roi_mask[sy0:sy1, sx0:sx1]
    region = out[y0:y1, x0:x1]
    region[patch_mask] = patch[patch_mask]
    out[y0:y1, x0:x1] = region
    placed_mask[y0:y1, x0:x1] = patch_mask
    return out, placed_mask


def build_roi_edge_band(roi_mask: np.ndarray, inner_px: float = 2.0, outer_px: float = 4.0) -> np.ndarray:
    inner_dist = distance_transform_edt(roi_mask).astype(np.float32)
    outer_dist = distance_transform_edt(~roi_mask).astype(np.float32)
    inner_band = roi_mask & (inner_dist <= inner_px)
    outer_band = (~roi_mask) & (outer_dist <= outer_px)
    return inner_band | outer_band


def poisson_blend(source: np.ndarray, target: np.ndarray, mask: np.ndarray, solver_iter: int = 2000) -> np.ndarray:
    h, w = mask.shape
    idx_map = -np.ones((h, w), dtype=np.int32)
    ys, xs = np.where(mask)
    for i, (y, x) in enumerate(zip(ys, xs)):
        idx_map[y, x] = i
    n = len(ys)
    if n == 0:
        return target.copy()

    result = target.astype(np.float64).copy()
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for ch in range(3):
        A = lil_matrix((n, n), dtype=np.float64)
        b = np.zeros(n, dtype=np.float64)
        src = source[:, :, ch].astype(np.float64)
        dst = target[:, :, ch].astype(np.float64)
        for row, (y, x) in enumerate(zip(ys, xs)):
            A[row, row] = 4.0
            rhs = 0.0
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if ny < 0 or ny >= h or nx < 0 or nx >= w:
                    continue
                rhs += src[y, x] - src[ny, nx]
                if mask[ny, nx]:
                    A[row, idx_map[ny, nx]] = -1.0
                else:
                    rhs += dst[ny, nx]
            b[row] = rhs
        sol = lsqr(A.tocsr(), b, atol=1e-6, btol=1e-6, iter_lim=max(int(solver_iter), n * 4))[0]
        channel = result[:, :, ch]
        channel[ys, xs] = np.clip(sol, 0, 255)
        result[:, :, ch] = channel
    return np.clip(result, 0, 255).astype(np.uint8)


def make_panel(masked_rgb: np.ndarray, edited_base: np.ndarray, roi_paste: np.ndarray, roi_edge_poisson: np.ndarray, title: str) -> np.ndarray:
    panels = [("masked", masked_rgb), ("edited_base", edited_base), ("roi_paste", roi_paste), ("roi_edge_poisson", roi_edge_poisson)]
    margin = 16
    header = 42
    h, w = masked_rgb.shape[:2]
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
    pred_roi_seq = np.load(DEFAULT_PRED_ROI).astype(np.uint8)
    base_frames = sorted_masked_frames(PROJECT_ROOT / "data/processed/masked_landmark", BASE_VIDEO_ID)
    frame_lookup = masked_frame_lookup(PROJECT_ROOT / "data/processed/masked_landmark", BASE_VIDEO_ID)
    coord_info = find_coord_meta(PROJECT_ROOT / "mask_coordinates", BASE_VIDEO_ID)
    if coord_info is None:
        raise FileNotFoundError("mask_coordinates not found")
    meta_path, rois = coord_info
    roi_lookup = build_roi_lookup(meta_path, rois)

    inpainter = CoherenceTransportInpainter()
    for frame_idx in FRAME_INDICES:
        masked_path = frame_lookup.get(frame_idx)
        if masked_path is None:
            if 0 <= frame_idx < len(base_frames):
                masked_path = base_frames[frame_idx]
            else:
                raise IndexError(frame_idx)
        frame_key = masked_path.stem[:-5] if masked_path.stem.endswith("_mask") else masked_path.stem
        roi_ids = roi_lookup.get(frame_key, [])
        if not roi_ids:
            raise KeyError(frame_key)

        masked_rgb_full = load_rgb(masked_path)
        original_rgb_full = load_rgb(PROJECT_ROOT / "data/processed/masked_landmark" / BASE_VIDEO_ID / "original" / masked_path.name)
        hole_mask_full = extract_precise_hole_mask(masked_rgb_full, rois[roi_ids[0]])

        masked_rgb = np.asarray(Image.fromarray(masked_rgb_full).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
        original_rgb = np.asarray(Image.fromarray(original_rgb_full).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
        hole_mask = np.asarray(Image.fromarray((hole_mask_full.astype(np.uint8) * 255)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)) > 0
        hole_mask = expand_hole_mask_for_fill(hole_mask, iterations=2)
        hole_mask = refine_hole_mask_contour(hole_mask)

        filled_base = inpainter.fill(masked_rgb, hole_mask)
        edited_base = original_rgb.copy()
        edited_base[hole_mask] = filled_base[hole_mask]

        pred_roi = pred_roi_seq[frame_idx]
        roi_mask = pred_roi.max(axis=2) > 12
        pred_roi, roi_mask = trim_roi_top_bottom(pred_roi, roi_mask, top=3, bottom=3)
        scale, hole_bbox = compute_fit_scale(roi_mask, hole_mask)
        patch, patch_mask = resize_roi_patch(pred_roi, roi_mask, scale)
        roi_paste, placed_roi_mask = place_roi_center(edited_base, patch, patch_mask, hole_bbox)

        band = build_roi_edge_band(placed_roi_mask, inner_px=2.0, outer_px=4.0)
        roi_edge_poisson = poisson_blend(source=edited_base, target=roi_paste, mask=band, solver_iter=2000)

        panel = make_panel(masked_rgb, edited_base, roi_paste, roi_edge_poisson, title=f"v3 frame={frame_idx:03d} roi-edge poisson")
        Image.fromarray(panel).save(OUT_DIR / f"frame{frame_idx:03d}_panel.png")
        print(f"frame{frame_idx:03d}")


if __name__ == "__main__":
    main()
