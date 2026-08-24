from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion, label
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PRED_ROI = (
    PROJECT_ROOT
    / "0409_roionly_quality_plus/compare_ref144_vs_ref192/P8_101_from_P1_33/ref144_out144/P8_101_roionly/pred_roi.npy"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "0506_image_editing/outputs/preview_latest_method"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean latest 0506 image-editing renderer.")
    parser.add_argument("--pred-roi-npy", type=Path, default=DEFAULT_PRED_ROI)
    parser.add_argument("--base-video-id", type=str, default="P8_101")
    parser.add_argument("--frame-idx", type=int, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--extra-trim-top", type=int, default=3)
    parser.add_argument("--extra-trim-bottom", type=int, default=3)
    parser.add_argument("--hole-outward", type=int, default=10)
    parser.add_argument("--roi-inward", type=int, default=5)
    parser.add_argument("--solver-iter", type=int, default=2000)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--btol", type=float, default=1e-6)
    parser.add_argument("--prefill-mode", type=str, default="none", choices=["none", "gt_outer_edge"])
    return parser.parse_args()


def parse_masked_frame_idx(name: str) -> int | None:
    match = re.search(r"crop_f(\d+)", name)
    if match is None:
        match = re.search(r"frame(\d+)", name)
    if match is None:
        return None
    return int(match.group(1))


def sorted_masked_frames(masked_root: Path, video_id: str) -> list[Path]:
    items: list[tuple[int, Path]] = []
    for path in (masked_root / video_id / "masked").glob("*.jpg"):
        idx = parse_masked_frame_idx(path.name)
        if idx is None:
            continue
        items.append((idx, path))
    items.sort(key=lambda item: item[0])
    return [path for _, path in items]


def masked_frame_lookup(masked_root: Path, video_id: str) -> dict[int, Path]:
    lookup: dict[int, Path] = {}
    for path in (masked_root / video_id / "masked").glob("*.jpg"):
        idx = parse_masked_frame_idx(path.name)
        if idx is None:
            continue
        lookup[idx] = path
    return lookup


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = label(mask)
    if count <= 0:
        return np.zeros_like(mask, dtype=bool)
    best_idx = 0
    best_area = 0
    for idx in range(1, count + 1):
        area = int((labels == idx).sum())
        if area > best_area:
            best_idx = idx
            best_area = area
    return labels == best_idx


def find_coord_meta(mask_coord_root: Path, video_id: str) -> tuple[Path, np.ndarray] | None:
    for meta_path in mask_coord_root.glob(f"*_roi/{video_id}/meta.csv"):
        rois_path = meta_path.parent / "lip_rois.npy"
        if rois_path.exists():
            return meta_path, np.load(rois_path)
    return None


def build_roi_lookup(meta_path: Path, rois: np.ndarray) -> dict[str, list[int]]:
    rows = list(csv.DictReader(meta_path.open("r", encoding="utf-8")))
    lookup: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        if idx >= len(rois):
            break
        stem = Path(str(row["filename"])).stem
        lookup.setdefault(stem, []).append(idx)
    return lookup


def extract_precise_hole_mask(masked_rgb: np.ndarray, roi_xywh: np.ndarray) -> np.ndarray:
    h, w, _ = masked_rgb.shape
    rx, ry, rw, rh = [int(v) for v in roi_xywh.tolist()]
    pad_x = max(8, int(rw * 0.35))
    pad_y = max(8, int(rh * 0.45))
    x0 = max(0, rx - pad_x)
    y0 = max(0, ry - pad_y)
    x1 = min(w, rx + rw + pad_x)
    y1 = min(h, ry + rh + pad_y)
    crop = masked_rgb[y0:y1, x0:x1]
    dark = np.all(crop <= 8, axis=2)
    if not dark.any():
        return np.zeros((h, w), dtype=bool)
    comp = largest_component(dark)
    if not comp.any():
        return np.zeros((h, w), dtype=bool)
    roi_local = np.zeros_like(comp, dtype=bool)
    ix0 = max(0, rx - x0)
    iy0 = max(0, ry - y0)
    ix1 = min(crop.shape[1], rx + rw - x0)
    iy1 = min(crop.shape[0], ry + rh - y0)
    roi_local[iy0:iy1, ix0:ix1] = True
    if (comp & roi_local).sum() == 0:
        return np.zeros((h, w), dtype=bool)
    full = np.zeros((h, w), dtype=bool)
    full[y0:y1, x0:x1] = comp
    return full


def roi_bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        h, w = mask.shape
        return 0, 0, h, w
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def trim_roi_top_bottom(
    pred_roi: np.ndarray,
    roi_mask: np.ndarray,
    extra_trim_top: int,
    extra_trim_bottom: int,
) -> tuple[np.ndarray, np.ndarray]:
    y0, x0, y1, x1 = roi_bbox_from_mask(roi_mask)
    y0 = min(max(0, y0 + max(0, int(extra_trim_top))), pred_roi.shape[0] - 1)
    y1 = max(y0 + 1, min(pred_roi.shape[0], y1 - max(0, int(extra_trim_bottom))))
    return pred_roi[y0:y1, x0:x1], roi_mask[y0:y1, x0:x1]


def compute_fit_scale(
    roi_mask: np.ndarray,
    hole_mask: np.ndarray,
) -> tuple[float, tuple[int, int, int, int]]:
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
    mask_resized = (
        np.asarray(Image.fromarray((roi_mask.astype(np.uint8) * 255)).resize((nw, nh), Image.Resampling.NEAREST)) > 0
    )
    return patch_resized, mask_resized


def place_roi_center(
    canvas: np.ndarray,
    pred_roi: np.ndarray,
    roi_mask: np.ndarray,
    hole_bbox: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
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


def prefill_hole_with_gt_outer_edge(original: np.ndarray, hole_mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    outer = binary_dilation(hole_mask, iterations=3, border_value=0) & (~hole_mask)
    outer_pixels = original[outer]
    if outer_pixels.size == 0:
        fill_color = np.array([128, 128, 128], dtype=np.uint8)
    else:
        fill_color = np.median(outer_pixels, axis=0).astype(np.uint8)
    prefilled = original.copy()
    prefilled[hole_mask] = fill_color
    return prefilled, (int(fill_color[0]), int(fill_color[1]), int(fill_color[2]))


def make_ring(mask: np.ndarray, outer: int = 10) -> np.ndarray:
    outer_mask = binary_dilation(mask, iterations=max(1, int(outer)), border_value=0)
    return outer_mask & (~mask)


def pre_smooth_for_pde(image: np.ndarray) -> np.ndarray:
    # Light global smoothing reduces gradient noise before PDE updates.
    blurred = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigmaX=0.8, sigmaY=0.8, borderType=cv2.BORDER_REFLECT)
    return np.clip(blurred, 0.0, 1.0)


def initialize_hole_for_pde(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    ring = make_ring(mask, outer=10)
    if ring.any():
        fill_color = image[ring].mean(axis=0)
    else:
        valid = image[~mask]
        fill_color = valid.mean(axis=0) if valid.size else np.array([0.5, 0.5, 0.5], dtype=np.float32)
    out = image.copy()
    out[mask] = fill_color
    return out, tuple(int(round(v * 255.0)) for v in fill_color.tolist())


def laplacian_float(channel: np.ndarray) -> np.ndarray:
    return cv2.Laplacian(channel, cv2.CV_32F, ksize=3, borderType=cv2.BORDER_REFLECT)


def gradient_float(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    gy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    return gx, gy


def minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    same_sign = (a * b) > 0
    out = np.zeros_like(a, dtype=np.float32)
    out[same_sign] = np.sign(a[same_sign]) * np.minimum(np.abs(a[same_sign]), np.abs(b[same_sign]))
    return out


def slope_limited_gradient(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fwd_x = np.roll(channel, -1, axis=1) - channel
    bwd_x = channel - np.roll(channel, 1, axis=1)
    fwd_y = np.roll(channel, -1, axis=0) - channel
    bwd_y = channel - np.roll(channel, 1, axis=0)
    gx = minmod(fwd_x, bwd_x)
    gy = minmod(fwd_y, bwd_y)
    gx[:, 0] = 0.0
    gx[:, -1] = 0.0
    gy[0, :] = 0.0
    gy[-1, :] = 0.0
    return gx, gy


def pde_inpaint_step(image: np.ndarray, mask: np.ndarray, dt: float) -> np.ndarray:
    out = image.copy()
    work_mask = mask.astype(bool)
    for ch in range(image.shape[2]):
        channel = image[:, :, ch]
        # Laplacian as smoothness estimator.
        lap = laplacian_float(channel)
        # Isophote direction comes from the image gradient rotated by 90 degrees.
        ix, iy = gradient_float(channel)
        # Slope-limited gradient of the Laplacian for better stability.
        lx, ly = slope_limited_gradient(lap)
        nx = -iy
        ny = ix
        grad_norm = np.sqrt(ix * ix + iy * iy)
        iso_norm = grad_norm + 1e-6
        nx = nx / iso_norm
        ny = ny / iso_norm
        beta = (lx * nx + ly * ny) * grad_norm
        # Propagation happens only inside the mask.
        out[:, :, ch][work_mask] = channel[work_mask] + float(dt) * beta[work_mask]
    return np.clip(out, 0.0, 1.0)


def diffuse_step(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # Simplified replacement for Bertalmio's anisotropic diffusion:
    # light Gaussian diffusion applied only inside the hole and a narrow band.
    band = mask | make_ring(mask, outer=3)
    blurred = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigmaX=1.0, sigmaY=1.0, borderType=cv2.BORDER_REFLECT)
    out = image.copy()
    out[band] = blurred[band]
    return np.clip(out, 0.0, 1.0)


def prefill_hole_with_pde_inpaint(masked_rgb: np.ndarray, hole_mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    masked_float = masked_rgb.astype(np.float32) / 255.0
    work = pre_smooth_for_pde(masked_float)
    initialized, fill_color = initialize_hole_for_pde(work, hole_mask)
    current = initialized
    for step in range(1, 3000 + 1):
        current = pde_inpaint_step(current, hole_mask, dt=0.1)
        if step % 15 == 0:
            for _ in range(2):
                current = diffuse_step(current, hole_mask)
    healed = np.clip(current * 255.0, 0, 255).astype(np.uint8)
    return healed, fill_color


def poisson_blend(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    solver_iter: int,
    atol: float,
    btol: float,
) -> np.ndarray:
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
        sol = lsqr(A.tocsr(), b, atol=float(atol), btol=float(btol), iter_lim=max(int(solver_iter), n * 4))[0]
        result[:, :, ch][ys, xs] = np.clip(sol, 0, 255)

    return np.clip(result, 0, 255).astype(np.uint8)


def build_masked_range_panel(paste: np.ndarray, blend_mask: np.ndarray) -> np.ndarray:
    panel = paste.copy()
    tint = np.array([0, 220, 255], dtype=np.float32)
    alpha = 0.35
    panel[blend_mask] = np.clip(
        panel[blend_mask].astype(np.float32) * (1.0 - alpha) + tint * alpha,
        0,
        255,
    ).astype(np.uint8)
    return panel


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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def render_frame(
    frame_idx: int,
    pred_roi: np.ndarray,
    masked_rgb_full: np.ndarray,
    original_full: np.ndarray,
    hole_mask_full: np.ndarray,
    image_size: int,
    extra_trim_top: int,
    extra_trim_bottom: int,
    hole_outward: int,
    roi_inward: int,
    solver_iter: int,
    atol: float,
    btol: float,
    prefill_mode: str,
) -> tuple[np.ndarray, float]:
    if pred_roi.shape[:2] != (image_size, image_size):
        pred_roi = np.asarray(Image.fromarray(pred_roi).resize((image_size, image_size), Image.Resampling.BICUBIC))
    roi_mask = pred_roi.max(axis=2) > 12

    original = np.asarray(Image.fromarray(original_full).resize((image_size, image_size), Image.Resampling.BICUBIC))
    masked_rgb = np.asarray(Image.fromarray(masked_rgb_full).resize((image_size, image_size), Image.Resampling.BICUBIC))
    hole_mask = (
        np.asarray(
            Image.fromarray((hole_mask_full.astype(np.uint8) * 255)).resize((image_size, image_size), Image.Resampling.NEAREST)
        )
        > 0
    )

    trimmed_roi, trimmed_mask = trim_roi_top_bottom(pred_roi, roi_mask, extra_trim_top, extra_trim_bottom)
    fit_scale, hole_bbox = compute_fit_scale(trimmed_mask, hole_mask)
    scaled_roi, scaled_mask = resize_roi_patch(trimmed_roi, trimmed_mask, fit_scale)
    if prefill_mode == "gt_outer_edge":
        paste_base, fill_color = prefill_hole_with_pde_inpaint(masked_rgb, hole_mask)
        masked_panel = paste_base
        masked_label = f"pde_filled_hole {fill_color}"
    else:
        paste_base = masked_rgb
        masked_panel = masked_rgb
        masked_label = "masked"

    paste, placed_roi_mask = place_roi_center(paste_base, scaled_roi, scaled_mask, hole_bbox)

    hole_outer = binary_dilation(hole_mask, iterations=int(hole_outward), border_value=0)
    roi_inner = binary_erosion(placed_roi_mask, iterations=int(roi_inward), border_value=0)
    blend_mask = hole_outer & (~roi_inner)
    poisson = poisson_blend(original, paste, blend_mask, solver_iter, atol, btol)
    masked_range = build_masked_range_panel(paste, blend_mask)

    panels = [
        ("gt", original),
        (masked_label, masked_panel),
        ("paste", paste),
        ("masked range", masked_range),
        ("poisson", poisson),
    ]
    title = (
        f"frame={frame_idx:03d} fit={fit_scale:.3f} trimTB={extra_trim_top}/{extra_trim_bottom} "
        f"hole_out={hole_outward} roi_in={roi_inward} place=center prefill={prefill_mode}"
    )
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
    return np.asarray(sheet), fit_scale


def main() -> None:
    args = parse_args()
    roi_seq = np.load(args.pred_roi_npy).astype(np.uint8)
    base_frames = sorted_masked_frames(PROJECT_ROOT / "data/processed/masked_landmark", args.base_video_id)
    frame_lookup = masked_frame_lookup(PROJECT_ROOT / "data/processed/masked_landmark", args.base_video_id)
    if not base_frames:
        raise FileNotFoundError(f"No masked frames found for {args.base_video_id}")

    coord_info = find_coord_meta(PROJECT_ROOT / "mask_coordinates", args.base_video_id)
    if coord_info is None:
        raise FileNotFoundError(f"mask_coordinates for {args.base_video_id} not found")
    meta_path, rois = coord_info
    roi_lookup = build_roi_lookup(meta_path, rois)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for frame_idx in args.frame_idx:
        pred_roi = roi_seq[int(frame_idx)]
        masked_path = frame_lookup.get(int(frame_idx))
        if masked_path is None:
            if 0 <= int(frame_idx) < len(base_frames):
                masked_path = base_frames[int(frame_idx)]
            else:
                raise IndexError(f"Masked frame not found for frame index {int(frame_idx)}")
        frame_key = masked_path.stem[:-5] if masked_path.stem.endswith("_mask") else masked_path.stem
        roi_ids = roi_lookup.get(frame_key, [])
        if not roi_ids:
            raise KeyError(f"No roi id for {frame_key}")

        masked_rgb_full = load_rgb(masked_path)
        original_full = load_rgb(PROJECT_ROOT / "data/processed/masked_landmark" / args.base_video_id / "original" / masked_path.name)
        hole_mask_full = extract_precise_hole_mask(masked_rgb_full, rois[roi_ids[0]])

        sheet, fit_scale = render_frame(
            frame_idx=int(frame_idx),
            pred_roi=pred_roi,
            masked_rgb_full=masked_rgb_full,
            original_full=original_full,
            hole_mask_full=hole_mask_full,
            image_size=int(args.image_size),
            extra_trim_top=int(args.extra_trim_top),
            extra_trim_bottom=int(args.extra_trim_bottom),
            hole_outward=int(args.hole_outward),
            roi_inward=int(args.roi_inward),
            solver_iter=int(args.solver_iter),
            atol=float(args.atol),
            btol=float(args.btol),
            prefill_mode=str(args.prefill_mode),
        )
        suffix = "prefill_gt_outer_edge" if args.prefill_mode == "gt_outer_edge" else "latest_method"
        out_path = args.out_dir / f"frame{int(frame_idx):03d}_{suffix}.png"
        Image.fromarray(sheet).save(out_path)
        print(f"{out_path} fit_scale={fit_scale:.3f}")


if __name__ == "__main__":
    main()
