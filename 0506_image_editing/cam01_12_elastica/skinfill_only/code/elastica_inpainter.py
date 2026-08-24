from __future__ import annotations

import csv
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt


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
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    best_idx = -1
    best_area = 0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area > best_area:
            best_area = area
            best_idx = idx
    if best_idx < 0:
        return np.zeros_like(mask, dtype=bool)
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
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    core_dark = np.all(crop <= 8, axis=2)
    soft_dark = gray <= 28
    if not core_dark.any() and not soft_dark.any():
        return np.zeros((h, w), dtype=bool)
    comp = largest_component(core_dark if core_dark.any() else soft_dark)
    if not comp.any():
        return np.zeros((h, w), dtype=bool)
    expanded = binary_dilation(comp, iterations=3, border_value=0) & soft_dark
    comp = largest_component(comp | expanded)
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


def expand_hole_mask_for_fill(hole_mask: np.ndarray, iterations: int = 2) -> np.ndarray:
    return binary_dilation(hole_mask.astype(bool), iterations=iterations, border_value=0).astype(bool)


def refine_hole_mask_contour(hole_mask: np.ndarray) -> np.ndarray:
    mask_u8 = hole_mask.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    smoothed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    smoothed = cv2.morphologyEx(smoothed, cv2.MORPH_OPEN, kernel)
    return largest_component(smoothed > 0)


def make_panel(masked_rgb: np.ndarray, hole_mask: np.ndarray, filled_base: np.ndarray, title: str) -> np.ndarray:
    overlay = masked_rgb.copy().astype(np.float32)
    tint = np.array([255, 80, 40], dtype=np.float32)
    overlay[hole_mask] = overlay[hole_mask] * 0.55 + tint * 0.45
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    hole_vis = np.stack([hole_mask.astype(np.uint8) * 255] * 3, axis=2)
    panels = [("masked", masked_rgb), ("hole mask", hole_vis), ("overlay", overlay), ("filled_base", filled_base)]
    margin = 16
    header = 42
    h, w = masked_rgb.shape[:2]
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (margin * (len(panels) + 1) + w * len(panels), header + margin * 2 + h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 10), title, fill=(235, 235, 235))
    for i, (label, panel) in enumerate(panels):
        x = margin + i * (w + margin)
        sheet.paste(Image.fromarray(panel), (x, header + margin))
        draw.text((x, header - 18), label, fill=(220, 220, 220))
    return np.asarray(sheet)


class ElasticaInpainter:
    def __init__(
        self,
        ring_width: int = 20,
        iterations: int = 180,
        dt: float = 0.24,
        curvature_weight: float = 0.08,
        biharmonic_weight: float = 0.0,
        smooth_sigma: float = 1.5,
        edge_light_quantile: float = 0.72,
        edge_light_mix: float = 0.65,
        center_base_mix: float = 0.12,
        nearest_outer_mix: float = 0.82,
        local_smooth_mix: float = 0.10,
    ) -> None:
        self.ring_width = int(ring_width)
        self.iterations = int(iterations)
        self.dt = float(dt)
        self.curvature_weight = float(curvature_weight)
        self.biharmonic_weight = float(biharmonic_weight)
        self.smooth_sigma = float(smooth_sigma)
        self.edge_light_quantile = float(edge_light_quantile)
        self.edge_light_mix = float(edge_light_mix)
        self.center_base_mix = float(center_base_mix)
        self.nearest_outer_mix = float(nearest_outer_mix)
        self.local_smooth_mix = float(local_smooth_mix)

    def fill(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        image_rgb = self._normalize_image(image).astype(np.float32)
        hole = mask.astype(bool).copy()
        if not hole.any():
            return image_rgb.astype(np.uint8)

        base_fill = self._initialize_with_quadratic_surface(image_rgb, hole)
        work = base_fill.copy()

        for _ in range(self.iterations):
            smooth = cv2.GaussianBlur(work, (0, 0), sigmaX=self.smooth_sigma, sigmaY=self.smooth_sigma)
            curv = self._curvature_guidance(work)
            lap = cv2.Laplacian(work, cv2.CV_32F, ksize=3)
            update = 0.74 * smooth + 0.24 * base_fill + self.curvature_weight * curv + 0.04 * lap
            work[hole] = (1.0 - self.dt) * work[hole] + self.dt * update[hole]
            work = np.nan_to_num(work, nan=0.0, posinf=255.0, neginf=0.0)
            work = np.clip(work, 0.0, 255.0)

        return self._finalize_fill(work, base_fill, hole)

    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image

    def _initialize_with_quadratic_surface(self, image: np.ndarray, hole: np.ndarray) -> np.ndarray:
        ring = binary_dilation(hole, iterations=self.ring_width, border_value=0) & (~hole)
        ys, xs = np.where(ring)
        out = image.copy()
        if len(xs) < 6:
            if ring.any():
                out[hole] = image[ring].mean(axis=0)
            return out
        a = np.stack(
            [
                xs.astype(np.float32),
                ys.astype(np.float32),
                (xs * xs).astype(np.float32),
                (ys * ys).astype(np.float32),
                (xs * ys).astype(np.float32),
                np.ones_like(xs, dtype=np.float32),
            ],
            axis=1,
        )
        hole_ys, hole_xs = np.where(hole)
        h_mat = np.stack(
            [
                hole_xs.astype(np.float32),
                hole_ys.astype(np.float32),
                (hole_xs * hole_xs).astype(np.float32),
                (hole_ys * hole_ys).astype(np.float32),
                (hole_xs * hole_ys).astype(np.float32),
                np.ones_like(hole_xs, dtype=np.float32),
            ],
            axis=1,
        )
        for ch in range(3):
            b = image[ys, xs, ch]
            coef, *_ = np.linalg.lstsq(a, b, rcond=None)
            out[hole_ys, hole_xs, ch] = h_mat @ coef
        return np.clip(out, 0, 255)

    def _curvature_guidance(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        norm = np.sqrt(gx * gx + gy * gy) + 1e-5
        nx = gx / norm
        ny = gy / norm
        nxx = cv2.Sobel(nx, cv2.CV_32F, 1, 0, ksize=3)
        nyy = cv2.Sobel(ny, cv2.CV_32F, 0, 1, ksize=3)
        curvature = nxx + nyy
        curvature = cv2.GaussianBlur(curvature, (0, 0), sigmaX=1.0, sigmaY=1.0)
        curvature = np.clip(curvature, -12.0, 12.0)
        return np.repeat(curvature[:, :, None], 3, axis=2)

    def _finalize_fill(self, image: np.ndarray, base_fill: np.ndarray, hole: np.ndarray) -> np.ndarray:
        result = image.copy()
        # Keep the center mostly untouched; only nudge it slightly toward the
        # low-frequency base so the fill does not become a separate pasted block.
        result[hole] = (1.0 - self.center_base_mix) * image[hole] + self.center_base_mix * base_fill[hole]

        combined = np.clip(result, 0, 255).astype(np.float32)
        local_smooth = cv2.GaussianBlur(combined, (0, 0), sigmaX=0.75, sigmaY=0.75)

        inner_dist, nearest_idx = distance_transform_edt(hole, return_indices=True)
        inner_dist = inner_dist.astype(np.float32)
        outer_dist = distance_transform_edt(~hole).astype(np.float32)
        nearest_outer = combined[nearest_idx[0], nearest_idx[1]]
        light_outer = self._build_light_outer_reference(combined, hole)

        inner_band = hole & (inner_dist <= 5.0)
        outer_band = (~hole) & (outer_dist <= 2.0)
        deep_inner = hole & (inner_dist > 5.0)

        if inner_band.any():
            inner_alpha = np.clip((5.2 - inner_dist) / 5.2, 0.0, 1.0)[..., None]
            guided_outer = (1.0 - self.edge_light_mix) * nearest_outer + self.edge_light_mix * light_outer
            guided = self.nearest_outer_mix * guided_outer + self.local_smooth_mix * local_smooth + (1.0 - self.nearest_outer_mix - self.local_smooth_mix) * combined
            result[inner_band] = (
                (1.0 - 0.93 * inner_alpha[inner_band]) * combined[inner_band]
                + (0.93 * inner_alpha[inner_band]) * guided[inner_band]
            )

        if deep_inner.any():
            # Pull the deeper center softly toward the nearest outer skin color too,
            # so the whole hole reads as one continuation instead of a flat patch.
            deep_alpha = np.clip((inner_dist - 5.0) / max(float(inner_dist.max()) - 5.0, 1.0), 0.0, 1.0)[..., None]
            deep_guided = 0.72 * nearest_outer + 0.20 * light_outer + 0.08 * local_smooth
            result[deep_inner] = (
                (1.0 - 0.35 * deep_alpha[deep_inner]) * result[deep_inner]
                + (0.35 * deep_alpha[deep_inner]) * deep_guided[deep_inner]
            )

        if outer_band.any():
            outer_alpha = np.clip((2.2 - outer_dist) / 2.2, 0.0, 1.0)[..., None]
            result[outer_band] = (
                (1.0 - 0.22 * outer_alpha[outer_band]) * combined[outer_band]
                + (0.22 * outer_alpha[outer_band]) * local_smooth[outer_band]
            )

        return np.clip(result, 0, 255).astype(np.uint8)

    def _build_light_outer_reference(self, image: np.ndarray, hole: np.ndarray) -> np.ndarray:
        ring = binary_dilation(hole, iterations=10, border_value=0) & (~hole)
        out = np.repeat(image.mean(axis=2, keepdims=True), 3, axis=2)
        if not ring.any():
            return image.copy()

        gray = cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        thresh = float(np.quantile(gray[ring], self.edge_light_quantile))
        light_ring = ring & (gray >= thresh)
        if not light_ring.any():
            light_ring = ring

        light_vals = image[light_ring]
        light_color = np.mean(light_vals, axis=0, keepdims=True)
        out = np.broadcast_to(light_color, image.shape).copy()

        ys, xs = np.where(light_ring)
        if len(xs) >= 6:
            a = np.stack(
                [
                    xs.astype(np.float32),
                    ys.astype(np.float32),
                    (xs * xs).astype(np.float32),
                    (ys * ys).astype(np.float32),
                    (xs * ys).astype(np.float32),
                    np.ones_like(xs, dtype=np.float32),
                ],
                axis=1,
            )
            h_ys, h_xs = np.where(hole)
            h_mat = np.stack(
                [
                    h_xs.astype(np.float32),
                    h_ys.astype(np.float32),
                    (h_xs * h_xs).astype(np.float32),
                    (h_ys * h_ys).astype(np.float32),
                    (h_xs * h_ys).astype(np.float32),
                    np.ones_like(h_xs, dtype=np.float32),
                ],
                axis=1,
            )
            out = image.copy()
            for ch in range(3):
                b = image[ys, xs, ch]
                coef, *_ = np.linalg.lstsq(a, b, rcond=None)
                out[h_ys, h_xs, ch] = h_mat @ coef
        return np.clip(out, 0, 255).astype(np.float32)
