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
    hole_vis = np.stack([hole_mask.astype(np.uint8) * 255] * 3, axis=2)
    panels = [("masked", masked_rgb), ("hole mask", hole_vis), ("filled_base", filled_base)]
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


class CoherenceTransportInpainter:
    def __init__(
        self,
        sigma_image: float = 1.1,
        sigma_tensor: float = 2.4,
        search_radius: int = 7,
        distance_sigma: float = 3.2,
        direction_sigma: float = 1.25,
        fallback_radius: int = 10,
        boundary_blend_px: float = 3.0,
        edge_ring_width: int = 10,
        dark_sample_ratio: float = 0.91,
        dark_sample_softness: float = 0.06,
        filled_sample_decay: float = 0.42,
        upper_sample_penalty: float = 0.36,
    ) -> None:
        self.sigma_image = float(sigma_image)
        self.sigma_tensor = float(sigma_tensor)
        self.search_radius = int(search_radius)
        self.distance_sigma = float(distance_sigma)
        self.direction_sigma = float(direction_sigma)
        self.fallback_radius = int(fallback_radius)
        self.boundary_blend_px = float(boundary_blend_px)
        self.edge_ring_width = int(edge_ring_width)
        self.dark_sample_ratio = float(dark_sample_ratio)
        self.dark_sample_softness = float(dark_sample_softness)
        self.filled_sample_decay = float(filled_sample_decay)
        self.upper_sample_penalty = float(upper_sample_penalty)

    def fill(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        image_rgb = self._normalize_image(image).astype(np.float32)
        hole = mask.astype(bool).copy()
        if not hole.any():
            return image_rgb.astype(np.uint8)

        # Keep the data domain untouched and only use a guide image to estimate
        # local coherence directions near the boundary.
        guide = self._build_guide_from_nearest_known(image_rgb, hole)
        field = self._compute_coherence_field(guide)
        edge_luma = self._compute_edge_luma_baseline(image_rgb, hole)
        result = self._transport_fill(image_rgb, hole, field, edge_luma)
        result = self._finalize(result, image_rgb, hole)
        return np.clip(result, 0, 255).astype(np.uint8)

    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image

    def _build_guide_from_nearest_known(self, image: np.ndarray, hole: np.ndarray) -> np.ndarray:
        guide = image.copy()
        _, nearest_idx = distance_transform_edt(hole, return_indices=True)
        guide[hole] = image[nearest_idx[0][hole], nearest_idx[1][hole]]
        guide = cv2.GaussianBlur(guide, (0, 0), sigmaX=0.9, sigmaY=0.9)
        return np.clip(guide, 0, 255)

    def _compute_coherence_field(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        smooth = cv2.GaussianBlur(image, (0, 0), sigmaX=self.sigma_image, sigmaY=self.sigma_image)
        gray = cv2.cvtColor(np.clip(smooth, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

        j11 = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=self.sigma_tensor, sigmaY=self.sigma_tensor)
        j22 = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=self.sigma_tensor, sigmaY=self.sigma_tensor)
        j12 = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=self.sigma_tensor, sigmaY=self.sigma_tensor)

        tmp = np.sqrt((j11 - j22) ** 2 + 4.0 * j12 * j12)
        lam1 = 0.5 * (j11 + j22 + tmp)
        lam2 = 0.5 * (j11 + j22 - tmp)
        coherence = (lam1 - lam2) / (lam1 + lam2 + 1e-6)

        vx = 2.0 * j12
        vy = j22 - j11 + tmp
        norm = np.sqrt(vx * vx + vy * vy) + 1e-6
        vx /= norm
        vy /= norm

        # Use isophote-like transport direction to continue color/brightness along skin.
        tx = -vy
        ty = vx
        return np.stack([tx, ty], axis=2), coherence

    def _compute_edge_luma_baseline(self, image: np.ndarray, hole: np.ndarray) -> float:
        ring = binary_dilation(hole, iterations=self.edge_ring_width, border_value=0) & (~hole)
        if not ring.any():
            gray = cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
            return float(np.mean(gray))
        gray = cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        return float(np.median(gray[ring]))

    def _transport_fill(
        self,
        image: np.ndarray,
        hole: np.ndarray,
        field: tuple[np.ndarray, np.ndarray],
        edge_luma: float,
    ) -> np.ndarray:
        dirs, coherence = field
        result = image.copy()
        original_known = ~hole.copy()
        known = original_known.copy()
        inner_dist = distance_transform_edt(hole).astype(np.float32)
        order = np.argsort(inner_dist[hole], kind="stable")
        hole_points = np.argwhere(hole)[order]

        for y, x in hole_points:
            color = self._transport_one_pixel(result, known, original_known, dirs, coherence, y, x, edge_luma)
            result[y, x] = color
            known[y, x] = True

        return result

    def _transport_one_pixel(
        self,
        result: np.ndarray,
        known: np.ndarray,
        original_known: np.ndarray,
        dirs: np.ndarray,
        coherence: np.ndarray,
        y: int,
        x: int,
        edge_luma: float,
    ) -> np.ndarray:
        h, w, _ = result.shape
        cvec = dirs[y, x]
        c_norm = float(np.linalg.norm(cvec))
        if c_norm < 1e-6:
            cvec = np.array([1.0, 0.0], dtype=np.float32)
        else:
            cvec = cvec / c_norm
        coh = float(coherence[y, x])

        vals: list[np.ndarray] = []
        weights: list[float] = []
        for dy in range(-self.search_radius, self.search_radius + 1):
            sy = y + dy
            if sy < 0 or sy >= h:
                continue
            for dx in range(-self.search_radius, self.search_radius + 1):
                sx = x + dx
                if sx < 0 or sx >= w or (dx == 0 and dy == 0):
                    continue
                if not known[sy, sx]:
                    continue
                dist = float(np.hypot(dx, dy))
                if dist > self.search_radius or dist < 1e-6:
                    continue
                v = np.array([dx, dy], dtype=np.float32) / dist
                parallel = abs(float(v[0] * cvec[0] + v[1] * cvec[1]))
                perp = np.sqrt(max(0.0, 1.0 - parallel * parallel))

                dist_w = np.exp(-(dist * dist) / (2.0 * self.distance_sigma * self.distance_sigma))
                dir_w = np.exp(-(perp * perp) / (2.0 * self.direction_sigma * self.direction_sigma))
                coh_w = 0.35 + 0.65 * coh
                luma = self._rgb_to_luma(result[sy, sx])
                dark_gate = self._dark_sample_gate(luma, edge_luma)
                if dark_gate <= 1e-4:
                    continue
                known_w = 1.0 if original_known[sy, sx] else self.filled_sample_decay
                upper_w = self.upper_sample_penalty if dy < 0 else 1.0
                weight = dist_w * dir_w * coh_w * dark_gate * known_w * upper_w
                vals.append(result[sy, sx])
                weights.append(weight)

        if not weights:
            return self._fallback_local_average(result, known, original_known, y, x, edge_luma)

        weight_arr = np.asarray(weights, dtype=np.float32)
        val_arr = np.asarray(vals, dtype=np.float32)
        return np.sum(val_arr * weight_arr[:, None], axis=0) / max(float(weight_arr.sum()), 1e-6)

    def _fallback_local_average(
        self,
        result: np.ndarray,
        known: np.ndarray,
        original_known: np.ndarray,
        y: int,
        x: int,
        edge_luma: float,
    ) -> np.ndarray:
        h, w, _ = result.shape
        vals: list[np.ndarray] = []
        weights: list[float] = []
        for radius in range(1, self.fallback_radius + 1):
            vals.clear()
            weights.clear()
            for dy in range(-radius, radius + 1):
                sy = y + dy
                if sy < 0 or sy >= h:
                    continue
                for dx in range(-radius, radius + 1):
                    sx = x + dx
                    if sx < 0 or sx >= w or not known[sy, sx]:
                        continue
                    luma = self._rgb_to_luma(result[sy, sx])
                    dark_gate = self._dark_sample_gate(luma, edge_luma)
                    if dark_gate <= 1e-4:
                        continue
                    known_w = 1.0 if original_known[sy, sx] else self.filled_sample_decay
                    upper_w = self.upper_sample_penalty if dy < 0 else 1.0
                    vals.append(result[sy, sx])
                    weights.append(dark_gate * known_w * upper_w)
            if weights:
                val_arr = np.asarray(vals, dtype=np.float32)
                weight_arr = np.asarray(weights, dtype=np.float32)
                return np.sum(val_arr * weight_arr[:, None], axis=0) / max(float(weight_arr.sum()), 1e-6)
        return result[y, x]

    def _rgb_to_luma(self, rgb: np.ndarray) -> float:
        return float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])

    def _dark_sample_gate(self, luma: float, edge_luma: float) -> float:
        threshold = self.dark_sample_ratio * edge_luma
        if luma >= threshold:
            return 1.0
        softness = max(edge_luma * self.dark_sample_softness, 1e-6)
        return float(np.exp(-((threshold - luma) ** 2) / (2.0 * softness * softness)))

    def _finalize(self, image: np.ndarray, original: np.ndarray, hole: np.ndarray) -> np.ndarray:
        result = image.copy()
        inner_dist, nearest_idx = distance_transform_edt(hole, return_indices=True)
        nearest_outer = original[nearest_idx[0], nearest_idx[1]]
        smooth = cv2.GaussianBlur(result, (0, 0), sigmaX=0.65, sigmaY=0.65)

        inner_band = hole & (inner_dist <= self.boundary_blend_px)
        deep_inner = hole & (inner_dist > self.boundary_blend_px)
        if inner_band.any():
            alpha = np.clip((self.boundary_blend_px + 0.2 - inner_dist) / (self.boundary_blend_px + 0.2), 0.0, 1.0)[..., None]
            guided = 0.76 * nearest_outer + 0.24 * smooth
            result[inner_band] = (1.0 - 0.88 * alpha[inner_band]) * result[inner_band] + (0.88 * alpha[inner_band]) * guided[inner_band]
        if deep_inner.any():
            result[deep_inner] = 0.90 * result[deep_inner] + 0.10 * smooth[deep_inner]
        return np.clip(result, 0, 255)
