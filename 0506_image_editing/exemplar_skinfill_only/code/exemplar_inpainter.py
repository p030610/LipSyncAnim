from __future__ import annotations

import csv
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, sobel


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
    # Grow from the pure-black core into the immediate dark fringe so the fill mask
    # covers JPEG-softened edges instead of leaving a dark frame.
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
    expanded = binary_dilation(hole_mask.astype(bool), iterations=iterations, border_value=0)
    return expanded.astype(bool)


class ExemplarInpainter:
    def __init__(
        self,
        patch_size: int = 11,
        source_radius: int = 20,
        source_outer_band: int = 34,
        color_tolerance: float = 18.0,
        priority_gamma: float = 1.5,
        priority_lambda: float = 1.5,
        max_steps: int = 2000,
        use_gradient_init: bool = True,
        texture_strength: float = 0.10,
        proximity_weight: float = 0.90,
        source_stride: int = 2,
        distance_sigma: float = 5.5,
        min_brightness_ratio: float = 0.85,
    ) -> None:
        self.patch_size = int(patch_size)
        if self.patch_size % 2 == 0:
            raise ValueError("patch_size must be odd")
        self.radius = self.patch_size // 2
        self.source_radius = int(source_radius)
        self.source_outer_band = int(source_outer_band)
        self.color_tolerance = float(color_tolerance)
        self.priority_gamma = float(priority_gamma)
        self.priority_lambda = float(priority_lambda)
        self.max_steps = int(max_steps)
        self.use_gradient_init = bool(use_gradient_init)
        self.texture_strength = float(texture_strength)
        self.proximity_weight = float(proximity_weight)
        self.source_stride = max(1, int(source_stride))
        self.distance_sigma = float(distance_sigma)
        self.min_brightness_ratio = float(min_brightness_ratio)

    def fill(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        image_rgb = self._normalize_image(image)
        hole = mask.astype(bool).copy()
        if not hole.any():
            return image_rgb

        hole_seed = hole.copy()
        work = image_rgb.copy()
        confidence = np.ones(hole.shape, dtype=np.float32)
        confidence[hole] = 0.0
        work = self._initialize_hole(work, hole)
        base_fill = work.copy()

        source_allowed = self._build_source_region(image_rgb, hole)
        total_steps = 0
        while hole.any():
            if total_steps >= self.max_steps:
                break
            fill_front = self._fill_front(hole)
            if not fill_front.any():
                break
            target_center = self._pick_target(work, hole, confidence, fill_front)
            if target_center is None:
                break
            best_source = self._find_best_source_patch(work, hole, source_allowed, target_center)
            if best_source is None:
                break
            self._copy_patch(work, hole, confidence, target_center, best_source)
            total_steps += 1

        return self._finalize_fill(work, base_fill, hole_seed)

    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image

    def _initialize_hole(self, image: np.ndarray, hole: np.ndarray) -> np.ndarray:
        if self.use_gradient_init:
            return self._initialize_with_plane(image, hole)
        ring = binary_dilation(hole, iterations=12, border_value=0) & (~hole)
        out = image.copy()
        if ring.any():
            fill_color = image[ring].mean(axis=0)
        else:
            fill_color = image[~hole].mean(axis=0)
        out[hole] = np.clip(fill_color, 0, 255).astype(np.uint8)
        return out

    def _initialize_with_plane(self, image: np.ndarray, hole: np.ndarray) -> np.ndarray:
        ring = binary_dilation(hole, iterations=20, border_value=0) & (~hole)
        ys, xs = np.where(ring)
        out = image.copy().astype(np.float32)
        if len(xs) < 6:
            if ring.any():
                out[hole] = image[ring].mean(axis=0)
            return np.clip(out, 0, 255).astype(np.uint8)
        # Quadratic surface fitting to recover low-frequency face illumination gradient.
        A = np.stack(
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
        H = np.stack(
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
            b = image[ys, xs, ch].astype(np.float32)
            coef, *_ = np.linalg.lstsq(A, b, rcond=None)
            out[hole_ys, hole_xs, ch] = H @ coef
        return np.clip(out, 0, 255).astype(np.uint8)

    def _build_source_region(self, image: np.ndarray, hole: np.ndarray) -> np.ndarray:
        if self.source_outer_band > 0:
            outer = binary_dilation(hole, iterations=self.source_outer_band, border_value=0)
        else:
            outer = np.ones_like(hole, dtype=bool)
        if self.source_radius > 0:
            inner = binary_dilation(hole, iterations=self.source_radius, border_value=0)
        else:
            inner = hole.copy()
        ring = outer & (~inner)
        skin_like = self._skin_like_constraint(image, hole)
        brightness_ok = self._brightness_guard(image, hole)
        src = ring & (~hole) & skin_like & brightness_ok
        return src

    def _skin_like_constraint(self, image: np.ndarray, hole: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
        ring = binary_dilation(hole, iterations=18, border_value=0) & (~hole)
        if ring.any():
            mean_lab = lab[ring].mean(axis=0)
            delta = lab - mean_lab[None, None, :]
            dist = np.sqrt((delta * delta).sum(axis=2))
            return dist < 28.0
        return ~hole

    def _brightness_guard(self, image: np.ndarray, hole: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        ring = binary_dilation(hole, iterations=10, border_value=0) & (~hole)
        if not ring.any():
            return np.ones_like(hole, dtype=bool)
        edge_mean = float(gray[ring].mean())
        min_allowed = edge_mean * self.min_brightness_ratio
        return gray >= min_allowed

    def _fill_front(self, hole: np.ndarray) -> np.ndarray:
        known = ~hole
        return hole & binary_dilation(known, iterations=1, border_value=0)

    def _patch_bounds(self, cy: int, cx: int, h: int, w: int) -> tuple[int, int, int, int] | None:
        y0 = cy - self.radius
        x0 = cx - self.radius
        y1 = cy + self.radius + 1
        x1 = cx + self.radius + 1
        if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
            return None
        return y0, x0, y1, x1

    def _pick_target(
        self,
        image: np.ndarray,
        hole: np.ndarray,
        confidence: np.ndarray,
        fill_front: np.ndarray,
    ) -> tuple[int, int] | None:
        h, w = hole.shape
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        hole_f = hole.astype(np.float32)
        nx = sobel(hole_f, axis=1)
        ny = sobel(hole_f, axis=0)
        norm = np.sqrt(nx * nx + ny * ny) + 1e-6
        nx = nx / norm
        ny = ny / norm

        best_priority = -1.0
        best_center: tuple[int, int] | None = None
        ys, xs = np.where(fill_front)
        for cy, cx in zip(ys.tolist(), xs.tolist()):
            bounds = self._patch_bounds(cy, cx, h, w)
            if bounds is None:
                continue
            y0, x0, y1, x1 = bounds
            patch_hole = hole[y0:y1, x0:x1]
            patch_conf = confidence[y0:y1, x0:x1]
            conf_term = float(patch_conf[~patch_hole].sum()) / float(self.patch_size * self.patch_size)
            isophote_x = -grad_y[cy, cx]
            isophote_y = grad_x[cy, cx]
            data_term = abs(isophote_x * nx[cy, cx] + isophote_y * ny[cy, cx]) / 255.0 + 1e-6
            priority = conf_term * ((self.priority_lambda * data_term) ** self.priority_gamma)
            if priority > best_priority:
                best_priority = priority
                best_center = (cy, cx)
        return best_center

    def _find_best_source_patch(
        self,
        image: np.ndarray,
        hole: np.ndarray,
        source_allowed: np.ndarray,
        target_center: tuple[int, int],
    ) -> tuple[int, int] | None:
        h, w = hole.shape
        target_bounds = self._patch_bounds(target_center[0], target_center[1], h, w)
        if target_bounds is None:
            return None
        ty0, tx0, ty1, tx1 = target_bounds
        target_patch = image[ty0:ty1, tx0:tx1]
        target_hole = hole[ty0:ty1, tx0:tx1]
        known_mask = ~target_hole
        if not known_mask.any():
            return None

        image_lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
        target_lab = image_lab[ty0:ty1, tx0:tx1]
        boundary_color = target_patch[known_mask].mean(axis=0)
        boundary_lab = target_lab[known_mask]
        target_patch_f = target_patch.astype(np.float32)
        target_grad_x = cv2.Sobel(target_patch_f, cv2.CV_32F, 1, 0, ksize=3)
        target_grad_y = cv2.Sobel(target_patch_f, cv2.CV_32F, 0, 1, ksize=3)
        best_dist = float("inf")
        best_center: tuple[int, int] | None = None
        if self.source_stride > 1:
            sampled = np.zeros_like(source_allowed, dtype=bool)
            sampled[:: self.source_stride, :: self.source_stride] = True
            source_mask = source_allowed & sampled
        else:
            source_mask = source_allowed
        ys, xs = np.where(source_mask)
        for cy, cx in zip(ys.tolist(), xs.tolist()):
            bounds = self._patch_bounds(cy, cx, h, w)
            if bounds is None:
                continue
            y0, x0, y1, x1 = bounds
            if hole[y0:y1, x0:x1].any():
                continue
            src_patch_rgb = image[y0:y1, x0:x1]
            color_gap = np.linalg.norm(src_patch_rgb.mean(axis=(0, 1)).astype(np.float32) - boundary_color.astype(np.float32))
            if color_gap > self.color_tolerance:
                continue
            src_lab = image_lab[y0:y1, x0:x1]
            # Mean-shifted SSD: compare structure/gradient while reducing absolute color bias.
            src_known = src_lab[known_mask]
            tgt_known = target_lab[known_mask]
            src_centered = src_known - src_known.mean(axis=0, keepdims=True)
            tgt_centered = tgt_known - tgt_known.mean(axis=0, keepdims=True)
            diff = src_centered - tgt_centered
            dist = float((diff * diff).sum())
            src_patch_f = src_patch_rgb.astype(np.float32)
            src_grad_x = cv2.Sobel(src_patch_f, cv2.CV_32F, 1, 0, ksize=3)
            src_grad_y = cv2.Sobel(src_patch_f, cv2.CV_32F, 0, 1, ksize=3)
            grad_dx = src_grad_x[known_mask] - target_grad_x[known_mask]
            grad_dy = src_grad_y[known_mask] - target_grad_y[known_mask]
            grad_cost = float((grad_dx * grad_dx).mean() + (grad_dy * grad_dy).mean()) if known_mask.any() else 0.0
            low_freq_mean_gap = float(np.mean((src_lab.mean(axis=(0, 1)) - boundary_lab.mean(axis=0)) ** 2)) if boundary_lab.size else 0.0
            texture_var = float(np.var(src_lab[known_mask][:, 0])) if boundary_lab.size else 0.0
            base_cost = dist + 0.45 * grad_cost + 0.20 * low_freq_mean_gap - 0.05 * texture_var
            dy = float(cy - target_center[0])
            dx = float(cx - target_center[1])
            patch_distance = np.sqrt(dx * dx + dy * dy)
            sigma = max(self.distance_sigma, 1.0)
            distance_weight = float(np.exp((patch_distance * patch_distance) / (2.0 * sigma * sigma)))
            dist = base_cost * distance_weight + self.proximity_weight * patch_distance
            if dist < best_dist:
                best_dist = dist
                best_center = (cy, cx)
        return best_center

    def _copy_patch(
        self,
        image: np.ndarray,
        hole: np.ndarray,
        confidence: np.ndarray,
        target_center: tuple[int, int],
        source_center: tuple[int, int],
    ) -> None:
        h, w = hole.shape
        tb = self._patch_bounds(target_center[0], target_center[1], h, w)
        sb = self._patch_bounds(source_center[0], source_center[1], h, w)
        if tb is None or sb is None:
            return
        ty0, tx0, ty1, tx1 = tb
        sy0, sx0, sy1, sx1 = sb
        target_hole = hole[ty0:ty1, tx0:tx1]
        if not target_hole.any():
            return
        target_patch = image[ty0:ty1, tx0:tx1].astype(np.float32)
        source_patch = image[sy0:sy1, sx0:sx1].astype(np.float32)
        source_low = cv2.GaussianBlur(source_patch, (0, 0), sigmaX=1.8, sigmaY=1.8)
        source_residual = source_patch - source_low
        if (~target_hole).any():
            source_residual = source_residual - source_residual[~target_hole].mean(axis=0, keepdims=True)
        transfer = target_patch + self.texture_strength * source_residual
        transfer = np.clip(transfer, 0, 255).astype(np.uint8)
        image[ty0:ty1, tx0:tx1][target_hole] = transfer[target_hole]
        patch_conf = confidence[ty0:ty1, tx0:tx1]
        center_conf = float(confidence[target_center[0], target_center[1]])
        patch_conf[target_hole] = center_conf
        confidence[ty0:ty1, tx0:tx1] = patch_conf
        hole[ty0:ty1, tx0:tx1][target_hole] = False

    def _finalize_fill(self, image: np.ndarray, base_fill: np.ndarray, hole: np.ndarray) -> np.ndarray:
        if not hole.any():
            return image
        smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigmaX=3.8, sigmaY=3.8)
        base = base_fill.astype(np.float32)
        dist = distance_transform_edt(hole).astype(np.float32)
        if float(dist.max()) > 0.0:
            feather = np.clip(dist / float(dist.max()), 0.0, 1.0) ** 0.55
        else:
            feather = np.zeros_like(dist, dtype=np.float32)
        alpha = 0.05 + 0.10 * feather
        alpha3 = alpha[..., None]
        result = image.astype(np.float32).copy()
        refined = (1.0 - alpha3) * base + alpha3 * smooth
        center_smooth = cv2.GaussianBlur(refined, (0, 0), sigmaX=2.2, sigmaY=2.2)
        center_weight = np.clip(feather ** 1.6, 0.0, 1.0)[..., None]
        refined = (1.0 - center_weight) * refined + center_weight * center_smooth
        result[hole] = refined[hole]
        return np.clip(result, 0, 255).astype(np.uint8)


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
