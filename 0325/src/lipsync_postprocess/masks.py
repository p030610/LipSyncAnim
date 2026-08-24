from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np


FRAME_RE = re.compile(r"crop_f(?P<frame>\d+)_p\d+_mask\.(jpg|jpeg|png)$", re.IGNORECASE)


def parse_frame_idx(path: Path) -> int | None:
    match = FRAME_RE.match(path.name)
    if match is None:
        return None
    return int(match.group("frame"))


def sorted_masked_paths(face_root: Path, video_id: str) -> list[Path]:
    masked_dir = face_root / video_id / "masked"
    if not masked_dir.exists():
        raise FileNotFoundError(f"Masked frame directory does not exist: {masked_dir}")
    paths = [p for p in masked_dir.iterdir() if p.is_file() and parse_frame_idx(p) is not None]
    paths = sorted(paths, key=lambda p: (parse_frame_idx(p), p.name))
    if not paths:
        raise RuntimeError(f"No masked mouth frames found in: {masked_dir}")
    return paths


def resample_paths(paths: list[Path], target_len: int) -> list[Path]:
    if target_len <= 0 or len(paths) == target_len:
        return paths
    indices = np.rint(np.linspace(0, len(paths) - 1, target_len)).astype(np.int64)
    return [paths[int(i)] for i in indices]


def extract_dark_hole_mask(masked_bgr: np.ndarray, threshold: int = 8, min_area: int | None = None) -> np.ndarray:
    gray = cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2GRAY)
    dark = (gray <= int(threshold)).astype(np.uint8)
    if min_area is None:
        min_area = max(64, int(masked_bgr.shape[0] * masked_bgr.shape[1] // 2048))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    best_idx = -1
    best_area = 0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area >= min_area and area > best_area:
            best_idx = idx
            best_area = area

    if best_idx < 0:
        height, width = masked_bgr.shape[:2]
        fallback = np.zeros((height, width), dtype=np.uint8)
        fallback[height // 2 : height * 3 // 4, width // 4 : width * 3 // 4] = 1
        return fallback

    hole = (labels == best_idx).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(hole, cv2.MORPH_CLOSE, kernel)


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    nz = cv2.findNonZero(mask.astype(np.uint8))
    if nz is None:
        height, width = mask.shape[:2]
        return width // 4, height // 2, width // 2, height // 4
    x, y, w, h = cv2.boundingRect(nz)
    return int(x), int(y), int(w), int(h)


def clamp_bbox(bbox: tuple[int, int, int, int], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    img_h, img_w = shape
    x, y, w, h = bbox
    x = int(np.clip(x, 0, max(0, img_w - 1)))
    y = int(np.clip(y, 0, max(0, img_h - 1)))
    w = int(np.clip(w, 1, max(1, img_w - x)))
    h = int(np.clip(h, 1, max(1, img_h - y)))
    return x, y, w, h


def expand_bbox(bbox: tuple[int, int, int, int], scale: float, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    cx = x + w * 0.5
    cy = y + h * 0.5
    next_w = max(1.0, w * float(scale))
    next_h = max(1.0, h * float(scale))
    return clamp_bbox((int(round(cx - next_w * 0.5)), int(round(cy - next_h * 0.5)), int(round(next_w)), int(round(next_h))), shape)


def trim_bbox_top(bbox: tuple[int, int, int, int], trim_ratio: float, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    ratio = float(np.clip(trim_ratio, 0.0, 0.95))
    if ratio <= 0.0:
        return bbox
    x, y, w, h = bbox
    trim_px = min(max(0, int(round(h * ratio))), max(0, h - 1))
    return clamp_bbox((x, y + trim_px, w, h - trim_px), shape)


def make_odd(value: int, minimum: int = 1) -> int:
    value = max(minimum, int(value))
    return value if value % 2 == 1 else value + 1


def postprocess_mask(mask: np.ndarray, dilate: int, blur: int) -> np.ndarray:
    mask = mask.astype(np.float32).clip(0.0, 1.0)
    dilate = int(dilate)
    if dilate > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
        mask = cv2.dilate(mask, kernel)

    blur = int(blur)
    if blur > 1:
        blur = make_odd(blur, minimum=3)
        mask = cv2.GaussianBlur(mask, (blur, blur), sigmaX=blur / 4.0)
        max_value = float(mask.max())
        if max_value > 1e-6:
            mask = mask / max_value
    return mask.clip(0.0, 1.0).astype(np.float32)


def build_roi_core_from_masked_frame(
    masked_frame_bgr: np.ndarray,
    output_shape: tuple[int, int],
    bbox_expand: float,
    top_trim: float,
    mask_base: str,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Build the opaque replacement support before any edge feathering."""
    if masked_frame_bgr.shape[:2] != output_shape:
        masked_frame_bgr = cv2.resize(masked_frame_bgr, output_shape[::-1], interpolation=cv2.INTER_LINEAR)

    hole = extract_dark_hole_mask(masked_frame_bgr)
    bbox = expand_bbox(bbox_from_mask(hole), bbox_expand, output_shape)
    x, y, w, h = trim_bbox_top(bbox, top_trim, output_shape)

    gate = np.zeros(output_shape, dtype=np.float32)
    gate[y : y + h, x : x + w] = 1.0
    hole_mask = hole.astype(np.float32) * gate

    if mask_base in {"roi", "union"}:
        core = gate
    elif mask_base in {"hole", "intersection"}:
        core = hole_mask
    else:
        raise ValueError(f"Unsupported mask base for lightweight postprocess: {mask_base}")

    if float(core.max()) <= 1e-6:
        core = hole_mask
    return (core > 0.5).astype(np.float32), (x, y, w, h)


def bbox_gate(
    bbox: tuple[int, int, int, int],
    shape: tuple[int, int],
    expand: float = 1.0,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    x, y, w, h = expand_bbox(bbox, expand, shape)
    gate = np.zeros(shape, dtype=np.float32)
    gate[y : y + h, x : x + w] = 1.0
    return gate, (x, y, w, h)


def dilate_binary_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    binary = (mask > 0.5).astype(np.uint8)
    radius = max(0, int(radius))
    if radius > 0:
        size = radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        binary = cv2.dilate(binary, kernel)
    return binary.astype(np.float32)


def soften_binary_mask(mask: np.ndarray, dilate_radius: int = 0, blur_radius: int = 0) -> np.ndarray:
    soft = dilate_binary_mask(mask, dilate_radius)
    blur_radius = max(0, int(blur_radius))
    if blur_radius > 0:
        size = blur_radius * 2 + 1
        soft = cv2.GaussianBlur(soft, (size, size), sigmaX=max(0.5, blur_radius / 2.0))
        peak = float(soft.max())
        if peak > 1e-6:
            soft /= peak
    return soft.clip(0.0, 1.0).astype(np.float32)


def build_feather_alpha(core_mask: np.ndarray, feather_radius: int) -> np.ndarray:
    """Keep the replacement core opaque and fade only through an outer ring."""
    core = (core_mask > 0.5).astype(np.uint8)
    radius = max(0, int(feather_radius))
    if radius == 0:
        return core.astype(np.float32)

    size = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    outer = cv2.dilate(core, kernel)
    distance = cv2.distanceTransform(outer, cv2.DIST_L2, 5)
    alpha = np.clip(distance / float(radius + 1), 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    alpha[core > 0] = 1.0
    return alpha.astype(np.float32)


def inner_boundary_ring(core_mask: np.ndarray, width: int) -> np.ndarray:
    core = (core_mask > 0.5).astype(np.uint8)
    width = max(1, int(width))
    size = width * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    inner = cv2.erode(core, kernel)
    return np.logical_and(core > 0, inner == 0).astype(np.float32)


def build_roi_mask_from_masked_frame(
    masked_frame_bgr: np.ndarray,
    output_shape: tuple[int, int],
    bbox_expand: float,
    top_trim: float,
    mask_base: str,
    dilate: int,
    blur: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    core, bbox = build_roi_core_from_masked_frame(
        masked_frame_bgr,
        output_shape,
        bbox_expand=bbox_expand,
        top_trim=top_trim,
        mask_base=mask_base,
    )
    return postprocess_mask(core, dilate=dilate, blur=blur), bbox
