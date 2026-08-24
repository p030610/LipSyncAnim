from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import re


@dataclass
class LetterboxMeta:
    orig_h: int
    orig_w: int
    resized_h: int
    resized_w: int
    top: int
    left: int
    size: int


PAT_MASKED_FRAME = re.compile(r"^crop_f(?P<frame>\d+)_p\d+_mask$", re.IGNORECASE)


def parse_masked_frame_idx(filename: str) -> Optional[int]:
    match = PAT_MASKED_FRAME.match(Path(filename).stem)
    if match is None:
        return None
    return int(match.group("frame"))

def candidate_clean_filenames(filename: str) -> List[str]:
    path = Path(filename)
    stem = path.stem
    suffix = path.suffix
    candidates: List[str] = []
    if stem.endswith("_mask"):
        candidates.append(f"{stem[:-5]}{suffix}")
    candidates.append(filename)
    # Preserve order while removing duplicates.
    seen = set()
    unique: List[str] = []
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        unique.append(candidate)
    return unique


def resolve_clean_image_path(clean_root: Path, video_id: str, filename: str, clean_subdir: str = "original") -> Path:
    subdir_candidates: List[str] = []
    if clean_subdir:
        subdir_candidates.append(clean_subdir)
        if clean_subdir == "crops":
            subdir_candidates.append("crop")
    subdir_candidates.append("")

    filenames = candidate_clean_filenames(filename)
    for subdir in subdir_candidates:
        for candidate_name in filenames:
            if subdir:
                candidate_path = clean_root / video_id / subdir / candidate_name
            else:
                candidate_path = clean_root / video_id / candidate_name
            if candidate_path.exists():
                return candidate_path

    primary_subdir = subdir_candidates[0]
    if primary_subdir:
        return clean_root / video_id / primary_subdir / filenames[0]
    return clean_root / video_id / filenames[0]


def resolve_masked_image_path(masked_root: Path, video_id: str, filename: str, masked_subdir: str = "masked") -> Path:
    if masked_subdir:
        return masked_root / video_id / masked_subdir / filename
    return masked_root / video_id / filename


def collect_fullface_pairs(
    masked_root: Path,
    clean_root: Path,
    masked_subdir: str = "masked",
    clean_subdir: str = "original",
) -> List[Dict[str, object]]:
    pattern = f"{masked_subdir}/*.jpg" if masked_subdir else "*.jpg"
    items: List[Dict[str, object]] = []
    masked_candidates = [p for p in masked_root.rglob(pattern) if p.is_file() and not p.name.startswith(".")]
    masked_candidates = sorted(
        masked_candidates,
        key=lambda p: (
            p.parents[1].name if masked_subdir else p.parent.name,
            parse_masked_frame_idx(p.name) if parse_masked_frame_idx(p.name) is not None else 10**9,
            p.name,
        ),
    )
    for masked_path in masked_candidates:
        if masked_subdir and masked_path.parent.name != masked_subdir:
            continue
        video_id = masked_path.parents[1].name if masked_subdir else masked_path.parent.name
        clean_path = resolve_clean_image_path(clean_root, video_id, masked_path.name, clean_subdir=clean_subdir)
        if not clean_path.exists():
            continue
        items.append(
            {
                "video_id": video_id,
                "filename": masked_path.name,
                "masked_path": masked_path,
                "clean_path": clean_path,
            }
        )
    return items


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def extract_largest_dark_hole_mask(masked_rgb: np.ndarray, dark_threshold: int = 8, min_area: int = 256) -> np.ndarray:
    gray = cv2.cvtColor(masked_rgb, cv2.COLOR_RGB2GRAY)
    dark = (gray <= int(dark_threshold)).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    best_idx = -1
    best_area = 0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < int(min_area):
            continue
        if area > best_area:
            best_idx = idx
            best_area = area
    if best_idx < 0:
        h, w = gray.shape
        fallback = np.zeros((h, w), dtype=np.uint8)
        x = int(round(w * 0.22))
        y = int(round(h * 0.58))
        bw = int(round(w * 0.56))
        bh = int(round(h * 0.18))
        fallback[y : y + bh, x : x + bw] = 1
        return fallback
    mask = (labels == best_idx).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    nz = cv2.findNonZero(mask.astype(np.uint8))
    if nz is None:
        h, w = mask.shape[:2]
        return 0, 0, w, h
    x, y, bw, bh = cv2.boundingRect(nz)
    return int(x), int(y), int(bw), int(bh)


def build_boundary_band(mask: np.ndarray, radius: int = 8) -> np.ndarray:
    radius = max(1, int(radius))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    dilated = cv2.dilate(mask.astype(np.uint8), kernel)
    boundary = np.clip(dilated - mask.astype(np.uint8), 0, 1)
    return boundary.astype(np.uint8)


def degrade_roi_crop(crop_rgb: np.ndarray, roi_size: int, train_mode: bool = True) -> np.ndarray:
    roi_size = max(16, int(roi_size))
    roi = cv2.resize(crop_rgb, (roi_size, roi_size), interpolation=cv2.INTER_AREA)
    if train_mode:
        low = max(18, roi_size // 3)
        small = int(np.random.randint(low, roi_size + 1))
    else:
        small = max(24, roi_size // 2)
    if small < roi_size:
        roi = cv2.resize(roi, (small, small), interpolation=cv2.INTER_AREA)
        roi = cv2.resize(roi, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)
    sigma = float(np.random.uniform(0.25, 1.2) if train_mode else 0.6)
    k = max(3, int(round(sigma * 3)) * 2 + 1)
    roi = cv2.GaussianBlur(roi, (k, k), sigmaX=sigma)
    if train_mode and float(np.random.rand()) < 0.35:
        alpha = float(np.random.uniform(0.92, 1.08))
        beta = float(np.random.uniform(-8.0, 8.0))
        roi = np.clip(roi.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
    return roi


def compose_roi_patch_into_face(masked_rgb: np.ndarray, roi_rgb: np.ndarray, hole_mask: np.ndarray) -> np.ndarray:
    x, y, bw, bh = bbox_from_mask(hole_mask)
    resized = cv2.resize(roi_rgb, (bw, bh), interpolation=cv2.INTER_LINEAR)
    out = masked_rgb.copy()
    crop_mask = hole_mask[y : y + bh, x : x + bw].astype(bool)
    patch = out[y : y + bh, x : x + bw]
    patch[crop_mask] = resized[crop_mask]
    out[y : y + bh, x : x + bw] = patch
    return out


def build_synthetic_pasted_face(masked_rgb: np.ndarray, clean_rgb: np.ndarray, hole_mask: np.ndarray, roi_size: int, train_mode: bool = True) -> np.ndarray:
    x, y, bw, bh = bbox_from_mask(hole_mask)
    crop = clean_rgb[y : y + bh, x : x + bw]
    synthetic_roi = degrade_roi_crop(crop, roi_size=roi_size, train_mode=train_mode)
    return compose_roi_patch_into_face(masked_rgb, synthetic_roi, hole_mask)


def compute_letterbox_meta(height: int, width: int, size: int) -> LetterboxMeta:
    scale = min(size / float(width), size / float(height))
    resized_w = max(1, int(round(width * scale)))
    resized_h = max(1, int(round(height * scale)))
    top = (size - resized_h) // 2
    left = (size - resized_w) // 2
    return LetterboxMeta(
        orig_h=int(height),
        orig_w=int(width),
        resized_h=int(resized_h),
        resized_w=int(resized_w),
        top=int(top),
        left=int(left),
        size=int(size),
    )


def apply_letterbox_rgb(rgb: np.ndarray, meta: LetterboxMeta, pad_value: int = 0) -> np.ndarray:
    resized = cv2.resize(rgb, (meta.resized_w, meta.resized_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((meta.size, meta.size, 3), pad_value, dtype=np.uint8)
    canvas[meta.top : meta.top + meta.resized_h, meta.left : meta.left + meta.resized_w] = resized
    return canvas


def apply_letterbox_mask(mask: np.ndarray, meta: LetterboxMeta, pad_value: int = 0) -> np.ndarray:
    resized = cv2.resize(mask.astype(np.uint8), (meta.resized_w, meta.resized_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((meta.size, meta.size), pad_value, dtype=np.uint8)
    canvas[meta.top : meta.top + meta.resized_h, meta.left : meta.left + meta.resized_w] = resized
    return canvas


def undo_letterbox_rgb(canvas_rgb: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    crop = canvas_rgb[meta.top : meta.top + meta.resized_h, meta.left : meta.left + meta.resized_w]
    if crop.shape[0] == meta.orig_h and crop.shape[1] == meta.orig_w:
        return crop
    return cv2.resize(crop, (meta.orig_w, meta.orig_h), interpolation=cv2.INTER_LINEAR)


def rgb_uint8_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255.0)


def mask_uint8_to_tensor(mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(mask[None, ...].copy()).float()
