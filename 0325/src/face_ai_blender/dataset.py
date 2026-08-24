from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


FRAME_RE = re.compile(r"crop_f(?P<frame>\d+)_p\d+_mask\.(jpg|jpeg|png)$", re.IGNORECASE)


@dataclass(frozen=True)
class FaceBlendSample:
    video_id: str
    frame_idx: int
    masked_path: Path
    original_path: Path
    roi_path: Path


def parse_frame_idx(path: Path) -> int | None:
    match = FRAME_RE.match(path.name)
    if match is None:
        return None
    return int(match.group("frame"))


def subject_from_video_id(video_id: str) -> str:
    return video_id.split("_", 1)[0]


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_rgb(image: np.ndarray, image_size: int) -> np.ndarray:
    return cv2.resize(image, (int(image_size), int(image_size)), interpolation=cv2.INTER_CUBIC)


def extract_dark_hole_mask(masked_rgb: np.ndarray, threshold: int = 8, min_area: int = 128) -> np.ndarray:
    gray = cv2.cvtColor(masked_rgb, cv2.COLOR_RGB2GRAY)
    dark = (gray <= int(threshold)).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    best_idx = -1
    best_area = 0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < int(min_area):
            continue
        if area > best_area:
            best_area = area
            best_idx = idx
    if best_idx < 0:
        h, w = masked_rgb.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[h // 2 : h * 3 // 4, w // 4 : w * 3 // 4] = 1
        return mask
    mask = (labels == best_idx).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    nz = cv2.findNonZero(mask.astype(np.uint8))
    if nz is None:
        h, w = mask.shape[:2]
        return w // 4, h // 2, w // 2, h // 4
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
    nw = max(1.0, w * float(scale))
    nh = max(1.0, h * float(scale))
    return clamp_bbox((int(round(cx - nw * 0.5)), int(round(cy - nh * 0.5)), int(round(nw)), int(round(nh))), shape)


def fit_roi_to_box(roi: np.ndarray, width: int, height: int, mode: str) -> np.ndarray:
    width = max(1, int(width))
    height = max(1, int(height))
    src_h, src_w = roi.shape[:2]
    if mode == "stretch":
        return cv2.resize(roi, (width, height), interpolation=cv2.INTER_CUBIC)
    if mode == "keep_aspect_pad":
        scale = min(width / max(1, src_w), height / max(1, src_h))
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        left = max(0, (width - new_w) // 2)
        right = max(0, width - new_w - left)
        top = max(0, (height - new_h) // 2)
        bottom = max(0, height - new_h - top)
        return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_REPLICATE)
    if mode == "keep_aspect_crop":
        scale = max(width / max(1, src_w), height / max(1, src_h))
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        x0 = max(0, (new_w - width) // 2)
        y0 = max(0, (new_h - height) // 2)
        return resized[y0 : y0 + height, x0 : x0 + width]
    raise ValueError(f"Unsupported ROI fit mode: {mode}")


def paste_roi_draft(
    original: np.ndarray,
    roi: np.ndarray,
    mask: np.ndarray,
    fit_mode: str = "keep_aspect_crop",
    bbox_expand: float = 1.08,
) -> np.ndarray:
    bbox = expand_bbox(bbox_from_mask(mask), bbox_expand, original.shape[:2])
    x, y, w, h = bbox
    resized = fit_roi_to_box(roi, w, h, mode=fit_mode)
    draft = original.copy()
    local_mask = mask[y : y + h, x : x + w].astype(bool)
    patch = draft[y : y + h, x : x + w]
    patch[local_mask] = resized[local_mask]
    draft[y : y + h, x : x + w] = patch
    return draft


def build_mask_maps(mask: np.ndarray, soft_radius: int = 17, ring_radius: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask_u8 = mask.astype(np.uint8)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (soft_radius, soft_radius))
    expanded = cv2.dilate(mask_u8, dilate_kernel)
    blur = cv2.GaussianBlur(expanded.astype(np.float32), (soft_radius * 2 + 1, soft_radius * 2 + 1), soft_radius / 2.0)
    soft = blur / max(1e-6, float(blur.max()))

    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_radius, ring_radius))
    outer = cv2.dilate(mask_u8, ring_kernel)
    inner = cv2.erode(mask_u8, ring_kernel)
    ring = np.logical_and(outer > 0, inner == 0).astype(np.float32)
    return mask_u8.astype(np.float32), soft.astype(np.float32), ring


def to_tensor(image: np.ndarray) -> torch.Tensor:
    arr = image.astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(mask.astype(np.float32))[None, ...].contiguous()


def list_video_samples(face_root: Path, roi_root: Path, video_ids: list[str]) -> list[FaceBlendSample]:
    samples: list[FaceBlendSample] = []
    for video_id in video_ids:
        subject = subject_from_video_id(video_id)
        masked_dir = face_root / video_id / "masked"
        original_dir = face_root / video_id / "original"
        roi_dir = roi_root / f"{subject}_roi"
        if not masked_dir.exists() or not original_dir.exists() or not roi_dir.exists():
            continue
        for masked_path in sorted(masked_dir.glob("crop_f*_p*_mask.jpg"), key=lambda p: parse_frame_idx(p) or -1):
            frame_idx = parse_frame_idx(masked_path)
            if frame_idx is None:
                continue
            original_path = original_dir / masked_path.name
            roi_path = roi_dir / f"{video_id}_f{frame_idx}.jpg"
            if original_path.exists() and roi_path.exists():
                samples.append(FaceBlendSample(video_id, frame_idx, masked_path, original_path, roi_path))
    return samples


class FaceAiBlenderDataset(Dataset):
    def __init__(
        self,
        face_root: str | Path,
        roi_root: str | Path,
        split_path: str | Path,
        split_name: str,
        image_size: int = 384,
        max_samples: int = 0,
        roi_fit_mode: str = "keep_aspect_crop",
        bbox_expand: float = 1.08,
        original_mouth_dropout: float = 0.75,
        seed: int = 42,
    ) -> None:
        self.face_root = Path(face_root)
        self.roi_root = Path(roi_root)
        self.split_path = Path(split_path)
        self.split_name = split_name
        self.image_size = int(image_size)
        self.roi_fit_mode = roi_fit_mode
        self.bbox_expand = float(bbox_expand)
        self.original_mouth_dropout = float(original_mouth_dropout)
        split = json.loads(self.split_path.read_text(encoding="utf-8"))
        key = f"{split_name}_clips"
        if key not in split:
            raise KeyError(f"Split file has no key: {key}")
        video_ids = list(split[key])
        self.samples = list_video_samples(self.face_root, self.roi_root, video_ids)
        if max_samples and max_samples > 0:
            rng = random.Random(seed)
            rng.shuffle(self.samples)
            self.samples = self.samples[: int(max_samples)]
        if not self.samples:
            raise RuntimeError(f"No samples for split={split_name} face_root={self.face_root} roi_root={self.roi_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        sample = self.samples[index]
        original = resize_rgb(load_rgb(sample.original_path), self.image_size)
        masked = resize_rgb(load_rgb(sample.masked_path), self.image_size)
        roi = resize_rgb(load_rgb(sample.roi_path), self.image_size)

        hole_mask = extract_dark_hole_mask(masked, threshold=8, min_area=max(64, self.image_size * self.image_size // 2048))
        draft = paste_roi_draft(original, roi, hole_mask, fit_mode=self.roi_fit_mode, bbox_expand=self.bbox_expand)
        hard_mask, soft_mask, edge_ring = build_mask_maps(hole_mask)

        original_context = original.copy()
        if random.random() < self.original_mouth_dropout:
            context_mask = soft_mask > 0.05
            original_context[context_mask] = masked[context_mask]

        return {
            "original_context": to_tensor(original_context),
            "masked": to_tensor(masked),
            "draft": to_tensor(draft),
            "target": to_tensor(original),
            "hard_mask": mask_to_tensor(hard_mask),
            "soft_mask": mask_to_tensor(soft_mask),
            "edge_ring": mask_to_tensor(edge_ring),
            "video_id": sample.video_id,
            "frame_idx": int(sample.frame_idx),
        }

