from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .masks import build_union_masks, make_hole_context


def _read_manifest(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Perioral training manifest does not exist: {path}. "
            "Run 0325/scripts/build_perioral_training_dataset.py first."
        )
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        value = json.loads(text)
        if not isinstance(value, list):
            raise TypeError("JSON manifest must contain a list.")
        return value
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _read_rgb(path: Path, size: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[:2] != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_CUBIC)
    return image.astype(np.float32) / 255.0


def _read_mask(path: Path, size: int) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != (size, size):
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.float32)


def _read_vector(root: Path, value: str | list[float], dim: int) -> np.ndarray:
    if isinstance(value, str):
        array = np.load(_resolve(root, value)).astype(np.float32).reshape(-1)
    else:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape[0] != dim:
        raise ValueError(f"Expected vector dim={dim}, got {array.shape}")
    return array


def _to_image_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1).contiguous()


def _to_mask_tensor(mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(mask.astype(np.float32))[None].contiguous()


def _highpass(image: np.ndarray, kernel_size: int = 9) -> np.ndarray:
    low = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=1.6)
    return (image - low).astype(np.float32)


def _affine_source(
    raw: np.ndarray,
    restored: np.ndarray,
    generated_mask: np.ndarray,
    max_shift: float,
    max_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = generated_mask.shape
    scale = random.uniform(1.0 - max_scale, 1.0 + max_scale)
    tx = random.uniform(-max_shift, max_shift)
    ty = random.uniform(-max_shift, max_shift)
    matrix = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), 0.0, scale)
    matrix[:, 2] += (tx, ty)
    raw = cv2.warpAffine(raw, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    restored = cv2.warpAffine(restored, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    generated_mask = cv2.warpAffine(
        generated_mask,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    )
    return raw, restored, (generated_mask > 0.5).astype(np.float32)


def _degrade_source(raw: np.ndarray) -> np.ndarray:
    image = raw.copy()
    if random.random() < 0.5:
        sigma = random.uniform(0.3, 1.6)
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    if random.random() < 0.6:
        gain = random.uniform(0.85, 1.15)
        bias = random.uniform(-0.08, 0.08)
        image = image * gain + bias
    if random.random() < 0.3:
        h, w = image.shape[:2]
        border = random.randint(1, max(1, min(h, w) // 40))
        side = random.choice(("top", "bottom", "left", "right"))
        if side == "top":
            image[:border] = 0.0
        elif side == "bottom":
            image[-border:] = 0.0
        elif side == "left":
            image[:, :border] = 0.0
        else:
            image[:, -border:] = 0.0
    return image.clip(0.0, 1.0)


class PerioralCompletionDataset(Dataset):
    """Manifest dataset built from frozen-renderer predictions.

    Required row keys: original, raw_draft, original_mask, generated_mask,
    geometry81, pose6. ``restored`` and ``target`` are optional. Paths may be
    absolute or relative to the manifest.
    """

    def __init__(
        self,
        manifest: str | Path,
        split: str,
        image_size: int = 384,
        core_dilate: int = 1,
        feather_radius: int = 3,
        augment: bool = False,
        max_shift: float = 3.0,
        max_scale: float = 0.04,
        keep_erode: int = 4,
        keep_feather: int = 2,
        max_samples: int = 0,
    ) -> None:
        self.manifest = Path(manifest)
        self.root = self.manifest.parent
        rows = _read_manifest(self.manifest)
        self.rows = [row for row in rows if row.get("split", "train") == split]
        if max_samples > 0:
            self.rows = self.rows[: int(max_samples)]
        if not self.rows:
            raise RuntimeError(f"No rows for split={split} in {self.manifest}")
        self.image_size = int(image_size)
        self.core_dilate = int(core_dilate)
        self.feather_radius = int(feather_radius)
        self.augment = bool(augment)
        self.max_shift = float(max_shift)
        self.max_scale = float(max_scale)
        self.keep_erode = int(keep_erode)
        self.keep_feather = int(keep_feather)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        row = self.rows[index]
        original = _read_rgb(_resolve(self.root, row["original"]), self.image_size)
        target = _read_rgb(_resolve(self.root, row.get("target", row["original"])), self.image_size)
        raw = _read_rgb(_resolve(self.root, row["raw_draft"]), self.image_size)
        original_mask = _read_mask(_resolve(self.root, row["original_mask"]), self.image_size)
        generated_mask = _read_mask(_resolve(self.root, row["generated_mask"]), self.image_size)

        restored_value = row.get("restored")
        detail_available = 1.0 if restored_value else 0.0
        restored = _read_rgb(_resolve(self.root, restored_value), self.image_size) if restored_value else raw.copy()

        if self.augment:
            raw, restored, generated_mask = _affine_source(
                raw,
                restored,
                generated_mask,
                max_shift=self.max_shift,
                max_scale=self.max_scale,
            )
            raw = _degrade_source(raw)

        masks = build_union_masks(
            original_mask,
            generated_mask,
            core_dilate=self.core_dilate,
            feather_radius=self.feather_radius,
            keep_erode=self.keep_erode,
            keep_feather=self.keep_feather,
        )
        context_hole = make_hole_context(original, masks["core"], fill=0.0)
        geometry81 = _read_vector(self.root, row["geometry81"], 81)
        pose6 = _read_vector(self.root, row["pose6"], 6)

        return {
            "original_rgb": _to_image_tensor(original),
            "target": _to_image_tensor(target),
            "context_hole": _to_image_tensor(context_hole),
            "raw_draft": _to_image_tensor(raw),
            "restored_rgb": _to_image_tensor(restored),
            "restored_detail": _to_image_tensor(_highpass(restored)),
            "original_lip": _to_mask_tensor(masks["original_lip"]),
            "generated_lip": _to_mask_tensor(masks["generated_lip"]),
            "core_mask": _to_mask_tensor(masks["core"]),
            "base_alpha": _to_mask_tensor(masks["base_alpha"]),
            "ring": _to_mask_tensor(masks["ring"]),
            "keep_core": _to_mask_tensor(masks["keep_core"]),
            "keep_alpha": _to_mask_tensor(masks["keep_alpha"]),
            "hole_mask": _to_mask_tensor(masks["hole"]),
            "completion_mask": _to_mask_tensor(masks["completion"]),
            "inner_ring": _to_mask_tensor(masks["inner_ring"]),
            "geometry81": torch.from_numpy(geometry81),
            "pose6": torch.from_numpy(pose6),
            "detail_available": torch.tensor([detail_available], dtype=torch.float32),
            "video_id": str(row.get("video_id", "unknown")),
            "frame_idx": int(row.get("frame_idx", index)),
        }
