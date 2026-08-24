from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from pose_aware_roi_generator.audio_conditioning import (
    AudioWindowSpec,
    build_wav2vec_window,
    load_wav2vec_features,
)


def _image_tensor(path: str | Path, size: int, grayscale: bool = False) -> torch.Tensor:
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    if image is None:
        raise FileNotFoundError(path)
    interpolation = cv2.INTER_AREA if max(image.shape[:2]) > size else cv2.INTER_LANCZOS4
    image = cv2.resize(image, (size, size), interpolation=interpolation)
    if grayscale:
        return torch.from_numpy(image.astype(np.float32) / 255.0)[None]
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


class ConditionalGFPGANDataset(Dataset):
    """Cached V8 raw ROI composited into the matching 512 GT face."""

    def __init__(
        self,
        manifest: str | Path,
        face_size: int = 512,
        roi_size: int = 192,
        audio_spec: AudioWindowSpec | None = None,
        cache_size: int = 8,
    ) -> None:
        self.manifest = Path(manifest)
        self.rows = _read_jsonl(self.manifest)
        self.face_size = int(face_size)
        self.roi_size = int(roi_size)
        self.audio_spec = audio_spec or AudioWindowSpec(
            video_to_audio_scale=2.0,
            contexts=(1, 2, 3),
            speed_aware=True,
        )
        self.cache_size = max(1, int(cache_size))
        self._audio_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._speed_cache: OrderedDict[str, tuple[np.ndarray, float]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.rows)

    def _audio(self, path: str) -> np.ndarray:
        cached = self._audio_cache.pop(path, None)
        if cached is None:
            cached = load_wav2vec_features(path, self.audio_spec.feature_dim)
        self._audio_cache[path] = cached
        while len(self._audio_cache) > self.cache_size:
            self._audio_cache.popitem(last=False)
        return cached

    def _speed_stats(
        self, path: str, features: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        if not self.audio_spec.speed_aware:
            return None
        from stage1_0319.audio_windows import compute_speed_stats

        cached = self._speed_cache.pop(path, None)
        if cached is None:
            cached = compute_speed_stats(features)
        self._speed_cache[path] = cached
        while len(self._speed_cache) > self.cache_size:
            self._speed_cache.popitem(last=False)
        return cached

    def _compose_raw_face(
        self,
        target: torch.Tensor,
        raw_roi: torch.Tensor,
        alpha_roi: torch.Tensor,
        box: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, y, width, height = [int(value) for value in box.tolist()]
        x = max(0, min(self.face_size - 1, x))
        y = max(0, min(self.face_size - 1, y))
        width = max(1, min(self.face_size - x, width))
        height = max(1, min(self.face_size - y, height))
        raw_fit = F.interpolate(
            raw_roi[None], size=(height, width), mode="bilinear", align_corners=False
        )[0]
        alpha_fit = F.interpolate(
            alpha_roi[None], size=(height, width), mode="bilinear", align_corners=False
        )[0].clamp(0.0, 1.0)
        raw_face = target.clone()
        region = raw_face[:, y : y + height, x : x + width]
        raw_face[:, y : y + height, x : x + width] = (
            raw_fit * alpha_fit + region * (1.0 - alpha_fit)
        )
        alpha_face = target.new_zeros((1, self.face_size, self.face_size))
        alpha_face[:, y : y + height, x : x + width] = alpha_fit
        return raw_face, alpha_face

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        target = _image_tensor(row["target_face"], self.face_size)
        raw_roi = _image_tensor(row["raw_roi"], self.roi_size)
        raw_alpha_roi = _image_tensor(
            row["raw_alpha"], self.roi_size, grayscale=True
        )
        box = torch.as_tensor(row["roi_box"], dtype=torch.int64)
        raw_face, raw_alpha = self._compose_raw_face(
            target, raw_roi, raw_alpha_roi, box
        )
        geometry = np.load(row["geometry81"]).astype(np.float32)
        pose = np.load(row["pose6"]).astype(np.float32)[:6]
        projection_sequence = np.load(
            row["projection63"], mmap_mode="r"
        )
        frame_idx = int(row["frame_idx"])
        projection = np.asarray(
            projection_sequence[frame_idx], dtype=np.float32
        ).copy()
        features = self._audio(row["audio_features"])
        audio_window, audio_center = build_wav2vec_window(
            features,
            frame_idx,
            self.audio_spec,
            speed_stats=self._speed_stats(row["audio_features"], features),
        )
        return {
            "raw_face": raw_face,
            "raw_alpha": raw_alpha,
            "target_face": target,
            "geometry81": torch.from_numpy(geometry),
            "pose6": torch.from_numpy(pose),
            "projection63": torch.from_numpy(projection),
            "roi_box": box,
            "audio_window": torch.from_numpy(audio_window),
            "video_id": row["video_id"],
            "frame_idx": frame_idx,
            "audio_center_idx": int(audio_center),
            "raw_roi_path": row["raw_roi"],
            "target_face_path": row["target_face"],
        }
