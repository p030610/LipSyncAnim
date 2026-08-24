from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from pose_aware_roi_generator.audio_conditioning import AudioWindowSpec

from .dataset import ConditionalGFPGANDataset, _image_tensor


class ConditionalGFPGANV2Dataset(ConditionalGFPGANDataset):
    """V8 raw faces with condition-required mouth corruptions.

    Validation uses a deterministic corruption sequence. Training samples a
    mixture of intact, blurred, downsampled, erased and same-identity swapped
    mouths while keeping the target geometry/audio contract unchanged.
    """

    corruption_names = ("intact", "blur", "downsample", "erase", "swap")

    def __init__(
        self,
        manifest: str | Path,
        face_size: int = 512,
        roi_size: int = 192,
        audio_spec: AudioWindowSpec | None = None,
        cache_size: int = 8,
        training: bool = True,
        corruption_probabilities: tuple[float, ...] = (0.40, 0.20, 0.15, 0.10, 0.15),
    ) -> None:
        super().__init__(manifest, face_size, roi_size, audio_spec, cache_size)
        if len(corruption_probabilities) != len(self.corruption_names):
            raise ValueError("Expected five corruption probabilities")
        total = float(sum(corruption_probabilities))
        if total <= 0:
            raise ValueError("Corruption probabilities must sum to a positive value")
        self.training = bool(training)
        self.corruption_probabilities = tuple(value / total for value in corruption_probabilities)
        self.identity_positions: dict[str, list[int]] = defaultdict(list)
        for position, row in enumerate(self.rows):
            self.identity_positions[self._identity(str(row["video_id"]))].append(position)

    @staticmethod
    def _identity(video_id: str) -> str:
        return video_id.rsplit("_", 1)[0]

    def _mode(self, index: int) -> str:
        if not self.training:
            # Avoid an intact-only validation metric that hides condition collapse.
            return self.corruption_names[index % len(self.corruption_names)]
        return random.choices(
            self.corruption_names, weights=self.corruption_probabilities, k=1
        )[0]

    @staticmethod
    def _masked_replace(
        raw_face: torch.Tensor,
        replacement: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return raw_face * (1.0 - mask) + replacement * mask

    def _swap_face(
        self,
        index: int,
        target: torch.Tensor,
        current_alpha: torch.Tensor,
        current_box: torch.Tensor,
    ) -> torch.Tensor | None:
        identity = self._identity(str(self.rows[index]["video_id"]))
        candidates = [position for position in self.identity_positions[identity] if position != index]
        if not candidates:
            return None
        if self.training:
            other_index = random.choice(candidates)
        else:
            other_index = candidates[index % len(candidates)]
        other = self.rows[other_index]
        other_roi = _image_tensor(other["raw_roi"], self.roi_size)
        # Keep the current target box and mask. Only mouth appearance is swapped.
        alpha_box = self._crop_alpha_to_roi(current_alpha, current_box)
        swapped, _ = self._compose_raw_face(target, other_roi, alpha_box, current_box)
        return swapped

    def _crop_alpha_to_roi(
        self, alpha_face: torch.Tensor, box: torch.Tensor
    ) -> torch.Tensor:
        x, y, width, height = [int(value) for value in box.tolist()]
        crop = alpha_face[:, y : y + height, x : x + width][None]
        return F.interpolate(
            crop, (self.roi_size, self.roi_size), mode="bilinear", align_corners=False
        )[0]

    def __getitem__(self, index: int):
        sample = super().__getitem__(index)
        mode = self._mode(index)
        raw_face = sample["raw_face"]
        raw_alpha = sample["raw_alpha"].clamp(0.0, 1.0)
        if mode == "blur":
            replacement = F.avg_pool2d(raw_face[None], 17, stride=1, padding=8)[0]
            raw_face = self._masked_replace(raw_face, replacement, raw_alpha)
        elif mode == "downsample":
            tiny = F.interpolate(raw_face[None], (64, 64), mode="area")
            replacement = F.interpolate(tiny, (512, 512), mode="bilinear", align_corners=False)[0]
            raw_face = self._masked_replace(raw_face, replacement, raw_alpha)
        elif mode == "erase":
            replacement = F.avg_pool2d(raw_face[None], 41, stride=1, padding=20)[0]
            inner = F.avg_pool2d(raw_alpha[None], 15, stride=1, padding=7)[0]
            inner = (inner > 0.75).to(raw_face.dtype)
            raw_face = self._masked_replace(raw_face, replacement, inner)
        elif mode == "swap":
            swapped = self._swap_face(
                index, sample["target_face"], raw_alpha, sample["roi_box"]
            )
            if swapped is None:
                replacement = F.avg_pool2d(raw_face[None], 17, stride=1, padding=8)[0]
                raw_face = self._masked_replace(raw_face, replacement, raw_alpha)
                mode = "blur_fallback"
            else:
                raw_face = swapped
        sample["raw_face_clean"] = sample["raw_face"]
        sample["raw_face"] = raw_face.clamp(0.0, 1.0)
        sample["corruption_type"] = mode
        sample["corruption_code"] = torch.tensor(
            self.corruption_names.index(mode) if mode in self.corruption_names else 1,
            dtype=torch.int64,
        )
        return sample


__all__ = ["ConditionalGFPGANV2Dataset"]
