from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LabTransform:
    gain: np.ndarray
    offset: np.ndarray


class TemporalBoundaryColorMatcher:
    def __init__(
        self,
        strength: float = 0.85,
        mouth_strength: float = 0.15,
        ema: float = 0.90,
        gain_limit: float = 0.12,
        l_offset_limit: float = 18.0,
        chroma_offset_limit: float = 12.0,
        min_pixels: int = 32,
    ) -> None:
        self.strength = float(np.clip(strength, 0.0, 1.0))
        self.mouth_strength = float(np.clip(mouth_strength, 0.0, 1.0))
        self.ema = float(np.clip(ema, 0.0, 0.9999))
        self.gain_limit = max(0.0, float(gain_limit))
        self.offset_limit = np.array(
            [max(0.0, float(l_offset_limit)), max(0.0, float(chroma_offset_limit)), max(0.0, float(chroma_offset_limit))],
            dtype=np.float32,
        )
        self.min_pixels = max(1, int(min_pixels))
        self.previous: LabTransform | None = None

    @staticmethod
    def _valid_skin_like_pixels(source_bgr: np.ndarray, target_bgr: np.ndarray, sample_mask: np.ndarray) -> np.ndarray:
        valid = sample_mask > 0.5
        source_hsv = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2HSV)
        target_hsv = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2HSV)
        valid &= source_hsv[:, :, 2] > 20
        valid &= target_hsv[:, :, 2] > 20
        valid &= source_hsv[:, :, 2] < 250
        valid &= target_hsv[:, :, 2] < 250
        valid &= source_hsv[:, :, 1] < 180
        valid &= target_hsv[:, :, 1] < 180
        return valid

    def _estimate(self, source_bgr: np.ndarray, target_bgr: np.ndarray, sample_mask: np.ndarray) -> LabTransform | None:
        valid = self._valid_skin_like_pixels(source_bgr, target_bgr, sample_mask)
        if int(valid.sum()) < self.min_pixels:
            return None

        source_lab = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        target_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        source_values = source_lab[valid]
        target_values = target_lab[valid]

        source_median = np.median(source_values, axis=0)
        target_median = np.median(target_values, axis=0)
        source_mad = np.median(np.abs(source_values - source_median), axis=0) * 1.4826
        target_mad = np.median(np.abs(target_values - target_median), axis=0) * 1.4826
        gain = target_mad / np.maximum(source_mad, 3.0)
        gain = np.clip(gain, 1.0 - self.gain_limit, 1.0 + self.gain_limit)
        offset = target_median - source_median * gain
        offset = np.clip(offset, -self.offset_limit, self.offset_limit)
        return LabTransform(gain.astype(np.float32), offset.astype(np.float32))

    def _temporal_filter(self, transform: LabTransform | None) -> LabTransform:
        if transform is None:
            if self.previous is not None:
                return self.previous
            return LabTransform(np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32))
        if self.previous is None:
            filtered = transform
        else:
            filtered = LabTransform(
                gain=self.previous.gain * self.ema + transform.gain * (1.0 - self.ema),
                offset=self.previous.offset * self.ema + transform.offset * (1.0 - self.ema),
            )
        self.previous = filtered
        return filtered

    def apply(
        self,
        source_bgr: np.ndarray,
        target_bgr: np.ndarray,
        sample_mask: np.ndarray,
        mouth_mask: np.ndarray,
    ) -> tuple[np.ndarray, LabTransform]:
        transform = self._temporal_filter(self._estimate(source_bgr, target_bgr, sample_mask))
        source_lab = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        corrected_lab = source_lab * transform.gain[None, None, :] + transform.offset[None, None, :]
        corrected_lab = np.uint8(np.clip(corrected_lab, 0, 255))
        corrected_bgr = cv2.cvtColor(corrected_lab, cv2.COLOR_LAB2BGR).astype(np.float32)

        mouth = np.clip(mouth_mask.astype(np.float32), 0.0, 1.0)
        spatial_strength = self.strength * (1.0 - mouth * (1.0 - self.mouth_strength))
        out = source_bgr.astype(np.float32) * (1.0 - spatial_strength[:, :, None])
        out += corrected_bgr * spatial_strength[:, :, None]
        return np.uint8(np.clip(out, 0, 255)), transform
