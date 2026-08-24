from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lipsync_postprocess.blending import blend_with_mask
from lipsync_postprocess.color import TemporalBoundaryColorMatcher
from lipsync_postprocess.inpainting import inpaint_original_mouth
from lipsync_postprocess.masks import build_feather_alpha, inner_boundary_ring


class PostprocessMaskTests(unittest.TestCase):
    def test_clean_plate_changes_only_erase_support(self) -> None:
        background = np.full((64, 64, 3), 160, dtype=np.uint8)
        background[27:37, 20:44] = 20
        erase = np.zeros((64, 64), dtype=np.float32)
        erase[24:40, 17:47] = 1.0

        clean = inpaint_original_mouth(background, erase, radius=5.0, method="telea")

        self.assertTrue(np.array_equal(clean[erase < 0.5], background[erase < 0.5]))
        self.assertGreater(float(clean[30:34, 27:37].mean()), float(background[30:34, 27:37].mean()))

    def test_feather_keeps_core_opaque(self) -> None:
        core = np.zeros((64, 64), dtype=np.float32)
        core[24:40, 20:44] = 1.0
        alpha = build_feather_alpha(core, feather_radius=7)

        self.assertTrue(np.all(alpha[24:40, 20:44] == 1.0))
        self.assertEqual(float(alpha[0, 0]), 0.0)
        self.assertTrue(np.any((alpha > 0.0) & (alpha < 1.0)))

    def test_laplacian_accepts_normalized_soft_mask(self) -> None:
        source = np.full((63, 61, 3), (40, 120, 220), dtype=np.uint8)
        target = np.full((63, 61, 3), (80, 100, 130), dtype=np.uint8)
        core = np.zeros((63, 61), dtype=np.float32)
        core[20:45, 18:43] = 1.0
        mask = build_feather_alpha(core, feather_radius=5)

        result = blend_with_mask(source, target, mask, strength=1.0, laplacian_levels=5, method="laplacian")

        self.assertEqual(result.shape, target.shape)
        self.assertLess(float(np.abs(result[31, 30].astype(np.int16) - source[31, 30]).mean()), 2.0)

    def test_lab_matching_reduces_boundary_difference(self) -> None:
        target = np.full((64, 64, 3), (120, 145, 170), dtype=np.uint8)
        source = np.full((64, 64, 3), (98, 132, 188), dtype=np.uint8)
        core = np.zeros((64, 64), dtype=np.float32)
        core[18:46, 14:50] = 1.0
        ring = inner_boundary_ring(core, width=5)
        mouth = np.zeros_like(core)
        mouth[26:38, 23:41] = 1.0
        ring[mouth > 0.5] = 0.0

        matcher = TemporalBoundaryColorMatcher(strength=1.0, mouth_strength=0.0, ema=0.0)
        corrected, _ = matcher.apply(source, target, ring, mouth)
        source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
        target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
        corrected_lab = cv2.cvtColor(corrected, cv2.COLOR_BGR2LAB).astype(np.float32)
        valid = ring > 0.5
        before = np.linalg.norm(source_lab[valid] - target_lab[valid], axis=1).mean()
        after = np.linalg.norm(corrected_lab[valid] - target_lab[valid], axis=1).mean()

        self.assertLess(float(after), float(before))


if __name__ == "__main__":
    unittest.main()
