from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from perioral_completion.dataset import PerioralCompletionDataset
from perioral_completion.masks import build_union_masks, composite_completed_rgb, composite_region_preserving_rgb
from perioral_completion.model import PerioralCompletionNet, RegionPreservingPerioralNet
from perioral_completion.infer import inject_gfpgan_mouth


class PerioralMaskTests(unittest.TestCase):
    def test_region_partition_preserves_inner_generated_mouth(self) -> None:
        original = np.zeros((64, 64), dtype=np.float32)
        generated = np.zeros_like(original)
        original[25:39, 15:43] = 1.0
        generated[23:41, 22:49] = 1.0
        masks = build_union_masks(original, generated, keep_erode=3, keep_feather=2)

        self.assertGreater(float(masks["keep_core"].sum()), 0.0)
        self.assertTrue(np.all(masks["keep_core"] <= generated))
        self.assertTrue(np.all(masks["keep_alpha"][masks["keep_core"] > 0.5] == 1.0))
        self.assertGreater(float(masks["hole"][30, 18]), 0.5)
        self.assertEqual(float(masks["keep_core"][30, 18]), 0.0)

    def test_union_core_is_opaque_and_feather_is_soft(self) -> None:
        original = np.zeros((64, 64), dtype=np.float32)
        generated = np.zeros_like(original)
        original[27:37, 18:39] = 1.0
        generated[25:39, 25:47] = 1.0
        masks = build_union_masks(original, generated, core_dilate=1, feather_radius=4)

        self.assertTrue(np.all(masks["base_alpha"][masks["core"] > 0.5] == 1.0))
        self.assertTrue(np.any((masks["base_alpha"] > 0.0) & (masks["base_alpha"] < 1.0)))
        self.assertGreater(float(masks["core"][30, 20]), 0.5)
        self.assertGreater(float(masks["core"][30, 44]), 0.5)

    def test_composite_preserves_outside_and_replaces_core(self) -> None:
        original = torch.zeros(1, 3, 32, 32)
        completed = torch.ones_like(original)
        core = torch.zeros(1, 1, 32, 32)
        core[:, :, 12:20, 10:22] = 1.0
        base = core.clone()
        delta = torch.randn_like(core) * 10.0
        result, alpha = composite_completed_rgb(completed, original, core, base, delta)

        self.assertTrue(torch.all(result[:, :, 12:20, 10:22] == 1.0))
        self.assertTrue(torch.all(alpha[:, :, 12:20, 10:22] == 1.0))
        self.assertTrue(torch.all(result[:, :, :8, :] == 0.0))

    def test_region_composite_keeps_gfpgan_core_and_completes_hole(self) -> None:
        original = torch.zeros(1, 3, 16, 16)
        restored = torch.ones_like(original)
        completed = torch.full_like(original, 0.5)
        keep = torch.zeros(1, 1, 16, 16)
        keep[:, :, 6:10, 7:9] = 1.0
        core = torch.zeros_like(keep)
        core[:, :, 4:12, 4:12] = 1.0
        result, _, source = composite_region_preserving_rgb(
            completed, restored, original, keep, core, core, torch.zeros_like(core)
        )

        self.assertTrue(torch.all(source[:, :, 6:10, 7:9] == 1.0))
        self.assertTrue(torch.all(result[:, :, 4:6, 4:12] == 0.5))
        self.assertTrue(torch.all(result[:, :, :3, :] == 0.0))


class PerioralModelTests(unittest.TestCase):
    def test_region_model_bypasses_completion_inside_keep(self) -> None:
        batch, size = 1, 32
        model = RegionPreservingPerioralNet(base_channels=8)
        original = torch.zeros(batch, 3, size, size)
        restored = torch.ones_like(original)
        mask = torch.zeros(batch, 1, size, size)
        mask[:, :, 12:20, 12:20] = 1.0
        geometry = torch.zeros(batch, 81)
        pose = torch.zeros(batch, 6)
        out = model(
            original,
            original,
            original,
            restored,
            original,
            mask,
            mask,
            mask,
            mask,
            mask,
            mask,
            geometry,
            pose,
        )
        self.assertTrue(torch.all(out["source_rgb"][:, :, 12:20, 12:20] == 1.0))

    def test_gfpgan_rgb_is_confined_to_generated_lip(self):
        completed = torch.zeros(1, 3, 16, 16)
        restored = torch.ones_like(completed)
        detail = torch.zeros_like(completed)
        mask = torch.zeros(1, 1, 16, 16)
        mask[:, :, 5:11, 6:10] = 1.0

        source, amount = inject_gfpgan_mouth(completed, restored, detail, mask, "rgb", 1.0, 0)

        self.assertTrue(torch.allclose(source[:, :, 5:11, 6:10], torch.ones(1, 3, 6, 4)))
        self.assertEqual(float(source[:, :, 0, 0].sum()), 0.0)
        self.assertTrue(torch.equal(amount, mask))

    def test_forward_shapes_and_alpha_constraints(self) -> None:
        batch, size = 2, 64
        model = PerioralCompletionNet(base_channels=16)
        original = torch.rand(batch, 3, size, size)
        context = original.clone()
        raw = torch.rand_like(original)
        detail = torch.zeros_like(original)
        original_lip = torch.zeros(batch, 1, size, size)
        generated_lip = torch.zeros_like(original_lip)
        core = torch.zeros_like(original_lip)
        core[:, :, 25:39, 20:44] = 1.0
        base = core.clone()
        geometry = torch.zeros(batch, 81)
        pose = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]]).repeat(batch, 1)

        out = model(original, context, raw, detail, original_lip, generated_lip, core, base, geometry, pose)

        self.assertEqual(tuple(out["rgb"].shape), (batch, 3, size, size))
        self.assertEqual(tuple(out["alpha"].shape), (batch, 1, size, size))
        self.assertTrue(torch.all(out["alpha"][core > 0.5] == 1.0))
        outside = core.expand_as(out["rgb"]) < 0.5
        self.assertTrue(torch.allclose(out["rgb"][outside], original[outside]))


class PerioralDatasetTests(unittest.TestCase):
    def test_manifest_builds_union_hole_without_original_mouth_leak(self) -> None:
        with tempfile.TemporaryDirectory() as temp_name:
            root = Path(temp_name)
            image = np.full((48, 48, 3), 180, dtype=np.uint8)
            raw = image.copy()
            raw[20:31, 17:34] = (40, 40, 80)
            original_mask = np.zeros((48, 48), dtype=np.uint8)
            generated_mask = np.zeros_like(original_mask)
            original_mask[21:29, 15:31] = 255
            generated_mask[19:31, 20:36] = 255
            cv2.imwrite(str(root / "original.png"), image)
            cv2.imwrite(str(root / "raw.png"), raw)
            cv2.imwrite(str(root / "original_mask.png"), original_mask)
            cv2.imwrite(str(root / "generated_mask.png"), generated_mask)
            row = {
                "split": "train",
                "original": "original.png",
                "raw_draft": "raw.png",
                "original_mask": "original_mask.png",
                "generated_mask": "generated_mask.png",
                "geometry81": [0.0] * 81,
                "pose6": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            }
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")

            dataset = PerioralCompletionDataset(manifest, split="train", image_size=48, augment=False)
            sample = dataset[0]
            core = sample["core_mask"][0] > 0.5

            self.assertTrue(torch.all(sample["context_hole"][:, core] == 0.0))
            self.assertEqual(tuple(sample["geometry81"].shape), (81,))
            self.assertEqual(tuple(sample["pose6"].shape), (6,))


if __name__ == "__main__":
    unittest.main()
