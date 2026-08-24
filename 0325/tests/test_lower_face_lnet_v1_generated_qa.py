from __future__ import annotations

import numpy as np
import pytest
import torch

from lower_face_generator_v2.evaluation_lnet_v1 import EvaluationContractError
from lower_face_generator_v2.generated_metrics_lnet_v1 import (
    branch_head_metrics,
    masked_reconstruction_metrics,
    target_filled_lpips_inputs,
)


class RecordingPerceptual(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.prediction: torch.Tensor | None = None

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.prediction = prediction.detach().clone()
        return (prediction - target).square().mean((1, 2, 3), keepdim=True)


def test_completed_pre_alpha_is_primary_reconstruction_surface() -> None:
    # Given
    target = np.zeros((1, 3, 16, 16), dtype=np.float32)
    completed = np.ones_like(target)
    final_output = target.copy()
    edit = np.ones((1, 1, 16, 16), dtype=np.float32)
    mouth = edit.copy()

    # When
    result = masked_reconstruction_metrics(completed, target, edit, mouth)

    # Then
    assert result.editable_mse == pytest.approx(1.0)
    assert result.surface == "completed_lower_face_pre_alpha"
    assert not np.array_equal(completed, final_output)


def test_spatial_ssim_uses_local_11_by_11_window() -> None:
    # Given
    target = np.zeros((1, 3, 16, 16), dtype=np.float32)
    completed = target.copy()
    completed[:, :, 8, 8] = 1
    support = np.zeros((1, 1, 16, 16), dtype=np.float32)
    support[:, :, 8, 8] = 1

    # When
    result = masked_reconstruction_metrics(completed, target, support, support)

    # Then
    assert result.editable_ssim == pytest.approx(0.05878909)


def test_lpips_crop_fills_exterior_from_target() -> None:
    # Given
    prediction = torch.ones((1, 3, 12, 12))
    target = torch.zeros_like(prediction)
    support = torch.zeros((1, 1, 12, 12))
    support[:, :, 4:8, 4:8] = 1

    # When
    filled, expected = target_filled_lpips_inputs(prediction, target, support, (2, 10, 2, 10))

    # Then
    assert torch.equal(filled[:, :, 0, 0], expected[:, :, 0, 0])
    assert torch.equal(filled[:, :, 2:6, 2:6], torch.ones((1, 3, 4, 4)))


def test_each_branch_head_is_scored_only_on_its_ownership_support() -> None:
    # Given
    target = np.zeros((1, 3, 4, 6), dtype=np.float32)
    heads = np.ones((1, 3, 3, 4, 6), dtype=np.float32)
    ownership = np.zeros((1, 3, 4, 6), dtype=np.float32)
    ownership[:, 0, :, :2] = 1
    ownership[:, 1, :, 2:4] = 1
    ownership[:, 2, :, 4:] = 1
    heads[:, 0, :, :, 2:] = 9
    heads[:, 1, :, :, :2] = 9

    # When
    metrics = branch_head_metrics(heads, target, ownership)

    # Then
    assert [item.mse for item in metrics] == pytest.approx([1.0, 1.0, 1.0])
    assert [item.support_pixels for item in metrics] == [8, 8, 8]


@pytest.mark.parametrize(
    "bad_mask",
    (
        np.zeros((1, 1, 4, 4), dtype=np.float32),
        np.full((1, 1, 4, 4), 0.5, dtype=np.float32),
        np.full((1, 1, 4, 4), np.nan, dtype=np.float32),
    ),
)
def test_reconstruction_rejects_invalid_supports(bad_mask: np.ndarray) -> None:
    # Given
    rgb = np.zeros((1, 3, 4, 4), dtype=np.float32)

    # When / Then
    with pytest.raises(EvaluationContractError):
        masked_reconstruction_metrics(rgb, rgb, bad_mask, bad_mask)
