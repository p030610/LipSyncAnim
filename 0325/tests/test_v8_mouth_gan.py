from __future__ import annotations

import torch

from pose_aware_roi_generator.model_v3 import PatchDiscriminator
from pose_aware_roi_generator.train_v8_audio_film import (
    TrainV8Config,
    build_mouth_disc_input,
    rgb_quality_weights,
    weighted_masked_charbonnier,
)


def test_voxceleb_quality_weight_preserves_primary_samples() -> None:
    cfg = TrainV8Config(secondary_rgb_quality_weighting=True)
    batch = {
        "dataset_name": ["hdtf", "voxceleb2"],
        "rgb_resize_scale": torch.tensor([1.0, 3.0]),
        "rgb_native_lip_width": torch.tensor([80.0, 32.0]),
        "rgb_native_lip_height": torch.tensor([40.0, 16.0]),
    }

    weights, secondary = rgb_quality_weights(
        batch,
        cfg,
        torch.device("cpu"),
        2,
    )

    assert torch.equal(secondary, torch.tensor([False, True]))
    assert torch.allclose(weights, torch.tensor([1.0, 2.0 / 3.0]))


def test_mouth_patchgan_crop_is_differentiable() -> None:
    cfg = TrainV8Config(mouth_gan_crop_size=96)
    image = torch.rand(2, 3, 192, 192, requires_grad=True)
    outer = torch.zeros(2, 1, 192, 192)
    outer[:, :, 70:130, 55:145] = 1.0
    lip = outer.clone()
    inner = torch.zeros_like(outer)
    inner[:, :, 88:112, 76:124] = 1.0

    disc_input = build_mouth_disc_input(
        image,
        outer,
        lip,
        inner,
        cfg,
    )
    discriminator = PatchDiscriminator(in_channels=5, base_channels=8)
    logits, features = discriminator(disc_input)
    logits.mean().backward()

    assert disc_input.shape == (2, 5, 96, 96)
    assert features
    assert image.grad is not None


def test_weighted_charbonnier_downweights_low_quality_sample() -> None:
    prediction = torch.zeros(2, 3, 8, 8)
    target = torch.zeros_like(prediction)
    target[1] = 1.0
    mask = torch.ones(2, 1, 8, 8)

    equal = weighted_masked_charbonnier(
        prediction,
        target,
        mask,
        torch.ones(2),
    )
    weighted = weighted_masked_charbonnier(
        prediction,
        target,
        mask,
        torch.tensor([1.0, 0.25]),
    )

    assert weighted < equal
