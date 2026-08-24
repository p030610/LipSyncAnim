import torch

from lower_face_generator_v2 import (
    GeometryConditionedPatchDiscriminatorV4G,
    build_geometry_conditioned_discriminator_input,
    masked_feature_matching_loss,
    masked_patch_generator_loss,
    masked_patch_hinge_discriminator_loss,
)


def test_geometry_conditioned_discriminator_contract() -> None:
    batch, height, width = 2, 64, 80
    structure = {
        "geometry_fields": torch.rand(batch, 7, height, width),
        "lip_oral": torch.rand(batch, 1, height, width),
        "motion": torch.rand(batch, 1, height, width),
        "edit": torch.rand(batch, 1, height, width),
        "confidence": torch.rand(batch, 1, height, width),
    }
    value = build_geometry_conditioned_discriminator_input(
        torch.rand(batch, 3, height, width),
        torch.rand(batch, 3, height, width),
        structure,
    )
    assert value.shape == (batch, 17, height, width)
    discriminator = GeometryConditionedPatchDiscriminatorV4G(base_channels=8)
    logits, features = discriminator(value)
    assert logits.shape[0:2] == (batch, 1)
    assert len(features) == 4


def test_masked_patch_losses_ignore_outside_region() -> None:
    real = torch.zeros(1, 1, 4, 5)
    fake = torch.zeros_like(real)
    mask = torch.zeros(1, 1, 16, 20)
    mask[..., :8, :10] = 1
    baseline = masked_patch_hinge_discriminator_loss(real, fake, mask)
    real[..., 2:, 3:] = -100
    fake[..., 2:, 3:] = 100
    assert torch.equal(masked_patch_hinge_discriminator_loss(real, fake, mask), baseline)
    assert torch.isfinite(masked_patch_generator_loss(fake, mask))


def test_masked_feature_matching_is_zero_for_equal_features() -> None:
    features = [torch.rand(2, 8, 8, 10), torch.rand(2, 16, 4, 5)]
    mask = torch.ones(2, 1, 32, 40)
    loss = masked_feature_matching_loss(features, [value.clone() for value in features], mask)
    assert torch.equal(loss, torch.zeros_like(loss))
