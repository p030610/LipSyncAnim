from __future__ import annotations

import torch

from pose_aware_roi_generator.model_v5_dinet import (
    GeometryConditionedDINetGenerator,
    rectangular_hole_mask,
)
from pose_aware_roi_generator.stable_syncnet_loss import composite_generated_rois


def test_rectangular_hole_is_geometry_independent() -> None:
    image = torch.ones(2, 3, 64, 64)
    mask = rectangular_hole_mask(image, width_ratio=0.5, height_ratio=0.25, center_y_ratio=0.5)
    assert mask.shape == (2, 1, 64, 64)
    assert torch.equal(mask[0], mask[1])
    assert int(mask[0].sum()) == 32 * 16


def test_v5_forward_preserves_pixels_outside_feather_support() -> None:
    torch.manual_seed(4)
    model = GeometryConditionedDINetGenerator(image_size=64, base_channels=8, feather_radius=3)
    source = torch.rand(2, 3, 64, 64)
    reference = torch.rand(2, 3, 64, 64)
    geometry = torch.rand(2, 81)
    pose = torch.rand(2, 6)
    out = model(source, reference, geometry, pose)

    support = torch.nn.functional.max_pool2d(out["hole_mask"], kernel_size=7, stride=1, padding=3)
    outside = (support == 0).expand_as(source)
    assert out["rgb"].shape == source.shape
    assert torch.equal(out["rgb"][outside], source[outside])
    assert out["feature_confidence"].shape == (2, 1, 16, 16)


def test_v5_deformation_path_has_gradients() -> None:
    torch.manual_seed(8)
    model = GeometryConditionedDINetGenerator(image_size=32, base_channels=8)
    source = torch.rand(1, 3, 32, 32)
    reference = torch.rand(1, 3, 32, 32)
    geometry = torch.rand(1, 81)
    pose = torch.rand(1, 6)
    loss = model(source, reference, geometry, pose)["rgb"].mean()
    loss.backward()
    assert model.deformation.translation.weight.grad is not None
    assert torch.isfinite(model.deformation.translation.weight.grad).all()


def test_syncnet_face_composite_preserves_roi_gradient() -> None:
    generated = torch.rand(1, 2, 3, 16, 16, requires_grad=True)
    faces = torch.zeros(1, 2, 3, 32, 32)
    boxes = torch.tensor([[[8, 18, 24, 28], [7, 17, 25, 29]]])
    composite = composite_generated_rois(generated, faces, boxes)

    assert composite.shape == faces.shape
    assert torch.equal(composite[:, :, :, :8, :], faces[:, :, :, :8, :])
    composite.sum().backward()
    assert generated.grad is not None
    assert torch.isfinite(generated.grad).all()
    assert generated.grad.abs().sum() > 0
