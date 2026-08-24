import torch

from pose_aware_roi_generator.model_v7_geometry_driven import (
    DenseLandmarkWarp,
    GeometryDrivenDINetGenerator,
    GeometryImageProbe,
)
from pose_aware_roi_generator.rasterizer import INNER_LIP_ORDER, OUTER_LIP_ORDER


def mouth_geometry(batch_size: int) -> torch.Tensor:
    points = torch.zeros(batch_size, 40, 2)
    for order, radius_x, radius_y in (
        (OUTER_LIP_ORDER, 0.36, 0.18),
        (INNER_LIP_ORDER, 0.22, 0.08),
    ):
        angle = torch.arange(len(order), dtype=torch.float32) * (2.0 * torch.pi / len(order))
        contour = torch.stack((radius_x * torch.cos(angle), radius_y * torch.sin(angle)), dim=1)
        points[:, list(order)] = contour
    return torch.cat((points.flatten(1), torch.zeros(batch_size, 1)), dim=1)


def test_dense_landmark_warp_is_identity_for_equal_geometry() -> None:
    torch.manual_seed(5)
    warp = DenseLandmarkWarp(image_size=32, sigma=5.0)
    reference = torch.rand(2, 3, 32, 32)
    points = torch.rand(2, 40, 2) * 31.0
    warped, confidence, _ = warp(reference, points, points)
    torch.testing.assert_close(warped, reference, rtol=0.0, atol=2e-6)
    assert confidence.shape == (2, 1, 32, 32)


def test_v7_geometry_changes_rgb_and_backpropagates() -> None:
    torch.manual_seed(13)
    model = GeometryDrivenDINetGenerator(
        image_size=64,
        base_channels=8,
        refiner_channels=8,
        minimum_warp_mix=0.25,
    )
    source = torch.rand(2, 3, 64, 64)
    reference = torch.rand(2, 3, 64, 64)
    geometry = mouth_geometry(2).requires_grad_(True)
    reference_geometry = mouth_geometry(2)
    pose = torch.zeros(2, 6)

    output = model(source, reference, geometry, pose, reference_geometry, pose)
    changed_geometry = geometry.detach().clone()
    changed_geometry[:, 0:80:2] += 0.12
    changed = model(source, reference, changed_geometry, pose, reference_geometry, pose)

    assert output["geometry_inner_mouth_mask"].shape == (2, 1, 64, 64)
    assert float((output["rgb"] - changed["rgb"]).detach().abs().mean()) > 1e-5
    output["rgb"].mean().backward()
    assert geometry.grad is not None
    assert torch.isfinite(geometry.grad).all()
    assert float(geometry.grad.abs().sum()) > 0.0


def test_spatial_probe_output_shape_and_range() -> None:
    probe = GeometryImageProbe(base_channels=8)
    prediction = probe(torch.rand(2, 3, 64, 64), torch.zeros(2, 6))
    assert prediction.shape == (2, 81)
    assert torch.all((prediction[:, 80] >= 0.0) & (prediction[:, 80] <= 1.0))
