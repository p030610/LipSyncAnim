import torch

from pose_aware_roi_generator.model_v5_dinet import GeometryConditionedDINetGenerator
from pose_aware_roi_generator.model_v6_spatial import SpatialGeometryConditionedDINetGenerator


def test_v6_v5_initialization_preserves_rgb() -> None:
    torch.manual_seed(7)
    v5 = GeometryConditionedDINetGenerator(image_size=64, base_channels=8).eval()
    v6 = SpatialGeometryConditionedDINetGenerator(image_size=64, base_channels=8).eval()
    incompatible = v6.load_state_dict(v5.state_dict(), strict=False)
    assert not incompatible.unexpected_keys

    source = torch.rand(2, 3, 64, 64)
    reference = torch.rand(2, 3, 64, 64)
    geometry = torch.rand(2, 81)
    pose = torch.zeros(2, 6)
    with torch.inference_mode():
        expected = v5(source, reference, geometry, pose)["rgb"]
        actual = v6(source, reference, geometry, pose)["rgb"]
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-7)


def test_v6_spatial_geometry_path_backpropagates() -> None:
    torch.manual_seed(11)
    model = SpatialGeometryConditionedDINetGenerator(image_size=64, base_channels=8)
    source = torch.rand(2, 3, 64, 64)
    reference = torch.rand(2, 3, 64, 64)
    geometry = torch.rand(2, 81)
    pose = torch.zeros(2, 6)

    output = model(source, reference, geometry, pose)
    assert output["geometry_condition"].shape == (2, 9, 64, 64)
    assert output["geometry_lip_mask"].shape == (2, 1, 64, 64)
    loss = output["rgb"].mean() + output["predicted_lip_logits"].mean()
    loss.backward()

    assert model.decoder.lip_logits.weight.grad is not None
    assert model.spatial_source.weight.grad is not None
    assert torch.isfinite(model.spatial_source.weight.grad).all()
