import torch

from perioral_alignment.model import GeometryAnchoredAlignNet


def conditions(batch: int = 1):
    angles = torch.linspace(0.0, 2.0 * torch.pi, 41)[:-1]
    points = torch.stack([0.50 * torch.cos(angles), 0.20 * torch.sin(angles)], dim=1)
    geometry = torch.cat([points.flatten(), torch.tensor([0.5])])[None].repeat(batch, 1)
    pose = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]]).repeat(batch, 1)
    projection = torch.zeros(batch, 63)
    projection[:, :9] = torch.eye(3).flatten()
    projection[:, 12:17] = torch.tensor([96.0, 96.0, 50.0, 0.0, 1.0])
    projection[:, 57:63] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    return geometry, pose, projection


def test_forward_is_bounded_and_preserves_pixels_outside_support():
    torch.manual_seed(1)
    model = GeometryAnchoredAlignNet(base_channels=4, max_flow_pixels=5.0).eval()
    source = torch.rand(1, 3, 192, 192)
    candidate = torch.rand_like(source)
    alpha = torch.zeros(1, 1, 192, 192)
    alpha[..., 70:125, 55:138] = 1.0
    geometry, pose, projection = conditions()
    with torch.inference_mode():
        output = model(source, candidate, alpha, geometry, pose, projection)
    assert output["output"].shape == source.shape
    assert output["flow"].abs().max() <= 5.0 + 1e-5
    outside = output["union"] < 1e-6
    assert torch.equal(output["output"].masked_select(outside.expand_as(source)), source.masked_select(outside.expand_as(source)))
    assert float(output["union"].mean()) < 0.35


def test_generated_core_is_opaque_and_ring_is_bounded():
    model = GeometryAnchoredAlignNet(base_channels=4).eval()
    source = torch.zeros(1, 3, 192, 192)
    candidate = torch.ones_like(source)
    alpha = torch.ones(1, 1, 192, 192)
    geometry, pose, projection = conditions()
    with torch.inference_mode():
        output = model(source, candidate, alpha, geometry, pose, projection)
    assert torch.all(output["alpha"] >= output["core"])
    assert torch.all(output["ring_alpha"] <= output["ring"] + 1e-6)
    assert torch.all(output["hole"] * output["core"] < 1e-4)
