import numpy as np
import torch

from lower_face_generator.geometry import LOWER_FACE_POINT_COUNT
from lower_face_generator_v2.rasterizer import LowerFaceRasterizerV2, project_geometry_to_crop


def test_projection19_replay_to_rectangular_crop() -> None:
    rng = np.random.default_rng(17)
    geometry = torch.from_numpy(rng.normal(0.0, 0.1, (2, LOWER_FACE_POINT_COUNT, 3)).astype(np.float32))
    rotation = torch.eye(3).flatten().repeat(2, 1)
    origin = torch.tensor([[0.4, -0.3, 0.1], [0.5, -0.2, 0.0]])
    scale = torch.tensor([[200.0], [180.0]])
    original_to_face = torch.tensor(
        [[[1.2, 0.0, 20.0], [0.0, 1.2, 15.0]], [[1.1, 0.0, 10.0], [0.0, 1.1, 18.0]]]
    )
    projection = torch.cat([rotation, origin, scale, original_to_face.flatten(1)], dim=1)
    face_to_crop = torch.tensor(
        [[[0.625, 0.0, -25.0], [0.0, 0.625, -80.0]]] * 2
    )

    replay = project_geometry_to_crop(geometry, projection, face_to_crop)
    camera = geometry * scale[:, None] + origin[:, None]
    original = torch.stack([camera[..., 0], -camera[..., 1]], dim=-1)
    face = torch.matmul(original, original_to_face[..., :2].transpose(-1, -2)) + original_to_face[:, None, :, 2]
    expected = torch.matmul(face, face_to_crop[..., :2].transpose(-1, -2)) + face_to_crop[:, None, :, 2]

    torch.testing.assert_close(replay, expected, atol=1e-4, rtol=1e-5)


def test_rectangular_rasterizer_shapes_and_axis_normalization() -> None:
    points = torch.zeros(2, LOWER_FACE_POINT_COUNT, 2)
    points[..., 0] = torch.linspace(40.25, 278.75, LOWER_FACE_POINT_COUNT)
    points[..., 1] = torch.linspace(50.5, 220.5, LOWER_FACE_POINT_COUNT)
    target = points.clone()
    target[..., 0] += 3.2
    target[..., 1] -= 4.0
    allowed = torch.ones(2, 1, 128, 160)
    rasterizer = LowerFaceRasterizerV2((256, 320), sigma=1.5)

    result = rasterizer(points, target, allowed)

    assert result["condition"].shape == (2, 8, 256, 320)
    assert result["dx"].abs().max() <= 3.2 / 320.0 + 1e-4
    assert result["dy"].abs().max() <= 4.0 / 256.0 + 1e-4
    assert float(result["lip_heat"].sum()) > 0.0
    assert torch.all(result["allowed"] == 1.0)


def test_rectangular_rasterizer_is_differentiable() -> None:
    source = torch.full((1, LOWER_FACE_POINT_COUNT, 2), 100.25, requires_grad=True)
    target = torch.full((1, LOWER_FACE_POINT_COUNT, 2), 110.75, requires_grad=True)
    allowed = torch.ones(1, 1, 256, 320)
    result = LowerFaceRasterizerV2((256, 320), sigma=0.0)(source, target, allowed)

    result["condition"].square().mean().backward()

    assert source.grad is not None
    assert target.grad is not None
    assert torch.isfinite(source.grad).all()
    assert torch.isfinite(target.grad).all()
