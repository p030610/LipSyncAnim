import torch

from lower_face_generator.geometry import LOWER_FACE_POINT_COUNT
from lower_face_generator_v2.temporal_losses import (
    TemporalLossV2Config,
    temporal_lower_face_loss,
    warp_previous_to_current,
)


class _Probe(torch.nn.Module):
    def forward(self, value: torch.Tensor) -> dict[str, torch.Tensor]:
        center = value.mean(dim=(2, 3))[:, :2].sigmoid()
        points = center[:, None].expand(-1, LOWER_FACE_POINT_COUNT, -1)
        return {"points_normalized": points, "teeth_score": center[:, :1]}


def test_identity_anchor_warp_is_identity() -> None:
    value = torch.rand(1, 3, 1, 12, 16)
    points = torch.tensor([[[[2.0, 3.0], [12.0, 3.0], [7.0, 9.0]]] * 3])
    warped = warp_previous_to_current(value, points, points)
    torch.testing.assert_close(warped, value, atol=2e-6, rtol=1e-5)


def test_temporal_loss_is_finite_and_backpropagates() -> None:
    batch, frames, height, width = 1, 4, 16, 20
    output = torch.rand(batch, frames, 3, height, width, requires_grad=True)
    mask = torch.ones(batch, frames, 1, height, width)
    points = torch.rand(batch, frames, LOWER_FACE_POINT_COUNT, 2)
    points[..., 0] *= width - 1
    points[..., 1] *= height - 1
    stability = torch.tensor(
        [[[[3.0, 3.0], [16.0, 3.0], [10.0, 12.0]]] * frames]
    )
    prediction = {
        "output": output,
        "temporal_flow": torch.zeros(batch, frames, 2, height, width, requires_grad=True),
        "temporal_rgb_correction": torch.zeros_like(output),
        "temporal_alpha_correction": torch.zeros_like(mask),
    }
    target = torch.rand_like(output)
    data = {
        "target_rgb": target,
        "target_points_px": points,
        "stability_points_px": stability,
        "edit_mask": mask,
        "inpaint_core_mask": mask,
        "lip_oral_mask": mask,
        "motion_mask": mask,
        "ring_mask": mask,
    }
    loss, metrics = temporal_lower_face_loss(
        prediction, data, _Probe(), TemporalLossV2Config()
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert output.grad is not None
    assert all(torch.isfinite(value) for value in metrics.values())
