from __future__ import annotations

import pytest
import torch

from lower_face_generator_v2.causal_controls import (
    CONTROLS,
    articulation_observables,
    intervene_geometry,
    monotonic_fraction,
    coarse_lip_geometry,
)


def sample() -> tuple[torch.Tensor, torch.Tensor]:
    geometry = torch.zeros(1, 81)
    geometry[0, :80] = torch.linspace(-0.4, 0.4, 80)
    geometry[0, 80] = 0.5
    points = torch.zeros(1, 93, 2)
    points[0, :, 0] = torch.linspace(90, 230, 93)
    points[0, :, 1] = torch.linspace(100, 190, 93)
    return geometry, points


@pytest.mark.parametrize("control", [value.name for value in CONTROLS])
def test_control_moves_only_cloned_tensors_and_expected_observable(control: str) -> None:
    geometry, points = sample()
    before_geometry, before_points = geometry.clone(), points.clone()
    low_geometry, low_points = intervene_geometry(geometry, points, control, -1.0)
    high_geometry, high_points = intervene_geometry(geometry, points, control, 1.0)
    definition = next(value for value in CONTROLS if value.name == control)
    low = articulation_observables(low_points, low_geometry[..., 80:81])
    high = articulation_observables(high_points, high_geometry[..., 80:81])
    assert float(high[definition.expected_observable] - low[definition.expected_observable]) > 0
    assert torch.equal(geometry, before_geometry)
    assert torch.equal(points, before_points)


def test_unknown_control_is_rejected() -> None:
    geometry, points = sample()
    with pytest.raises(ValueError, match="Unknown causal control"):
        intervene_geometry(geometry, points, "unknown", 1.0)


def test_probe_noise_tolerance_accepts_subpixel_reversal_but_not_wrong_direction() -> None:
    assert monotonic_fraction([1.0, 0.85, 1.5, 1.4], 1, tolerance=0.25) == 1.0
    assert monotonic_fraction([3.0, 2.0, 1.0], 1, tolerance=0.25) == 0.0


def test_coarse_geometry_preserves_width_and_removes_opening_and_teeth() -> None:
    geometry, points = sample()
    geometry[0, 80] = 0.8
    coarse_geometry, coarse_points = coarse_lip_geometry(geometry, points)
    original = articulation_observables(points, geometry[..., 80:81])
    coarse = articulation_observables(coarse_points, coarse_geometry[..., 80:81])
    assert torch.allclose(original["mouth_width"], coarse["mouth_width"])
    assert coarse["mouth_height"].abs().item() < original["mouth_height"].abs().item()
    assert coarse_geometry[0, 80] == 0
