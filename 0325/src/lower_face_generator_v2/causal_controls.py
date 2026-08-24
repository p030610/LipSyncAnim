from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from lower_face_generator.geometry import JAW_INDICES, LIP_INDICES, LOWER_FACE_INDICES


_POSITION = {landmark: index for index, landmark in enumerate(LOWER_FACE_INDICES)}
LIP_POSITIONS = tuple(_POSITION[index] for index in LIP_INDICES)
JAW_POSITIONS = tuple(_POSITION[index] for index in JAW_INDICES)

# MediaPipe's 40-point lip contract is ordered as outer lower/right-to-left,
# inner lower/right-to-left, outer upper/left-to-right, inner upper/left-to-right.
UPPER_LIP_LOCAL = tuple(range(21, 40))
LOWER_LIP_LOCAL = tuple(index for index in range(40) if index not in UPPER_LIP_LOCAL)
CORNER_LIP_LOCAL = (0, 10, 11, 20, 21, 29, 30, 39)


@dataclass(frozen=True)
class CausalControl:
    name: str
    unit_delta_px: float
    expected_observable: str
    expected_sign: int = 1


CONTROLS = (
    CausalControl("mouth_open", 6.0, "mouth_height"),
    CausalControl("mouth_width", 8.0, "mouth_width"),
    CausalControl("upper_lip_height", 4.0, "upper_lip_height"),
    CausalControl("jaw_open", 7.0, "jaw_center_y"),
    CausalControl("corner_smile", 4.0, "corner_height"),
    CausalControl("teeth", 0.45, "teeth_score"),
)


def _indices(values: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.tensor(values, device=device, dtype=torch.long)


def intervene_geometry(
    geometry81: torch.Tensor,
    target_points_px: torch.Tensor,
    control: str,
    level: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one interpretable articulation intervention in canonical and crop space."""

    if geometry81.shape[-1] != 81 or target_points_px.shape[-2:] != (93, 2):
        raise ValueError("Expected geometry81 [...,81] and target points [...,93,2]")
    geometry = geometry81.clone()
    points = target_points_px.clone()
    lips = geometry[..., :80].reshape(*geometry.shape[:-1], 40, 2).clone()
    projected_lips = points[..., _indices(LIP_POSITIONS, points.device), :]
    upper = _indices(UPPER_LIP_LOCAL, points.device)
    lower = _indices(LOWER_LIP_LOCAL, points.device)
    corners = _indices(CORNER_LIP_LOCAL, points.device)

    config = next((item for item in CONTROLS if item.name == control), None)
    if config is None:
        raise ValueError(f"Unknown causal control: {control}")
    delta = float(level) * config.unit_delta_px
    canonical_width = (
        lips[..., 0].amax(dim=-1) - lips[..., 0].amin(dim=-1)
    ).clamp_min(1e-5)
    canonical_delta = delta / 80.0 * canonical_width

    if control == "mouth_open":
        lips[..., upper, 1] -= canonical_delta[..., None] * 0.5
        lips[..., lower, 1] += canonical_delta[..., None] * 0.5
        projected_lips[..., upper, 1] -= delta * 0.5
        projected_lips[..., lower, 1] += delta * 0.5
    elif control == "mouth_width":
        center = lips[..., 0].mean(dim=-1, keepdim=True)
        factor = 1.0 + float(level) * 0.12
        lips[..., 0] = center + (lips[..., 0] - center) * factor
        center_px = projected_lips[..., 0].mean(dim=-1, keepdim=True)
        projected_lips[..., 0] = center_px + (projected_lips[..., 0] - center_px) * factor
    elif control == "upper_lip_height":
        lips[..., upper, 1] -= canonical_delta[..., None]
        projected_lips[..., upper, 1] -= delta
    elif control == "jaw_open":
        lips[..., lower, 1] += canonical_delta[..., None] * 0.45
        projected_lips[..., lower, 1] += delta * 0.45
        jaw = _indices(JAW_POSITIONS, points.device)
        points[..., jaw, 1] += delta
    elif control == "corner_smile":
        lips[..., corners, 1] -= canonical_delta[..., None]
        projected_lips[..., corners, 1] -= delta
    elif control == "teeth":
        geometry[..., 80] = (geometry[..., 80] + float(level) * config.unit_delta_px).clamp(0, 1)

    geometry[..., :80] = lips.reshape(*geometry.shape[:-1], 80)
    points[..., _indices(LIP_POSITIONS, points.device), :] = projected_lips
    return geometry, points


def coarse_lip_geometry(
    geometry81: torch.Tensor,
    target_points_px: torch.Tensor,
    vertical_scale: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove detailed viseme/teeth while preserving lip placement and width."""

    if not 0.0 <= vertical_scale <= 1.0:
        raise ValueError("vertical_scale must be between zero and one")
    geometry = geometry81.clone()
    points = target_points_px.clone()
    lips = geometry[..., :80].reshape(*geometry.shape[:-1], 40, 2).clone()
    center_y = lips[..., 1].mean(dim=-1, keepdim=True)
    lips[..., 1] = center_y + (lips[..., 1] - center_y) * float(vertical_scale)
    geometry[..., :80] = lips.reshape(*geometry.shape[:-1], 80)
    geometry[..., 80] = 0.0
    positions = _indices(LIP_POSITIONS, points.device)
    projected = points[..., positions, :].clone()
    center_y_px = projected[..., 1].mean(dim=-1, keepdim=True)
    projected[..., 1] = center_y_px + (projected[..., 1] - center_y_px) * float(vertical_scale)
    points[..., positions, :] = projected
    return geometry, points


def articulation_observables(points_px: torch.Tensor, teeth: torch.Tensor) -> dict[str, torch.Tensor]:
    lips = points_px[..., _indices(LIP_POSITIONS, points_px.device), :]
    upper = lips[..., _indices(UPPER_LIP_LOCAL, points_px.device), :]
    lower = lips[..., _indices(LOWER_LIP_LOCAL, points_px.device), :]
    corners = lips[..., _indices(CORNER_LIP_LOCAL, points_px.device), :]
    jaw = points_px[..., _indices(JAW_POSITIONS, points_px.device), :]
    return {
        "mouth_width": lips[..., 0].amax(dim=-1) - lips[..., 0].amin(dim=-1),
        "mouth_height": lower[..., 1].mean(dim=-1) - upper[..., 1].mean(dim=-1),
        "upper_lip_height": -upper[..., 1].mean(dim=-1),
        "lower_lip_y": lower[..., 1].mean(dim=-1),
        "jaw_center_y": jaw[..., 1].mean(dim=-1),
        "corner_height": -corners[..., 1].mean(dim=-1),
        "teeth_score": teeth.squeeze(-1),
    }


def monotonic_fraction(values: list[float], sign: int, tolerance: float = 0.0) -> float:
    differences = np.diff(np.asarray(values, dtype=np.float64)) * int(sign)
    return float(np.mean(differences >= -float(tolerance))) if len(differences) else 1.0


__all__ = [
    "CONTROLS", "CORNER_LIP_LOCAL", "JAW_POSITIONS", "LIP_POSITIONS",
    "LOWER_LIP_LOCAL", "UPPER_LIP_LOCAL", "articulation_observables",
    "coarse_lip_geometry", "intervene_geometry", "monotonic_fraction",
]
