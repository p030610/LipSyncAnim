from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from hdtf_pipeline.frontal2d import apply_expression_anchor_to_projection_numpy


class ArticulatoryAnchorNet(nn.Module):
    """Recover articulation translation discarded by geometry normalization."""

    architecture_version = "articulatory_anchor_v1"

    def __init__(self, hidden_channels: int = 256, max_anchor_delta: float = 0.18) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.max_anchor_delta = float(max_anchor_delta)
        self.network = nn.Sequential(
            nn.Linear(81, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_channels, 3),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, geometry81: torch.Tensor) -> torch.Tensor:
        if geometry81.shape[-1] != 81:
            raise ValueError(f"Expected geometry [..., 81], got {tuple(geometry81.shape)}")
        return torch.tanh(self.network(geometry81)) * self.max_anchor_delta


def load_articulatory_anchor(
    checkpoint: str | Path,
    device: torch.device,
) -> tuple[ArticulatoryAnchorNet, dict]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = payload.get("config", {})
    model = ArticulatoryAnchorNet(
        hidden_channels=int(config.get("hidden_channels", 256)),
        max_anchor_delta=float(config.get("max_anchor_delta", 0.18)),
    )
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


@torch.inference_mode()
def expression_aware_projection_sequence(
    model: ArticulatoryAnchorNet,
    source_projection63: np.ndarray,
    source_geometry81: np.ndarray,
    target_geometry81: np.ndarray,
    source_face_scale: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Move a source projection from source articulation to target articulation."""

    source_geometry = np.asarray(source_geometry81, dtype=np.float32)
    target_geometry = np.asarray(target_geometry81, dtype=np.float32)
    projections = np.asarray(source_projection63, dtype=np.float32)
    scales = np.asarray(source_face_scale, dtype=np.float32).reshape(-1)
    length = min(len(source_geometry), len(target_geometry), len(projections), len(scales))
    source_delta_parts: list[np.ndarray] = []
    target_delta_parts: list[np.ndarray] = []
    for start in range(0, length, max(1, int(batch_size))):
        stop = min(length, start + max(1, int(batch_size)))
        source_tensor = torch.from_numpy(source_geometry[start:stop]).to(device)
        target_tensor = torch.from_numpy(target_geometry[start:stop]).to(device)
        source_delta_parts.append(model(source_tensor).float().cpu().numpy())
        target_delta_parts.append(model(target_tensor).float().cpu().numpy())
    source_delta = np.concatenate(source_delta_parts, axis=0)
    target_delta = np.concatenate(target_delta_parts, axis=0)
    adjusted = np.stack(
        [
            apply_expression_anchor_to_projection_numpy(
                projections[index],
                source_delta[index],
                target_delta[index],
                scales[index],
            )
            for index in range(length)
        ],
        axis=0,
    )
    return adjusted.astype(np.float32), source_delta, target_delta


__all__ = [
    "ArticulatoryAnchorNet",
    "expression_aware_projection_sequence",
    "load_articulatory_anchor",
]
