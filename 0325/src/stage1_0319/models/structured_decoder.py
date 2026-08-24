from __future__ import annotations

import torch
import torch.nn as nn

from ..topology import MouthTopology


class GraphBlock(nn.Module):
    def __init__(self, node_dim: int, dropout: float) -> None:
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(node_dim, node_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(x)


class StructuredLandmarkDecoder(nn.Module):
    """
    输入: [B, D]
    输出:
    - coords: [B, 40, 2]
    - teeth:  [B, 1]，当前仅作为兼容占位，始终为 0
    """

    def __init__(
        self,
        latent_dim: int,
        node_dim: int,
        num_points: int,
        graph_layers: int,
        dropout: float,
        predict_delta_from_mean: bool = True,
        use_teeth_control: bool = True,
        predict_teeth: bool = False,
    ) -> None:
        super().__init__()
        self.num_points = num_points
        self.predict_delta_from_mean = predict_delta_from_mean
        self.use_teeth_control = use_teeth_control
        self.predict_teeth = predict_teeth
        self.node_queries = nn.Parameter(torch.randn(num_points, node_dim) * 0.02)
        self.audio_to_node = nn.Linear(latent_dim, node_dim)
        self.graph = nn.ModuleList([GraphBlock(node_dim, dropout) for _ in range(graph_layers)])
        self.coord_head = nn.Linear(node_dim, 2)
        self.teeth_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 1),
        )
        self.mean_shape = nn.Parameter(torch.zeros(num_points, 2), requires_grad=False)
        self.topology = MouthTopology(num_points=num_points)

    def _apply_teeth_control(self, coords: torch.Tensor, teeth: torch.Tensor) -> torch.Tensor:
        teeth = teeth.clamp(0.0, 1.0)
        controlled = coords.clone()

        inner_upper = torch.as_tensor(self.topology.inner_upper_nodes, device=coords.device, dtype=torch.long)
        inner_lower = torch.as_tensor(self.topology.inner_lower_nodes, device=coords.device, dtype=torch.long)
        outer_upper = torch.as_tensor(self.topology.outer_upper_nodes, device=coords.device, dtype=torch.long)
        outer_lower = torch.as_tensor(self.topology.outer_lower_nodes, device=coords.device, dtype=torch.long)

        upper_y = controlled[..., inner_upper, 1]
        lower_y = controlled[..., inner_lower, 1]
        center_y = 0.5 * (upper_y.mean(dim=-1, keepdim=True) + lower_y.mean(dim=-1, keepdim=True))
        gap_scale = teeth

        controlled[..., inner_upper, 1] = center_y + gap_scale * (upper_y - center_y)
        controlled[..., inner_lower, 1] = center_y + gap_scale * (lower_y - center_y)

        margin = 0.01 + 0.015 * teeth
        controlled[..., inner_upper, 1] = torch.maximum(
            controlled[..., inner_upper, 1],
            controlled[..., outer_upper, 1] + margin,
        )
        controlled[..., inner_lower, 1] = torch.minimum(
            controlled[..., inner_lower, 1],
            controlled[..., outer_lower, 1] - margin,
        )
        return controlled

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 2:
            raise ValueError(f"Expected [B, D], got shape={tuple(x.shape)}")
        bsz, _ = x.shape
        node_base = self.node_queries.unsqueeze(0).expand(bsz, -1, -1)
        node_cond = self.audio_to_node(x).unsqueeze(1)
        nodes = node_base + node_cond
        for layer in self.graph:
            nodes = layer(nodes)
        coords = self.coord_head(nodes)
        if self.predict_delta_from_mean:
            coords = coords + self.mean_shape.view(1, self.num_points, 2)
        if self.predict_teeth:
            teeth = torch.sigmoid(self.teeth_head(x))
            if self.use_teeth_control:
                coords = self._apply_teeth_control(coords, teeth)
        else:
            # Keep a zero tensor for compatibility with baseline checkpoints.
            teeth = torch.zeros((bsz, 1), device=x.device, dtype=x.dtype)
        return coords, teeth
