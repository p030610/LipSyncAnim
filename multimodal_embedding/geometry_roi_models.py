from __future__ import annotations

import torch
import torch.nn as nn


class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AudioGeometryRegressor(nn.Module):
    def __init__(
        self,
        feature_dim: int = 768,
        context_frames: int = 2,
        hidden_dim: int = 1024,
        latent_dim: int = 768,
        geometry_dim: int = 81,
        teacher_embed_dim: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.context_frames = int(context_frames)
        input_dim = feature_dim * (2 * self.context_frames + 1)
        self.backbone = nn.Sequential(
            MLPBlock(input_dim, hidden_dim, dropout=dropout),
            MLPBlock(hidden_dim, hidden_dim, dropout=dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(latent_dim, geometry_dim)
        self.teacher_embed_head = nn.Linear(latent_dim, int(teacher_embed_dim)) if int(teacher_embed_dim) > 0 else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        latent = self.backbone(x)
        geometry = self.head(latent)
        teacher_embed = self.teacher_embed_head(latent) if self.teacher_embed_head is not None else None
        return latent, geometry, teacher_embed


class AudioGeometrySequenceRegressor(nn.Module):
    def __init__(
        self,
        feature_dim: int = 768,
        context_frames: int = 2,
        hidden_dim: int = 1024,
        latent_dim: int = 768,
        geometry_dim: int = 81,
        teacher_embed_dim: int = 0,
        num_viseme_classes: int = 64,
        temporal_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.context_frames = int(context_frames)
        input_dim = feature_dim * (2 * self.context_frames + 1)
        temporal_hidden = max(64, hidden_dim // 2)
        self.frame_encoder = nn.Sequential(
            MLPBlock(input_dim, hidden_dim, dropout=dropout),
            MLPBlock(hidden_dim, hidden_dim, dropout=dropout),
        )
        self.temporal = nn.GRU(
            input_size=hidden_dim,
            hidden_size=temporal_hidden,
            num_layers=max(1, int(temporal_layers)),
            dropout=dropout if temporal_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.latent_proj = nn.Sequential(
            nn.Linear(temporal_hidden * 2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.geometry_head = nn.Linear(latent_dim, geometry_dim)
        self.teacher_embed_head = nn.Linear(latent_dim, int(teacher_embed_dim)) if int(teacher_embed_dim) > 0 else None
        self.viseme_head = nn.Linear(latent_dim, num_viseme_classes) if num_viseme_classes > 0 else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        encoded = self.frame_encoder(x)
        temporal_out, _ = self.temporal(encoded)
        latent = self.latent_proj(temporal_out)
        geometry = self.geometry_head(latent)
        teacher_embed = self.teacher_embed_head(latent) if self.teacher_embed_head is not None else None
        logits = self.viseme_head(latent) if self.viseme_head is not None else None
        return latent, geometry, teacher_embed, logits


class GeometryRefToLatent(nn.Module):
    def __init__(
        self,
        geometry_dim: int = 81,
        pose_dim: int = 0,
        latent_dim: int = 768,
        hidden_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pose_dim = int(max(0, pose_dim))
        fused_input_dim = int(geometry_dim) + self.pose_dim
        self.geometry_encoder = nn.Sequential(
            MLPBlock(fused_input_dim, hidden_dim, dropout=dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.delta_head = nn.Sequential(
            MLPBlock(latent_dim * 2, hidden_dim, dropout=dropout),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(
        self,
        z_ref: torch.Tensor,
        geometry: torch.Tensor,
        pose: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pose_dim > 0:
            if pose is None:
                pose = torch.zeros(
                    geometry.shape[0],
                    self.pose_dim,
                    dtype=geometry.dtype,
                    device=geometry.device,
                )
            geo_input = torch.cat([geometry, pose], dim=-1)
        else:
            geo_input = geometry
        z_geo = self.geometry_encoder(geo_input)
        delta = self.delta_head(torch.cat([z_ref, z_geo], dim=-1))
        return z_ref + delta, z_geo
