from __future__ import annotations

import torch
import torch.nn as nn

from .audio_encoder import AudioContextEncoder
from .structured_decoder import StructuredLandmarkDecoder


class Stage1StructuredAudioToLandmark(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        latent_dim: int,
        node_dim: int,
        num_points: int,
        temporal_layers: int,
        graph_layers: int,
        dropout: float,
        predict_delta_from_mean: bool = True,
        use_teeth_control: bool = True,
        predict_teeth: bool = False,
        audio_fusion: str = "mean",
        audio_fusion_branches: int = 3,
        audio_fusion_hidden_dim: int = 0,
    ) -> None:
        super().__init__()
        self.audio_encoder = AudioContextEncoder(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            multi_window_fusion=audio_fusion,
            num_window_branches=audio_fusion_branches,
            fusion_hidden_dim=audio_fusion_hidden_dim,
        )
        self.latent_proj = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.decoder = StructuredLandmarkDecoder(
            latent_dim=latent_dim,
            node_dim=node_dim,
            num_points=num_points,
            graph_layers=graph_layers,
            dropout=dropout,
            predict_delta_from_mean=predict_delta_from_mean,
            use_teeth_control=use_teeth_control,
            predict_teeth=predict_teeth,
        )

    def forward(self, audio_window_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        frame_token = self.audio_encoder(audio_window_seq)
        latent = self.latent_proj(frame_token)
        coords, teeth = self.decoder(latent)
        geometry = torch.cat([coords.flatten(start_dim=1), teeth], dim=-1)
        return {
            "latent": latent,
            "coords": coords,
            "teeth": teeth,
            "geometry": geometry,
        }
