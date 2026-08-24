from __future__ import annotations

import torch
import torch.nn as nn

from .audio_encoder import AudioContextEncoder


class TeethScoreClassifier(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        geometry_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        mid_dim = max(latent_dim // 2, 64)
        self.audio_encoder = AudioContextEncoder(feature_dim=feature_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.geometry_encoder = nn.Sequential(
            nn.Linear(geometry_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, 1),
        )

    def forward(
        self,
        audio_window_seq: torch.Tensor,
        geometry: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        audio_features = self.audio_encoder(audio_window_seq)
        geometry_latent = self.geometry_encoder(geometry)
        features = self.fusion(torch.cat([audio_features, geometry_latent], dim=-1))
        logits = self.classifier(features)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).to(logits.dtype)
        return {
            "features": features,
            "audio_features": audio_features,
            "geometry_features": geometry_latent,
            "logits": logits,
            "probs": probs,
            "preds": preds,
        }
