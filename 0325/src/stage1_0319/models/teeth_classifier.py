from __future__ import annotations

import torch
import torch.nn as nn

from .audio_encoder import AudioContextEncoder


class TeethScoreClassifier(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.audio_encoder = AudioContextEncoder(feature_dim=feature_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 1),
        )

    def forward(self, audio_window_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.audio_encoder(audio_window_seq)
        logits = self.classifier(features)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).to(logits.dtype)
        return {
            "features": features,
            "logits": logits,
            "probs": probs,
            "preds": preds,
        }


class TeethScalarRegressor(nn.Module):
    """Audio-only regressor that predicts one teeth visibility scalar."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dropout: float,
        audio_fusion: str = "mean",
        audio_fusion_branches: int = 1,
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
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 1),
        )

    def forward(self, audio_window_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.audio_encoder(audio_window_seq)
        raw = self.regressor(features)
        score = torch.sigmoid(raw)
        return {
            "features": features,
            "raw": raw,
            "score": score,
        }
