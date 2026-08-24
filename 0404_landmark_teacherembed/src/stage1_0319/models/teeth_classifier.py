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
