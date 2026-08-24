from __future__ import annotations

import torch
import torch.nn as nn


class AudioContextEncoder(nn.Module):
    """
    输入: [B, W, F]
    输出: [B, D]
    """

    def __init__(self, feature_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.frame_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [B, W, F], got shape={tuple(x.shape)}")
        bsz, window, feat = x.shape
        x = self.frame_proj(x.reshape(bsz * window, feat)).view(bsz, window, -1)
        x = self.temporal(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(x[:, window // 2, :])
