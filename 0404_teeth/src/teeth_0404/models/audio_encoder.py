from __future__ import annotations

import torch
import torch.nn as nn


class AudioContextEncoder(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError(f"hidden_dim must be even for bidirectional GRU, got {hidden_dim}")
        self.frame_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.temporal_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.attn_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [B, W, F], got shape={tuple(x.shape)}")
        bsz, window, feat = x.shape
        x = self.frame_proj(x.reshape(bsz * window, feat)).view(bsz, window, -1)
        conv_input = x.transpose(1, 2)
        x = self.temporal_conv(conv_input).transpose(1, 2) + x
        x, _ = self.temporal_gru(x)
        center_token = x[:, window // 2, :]
        mean_token = x.mean(dim=1)
        attn_weights = torch.softmax(self.attn_score(x).squeeze(-1), dim=1)
        attn_token = torch.sum(x * attn_weights.unsqueeze(-1), dim=1)
        return self.out_proj(torch.cat([center_token, mean_token, attn_token], dim=-1))
