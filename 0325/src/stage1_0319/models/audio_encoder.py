from __future__ import annotations

import torch
import torch.nn as nn


class AudioContextEncoder(nn.Module):
    """
    Input:
    - [B, W, F] for a single fixed context window.
    - [B, N, W, F] for N multi-window branches.

    Output: [B, D]
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        dropout: float,
        multi_window_fusion: str = "mean",
        num_window_branches: int = 3,
        fusion_hidden_dim: int = 0,
    ) -> None:
        super().__init__()
        self.multi_window_fusion = multi_window_fusion.strip().lower()
        self.num_window_branches = int(num_window_branches)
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
        self.last_fusion_weights: torch.Tensor | None = None

        if self.multi_window_fusion not in {"mean", "learned_gate"}:
            raise ValueError(f"Unsupported multi_window_fusion={multi_window_fusion!r}")

        if self.multi_window_fusion == "learned_gate":
            gate_hidden = int(fusion_hidden_dim) if int(fusion_hidden_dim) > 0 else hidden_dim
            self.fusion_gate = nn.Sequential(
                nn.Linear(hidden_dim * self.num_window_branches, gate_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(gate_hidden, self.num_window_branches),
            )
        else:
            self.fusion_gate = None

    def _encode_one_window(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected [B, W, F], got shape={tuple(x.shape)}")
        bsz, window, feat = x.shape
        x = self.frame_proj(x.reshape(bsz * window, feat)).view(bsz, window, -1)
        x = self.temporal(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(x[:, window // 2, :])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            bsz, branches, window, feat = x.shape
            encoded = self._encode_one_window(x.reshape(bsz * branches, window, feat))
            encoded = encoded.view(bsz, branches, -1)
            if self.multi_window_fusion == "mean":
                self.last_fusion_weights = None
                return self.norm(encoded.mean(dim=1))

            if branches != self.num_window_branches:
                raise ValueError(
                    "learned_gate fusion was initialized for "
                    f"{self.num_window_branches} branches, but input has {branches}."
                )
            logits = self.fusion_gate(encoded.reshape(bsz, branches * encoded.shape[-1]))
            weights = torch.softmax(logits, dim=-1)
            self.last_fusion_weights = weights.detach()
            fused = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
            return self.norm(fused)
        return self._encode_one_window(x)
