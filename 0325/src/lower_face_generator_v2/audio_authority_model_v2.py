from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
import torch.nn as nn
import torch.nn.functional as F


ARCHITECTURE_ID_V2: Final = (
    "lower_face_audio_authority_scorer_v2_geometry17_wav2vec17"
)
WINDOW_TOKENS_V2: Final = 17
RANKING_MARGIN_V2: Final = 0.15


@dataclass(frozen=True, slots=True)
class AuthorityInputErrorV2(ValueError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class AuthorityDistancesV2:
    matched: torch.Tensor
    temporal: torch.Tensor
    cross: torch.Tensor
    order: torch.Tensor
    swap: torch.Tensor


class _TemporalEncoderV2(nn.Module):
    def __init__(self, input_dim: int, channels: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, channels)
        self.input_norm = nn.LayerNorm(channels)
        self.activation = nn.SiLU()
        self.temporal_d1 = nn.Conv1d(
            channels, channels, 3, padding=1, dilation=1, groups=channels
        )
        self.temporal_d2 = nn.Conv1d(
            channels, channels, 3, padding=2, dilation=2, groups=channels
        )
        self.attention = nn.Linear(channels, 1)
        self.output_projection = nn.Linear(channels, 64)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(self.input_norm(self.input_projection(value)))
        temporal = hidden.transpose(1, 2)
        temporal = temporal + self.activation(self.temporal_d1(temporal))
        temporal = temporal + self.activation(self.temporal_d2(temporal))
        hidden = temporal.transpose(1, 2)
        weights = torch.softmax(self.attention(hidden), dim=1)
        return F.normalize(self.output_projection((hidden * weights).sum(dim=1)), dim=1)


class SequenceAuthorityScorerV2(nn.Module):
    architecture_id: Final = ARCHITECTURE_ID_V2

    def __init__(self) -> None:
        super().__init__()
        self.audio = _TemporalEncoderV2(768, 96)
        self.geometry = _TemporalEncoderV2(80, 64)

    def forward(
        self,
        audio: torch.Tensor,
        geometry_sequence: torch.Tensor,
        *,
        diagnostic_geometry81: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = audio.shape[0] if audio.ndim > 0 else 0
        if audio.shape != (batch, WINDOW_TOKENS_V2, 768):
            raise AuthorityInputErrorV2(reason="audio must have exact shape [B,17,768]")
        if geometry_sequence.shape != (batch, WINDOW_TOKENS_V2, 80):
            raise AuthorityInputErrorV2(
                reason="geometry_sequence must have exact shape [B,17,80]"
            )
        if diagnostic_geometry81 is not None and diagnostic_geometry81.shape != (batch, 81):
            raise AuthorityInputErrorV2(
                reason="diagnostic_geometry81 must be absent or have shape [B,81]"
            )
        if not torch.isfinite(audio).all() or not torch.isfinite(geometry_sequence).all():
            raise AuthorityInputErrorV2(reason="authority inputs must be finite")
        audio_embedding = self.audio(audio)
        geometry_embedding = self.geometry(geometry_sequence)
        return 1.0 - F.cosine_similarity(audio_embedding, geometry_embedding, dim=1)


def authority_ranking_loss(distances: AuthorityDistancesV2) -> torch.Tensor:
    terms = (
        F.relu(RANKING_MARGIN_V2 + distances.matched - distances.temporal).mean(),
        F.relu(RANKING_MARGIN_V2 + distances.matched - distances.cross).mean(),
        0.25 * F.relu(RANKING_MARGIN_V2 + distances.matched - distances.order).mean(),
        0.25 * F.relu(RANKING_MARGIN_V2 + distances.matched - distances.swap).mean(),
    )
    loss = sum(terms)
    if not torch.isfinite(loss):
        raise AuthorityInputErrorV2(reason="authority ranking loss is nonfinite")
    return loss


__all__ = [
    "ARCHITECTURE_ID_V2",
    "AuthorityDistancesV2",
    "AuthorityInputErrorV2",
    "SequenceAuthorityScorerV2",
    "authority_ranking_loss",
]
