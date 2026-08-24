from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import nn

ARCHITECTURE_ID_V3: Final = (
    "lower_face_audio_authority_scorer_v3_token_local_alignment17"
)
WINDOW_TOKENS_V3: Final = 17
RANKING_MARGIN_V3: Final = 0.15
LOCAL_ALIGNMENT_OFFSETS_V3: Final = (-1, 0, 1)


@dataclass(frozen=True, slots=True)
class AuthorityInputErrorV3(ValueError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class AuthorityDistancesV3:
    matched: torch.Tensor
    temporal: torch.Tensor
    cross: torch.Tensor
    order: torch.Tensor
    swap: torch.Tensor


class SequenceAuthorityScorerV3(nn.Module):
    architecture_id: Final = ARCHITECTURE_ID_V3

    def __init__(self, *, architecture_id: str = ARCHITECTURE_ID_V3) -> None:
        super().__init__()
        if architecture_id != ARCHITECTURE_ID_V3:
            raise AuthorityInputErrorV3(reason="architecture_id is not authority v3")
        channels = 96
        self.audio_projection = nn.Linear(768, channels)
        self.geometry_projection = nn.Linear(80, channels)
        self.audio_norm = nn.LayerNorm(channels)
        self.geometry_norm = nn.LayerNorm(channels)
        self.audio_temporal = nn.Conv1d(
            channels, channels, 3, padding=1, groups=channels
        )
        self.geometry_temporal = nn.Conv1d(
            channels, channels, 3, padding=1, groups=channels
        )
        self.shift_logits = nn.Parameter(torch.zeros(len(LOCAL_ALIGNMENT_OFFSETS_V3)))

    @staticmethod
    def _encode(
        value: torch.Tensor,
        projection: nn.Linear,
        norm: nn.LayerNorm,
        temporal: nn.Conv1d,
    ) -> torch.Tensor:
        hidden = F.silu(norm(projection(value)))
        residual = F.silu(temporal(hidden.transpose(1, 2))).transpose(1, 2)
        return F.normalize(hidden + residual, dim=2)

    def forward(
        self,
        audio: torch.Tensor,
        geometry_sequence: torch.Tensor,
        *,
        diagnostic_geometry81: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not torch.is_tensor(audio) or not torch.is_tensor(geometry_sequence):
            raise AuthorityInputErrorV3(reason="authority inputs must be tensors")
        if diagnostic_geometry81 is not None and not torch.is_tensor(
            diagnostic_geometry81
        ):
            raise AuthorityInputErrorV3(reason="diagnostic_geometry81 must be a tensor")
        batch = audio.shape[0] if audio.ndim > 0 else 0
        if audio.shape != (batch, WINDOW_TOKENS_V3, 768):
            raise AuthorityInputErrorV3(reason="audio must have exact shape [B,17,768]")
        if geometry_sequence.shape != (batch, WINDOW_TOKENS_V3, 80):
            raise AuthorityInputErrorV3(
                reason="geometry_sequence must have exact shape [B,17,80]"
            )
        if diagnostic_geometry81 is not None and diagnostic_geometry81.shape != (
            batch,
            81,
        ):
            raise AuthorityInputErrorV3(
                reason="diagnostic_geometry81 must be absent or have shape [B,81]"
            )
        if not torch.isfinite(audio).all() or not torch.isfinite(
            geometry_sequence
        ).all():
            raise AuthorityInputErrorV3(reason="authority inputs must be finite")
        if diagnostic_geometry81 is not None and not torch.isfinite(
            diagnostic_geometry81
        ).all():
            raise AuthorityInputErrorV3(reason="diagnostic_geometry81 must be finite")

        encoded_audio = self._encode(
            audio, self.audio_projection, self.audio_norm, self.audio_temporal
        )
        encoded_geometry = self._encode(
            geometry_sequence,
            self.geometry_projection,
            self.geometry_norm,
            self.geometry_temporal,
        )
        similarities = []
        for offset in LOCAL_ALIGNMENT_OFFSETS_V3:
            audio_start = max(offset, 0)
            geometry_start = max(-offset, 0)
            width = WINDOW_TOKENS_V3 - abs(offset)
            similarities.append(
                (
                    encoded_audio[:, audio_start : audio_start + width]
                    * encoded_geometry[
                        :, geometry_start : geometry_start + width
                    ]
                )
                .sum(dim=2)
                .mean(dim=1)
            )
        weights = torch.softmax(self.shift_logits, dim=0)
        return 1.0 - (torch.stack(similarities, dim=1) * weights).sum(dim=1)


def authority_ranking_loss_v3(distances: AuthorityDistancesV3) -> torch.Tensor:
    values = (
        distances.matched,
        distances.temporal,
        distances.cross,
        distances.order,
        distances.swap,
    )
    if any(not torch.is_tensor(value) for value in values):
        raise AuthorityInputErrorV3(reason="authority distances must be tensors")
    shape = distances.matched.shape
    if len(shape) != 1 or any(value.shape != shape for value in values[1:]):
        raise AuthorityInputErrorV3(reason="authority distances must share shape [B]")
    if any(not torch.isfinite(value).all() for value in values):
        raise AuthorityInputErrorV3(reason="authority distances must be finite")
    temporal = F.relu(
        RANKING_MARGIN_V3 + distances.matched - distances.temporal
    ).mean()
    cross = F.relu(RANKING_MARGIN_V3 + distances.matched - distances.cross).mean()
    order = 0.25 * F.relu(
        RANKING_MARGIN_V3 + distances.matched - distances.order
    ).mean()
    swap = 0.25 * F.relu(
        RANKING_MARGIN_V3 + distances.matched - distances.swap
    ).mean()
    loss = temporal + cross + order + swap
    if not torch.isfinite(loss):
        raise AuthorityInputErrorV3(reason="authority ranking loss is nonfinite")
    return loss


__all__ = [
    "ARCHITECTURE_ID_V3",
    "LOCAL_ALIGNMENT_OFFSETS_V3",
    "RANKING_MARGIN_V3",
    "WINDOW_TOKENS_V3",
    "AuthorityDistancesV3",
    "AuthorityInputErrorV3",
    "SequenceAuthorityScorerV3",
    "authority_ranking_loss_v3",
]
