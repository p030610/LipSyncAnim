from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


GEOMETRY = slice(0, 81)
ANCHOR = slice(81, 84)
CHIN = slice(84, 87)
JAW = slice(87, 88)
PCA = slice(88, 120)
MOTION_STATE_DIM = 120


@dataclass(frozen=True)
class AudioMotionModelConfig:
    audio_dim: int = 768
    prosody_dim: int = 4
    model_dim: int = 384
    conv_layers: int = 4
    transformer_layers: int = 4
    attention_heads: int = 8
    dropout: float = 0.1
    max_sequence_length: int = 128


class TemporalResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.conv = nn.Conv1d(
            channels, channels, 3, padding=dilation, dilation=dilation
        )
        self.output = nn.Sequential(
            nn.SiLU(inplace=True), nn.Dropout(dropout), nn.Conv1d(channels, channels, 1)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = values
        values = self.norm(values).transpose(1, 2)
        values = self.output(self.conv(values)).transpose(1, 2)
        return residual + values


class TemporalAudioMotionModel(nn.Module):
    architecture_version = "lower_face_audio_motion_v1"

    def __init__(self, cfg: AudioMotionModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_projection = nn.Sequential(
            nn.Linear(cfg.audio_dim + cfg.prosody_dim, cfg.model_dim),
            nn.LayerNorm(cfg.model_dim),
            nn.SiLU(inplace=True),
        )
        self.position = nn.Parameter(
            torch.zeros(1, cfg.max_sequence_length, cfg.model_dim)
        )
        nn.init.normal_(self.position, std=0.01)
        self.temporal_convs = nn.ModuleList(
            [
                TemporalResidualBlock(cfg.model_dim, 2**index, cfg.dropout)
                for index in range(cfg.conv_layers)
            ]
        )
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.attention_heads,
            dim_feedforward=cfg.model_dim * 4,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=cfg.transformer_layers, enable_nested_tensor=False
        )
        self.final_norm = nn.LayerNorm(cfg.model_dim)
        self.geometry_head = nn.Linear(cfg.model_dim, 81)
        self.anchor_head = nn.Linear(cfg.model_dim, 3)
        self.chin_head = nn.Linear(cfg.model_dim, 3)
        self.jaw_head = nn.Linear(cfg.model_dim, 1)
        self.pca_head = nn.Linear(cfg.model_dim, 32)

    def forward(
        self, wav2vec: torch.Tensor, prosody: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if wav2vec.ndim != 3 or prosody.ndim != 3:
            raise ValueError("Expected wav2vec and prosody sequences [B,T,C]")
        if wav2vec.shape[:2] != prosody.shape[:2]:
            raise ValueError("Audio and prosody sequence shapes differ")
        length = wav2vec.shape[1]
        if length > self.cfg.max_sequence_length:
            raise ValueError(f"Sequence {length} exceeds {self.cfg.max_sequence_length}")
        hidden = self.input_projection(torch.cat([wav2vec, prosody], dim=-1))
        hidden = hidden + self.position[:, :length]
        for block in self.temporal_convs:
            hidden = block(hidden)
        hidden = self.final_norm(self.transformer(hidden))
        outputs = {
            "geometry81": self.geometry_head(hidden),
            "anchor3": self.anchor_head(hidden),
            "chin3": self.chin_head(hidden),
            "jaw1": self.jaw_head(hidden),
            "pca32": self.pca_head(hidden),
        }
        outputs["state120"] = torch.cat(list(outputs.values()), dim=-1)
        return outputs


def audio_motion_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    state_mean: torch.Tensor,
    state_scale: torch.Tensor,
    pca_components: torch.Tensor,
    velocity_weight: float = 0.20,
    acceleration_weight: float = 0.05,
    regional_weight: float = 0.50,
    variance_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if prediction.shape != target.shape or prediction.shape[-1] != MOTION_STATE_DIM:
        raise ValueError(f"Invalid motion state shapes {prediction.shape}, {target.shape}")
    weights = prediction.new_ones(MOTION_STATE_DIM)
    weights[ANCHOR] = 2.0
    weights[CHIN] = 2.0
    weights[JAW] = 2.0
    weights[PCA] = 1.5
    semantic = F.smooth_l1_loss(prediction, target, reduction="none")
    semantic = (semantic * weights).mean()
    pred_velocity = torch.diff(prediction, dim=1)
    target_velocity = torch.diff(target, dim=1)
    velocity = F.smooth_l1_loss(pred_velocity, target_velocity)
    if prediction.shape[1] >= 3:
        acceleration = F.smooth_l1_loss(
            torch.diff(pred_velocity, dim=1), torch.diff(target_velocity, dim=1)
        )
    else:
        acceleration = prediction.new_zeros(())
    pred_denorm = prediction * state_scale + state_mean
    target_denorm = target * state_scale + state_mean
    pred_region = pred_denorm[..., PCA] @ pca_components
    target_region = target_denorm[..., PCA] @ pca_components
    regional = F.smooth_l1_loss(pred_region, target_region)
    pred_std = prediction.std(dim=(0, 1), unbiased=False)
    target_std = target.std(dim=(0, 1), unbiased=False)
    variance = F.relu(0.5 * target_std.detach() - pred_std).mean()
    total = (
        semantic
        + velocity_weight * velocity
        + acceleration_weight * acceleration
        + regional_weight * regional
        + variance_weight * variance
    )
    return total, {
        "semantic": semantic,
        "velocity": velocity,
        "acceleration": acceleration,
        "regional": regional,
        "variance": variance,
    }


__all__ = [
    "ANCHOR", "CHIN", "GEOMETRY", "JAW", "MOTION_STATE_DIM", "PCA",
    "AudioMotionModelConfig", "TemporalAudioMotionModel", "audio_motion_loss",
]
