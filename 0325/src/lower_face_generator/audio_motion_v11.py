from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio_motion import (
    ANCHOR,
    CHIN,
    GEOMETRY,
    JAW,
    MOTION_STATE_DIM,
    PCA,
    TemporalResidualBlock,
)


@dataclass(frozen=True)
class IdentityFactoredAudioMotionConfig:
    audio_dim: int = 768
    prosody_dim: int = 4
    identity_dim: int = MOTION_STATE_DIM
    model_dim: int = 192
    conv_layers: int = 3
    transformer_layers: int = 3
    attention_heads: int = 6
    dropout: float = 0.1
    max_sequence_length: int = 128
    use_identity_conditioning: bool = True


class IdentityFactoredAudioMotionModel(nn.Module):
    architecture_version = "lower_face_audio_motion_v1_1"

    def __init__(self, cfg: IdentityFactoredAudioMotionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.audio_projection = nn.Sequential(
            nn.Linear(cfg.audio_dim + cfg.prosody_dim, cfg.model_dim),
            nn.LayerNorm(cfg.model_dim),
            nn.SiLU(inplace=True),
        )
        if cfg.use_identity_conditioning:
            self.identity_encoder = nn.Sequential(
                nn.Linear(cfg.identity_dim, cfg.model_dim),
                nn.LayerNorm(cfg.model_dim),
                nn.SiLU(inplace=True),
                nn.Linear(cfg.model_dim, cfg.model_dim),
                nn.SiLU(inplace=True),
            )
            self.identity_film = nn.Linear(cfg.model_dim, cfg.model_dim * 2)
            nn.init.zeros_(self.identity_film.weight)
            nn.init.zeros_(self.identity_film.bias)
        else:
            self.identity_encoder = None
            self.identity_film = None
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
        self,
        wav2vec: torch.Tensor,
        prosody: torch.Tensor,
        identity: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if wav2vec.ndim != 3 or prosody.ndim != 3:
            raise ValueError("Expected wav2vec and prosody sequences [B,T,C]")
        if wav2vec.shape[:2] != prosody.shape[:2]:
            raise ValueError("Audio and prosody sequence shapes differ")
        if identity.ndim != 2 or identity.shape != (
            wav2vec.shape[0],
            self.cfg.identity_dim,
        ):
            raise ValueError("Expected one identity template [B,120] per sequence")
        length = wav2vec.shape[1]
        if length > self.cfg.max_sequence_length:
            raise ValueError(f"Sequence {length} exceeds {self.cfg.max_sequence_length}")
        hidden = self.audio_projection(torch.cat([wav2vec, prosody], dim=-1))
        if self.identity_encoder is not None and self.identity_film is not None:
            identity_hidden = self.identity_encoder(identity)
            scale, bias = self.identity_film(identity_hidden).chunk(2, dim=-1)
            hidden = hidden * (1.0 + 0.25 * torch.tanh(scale[:, None]))
            hidden = hidden + bias[:, None]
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
        outputs["dynamic120"] = torch.cat(list(outputs.values()), dim=-1)
        return outputs


def _standardize_curve(values: torch.Tensor) -> torch.Tensor:
    centered = values - values.mean(dim=1, keepdim=True)
    scale = centered.square().mean(dim=1, keepdim=True).add(1e-5).sqrt()
    return centered / scale


def identity_factored_audio_motion_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    dynamic_mean: torch.Tensor,
    dynamic_scale: torch.Tensor,
    identity_raw: torch.Tensor,
    pca_components: torch.Tensor,
    pca_mean: torch.Tensor,
    chin_regional_index: int,
    velocity_weight: float = 0.20,
    acceleration_weight: float = 0.05,
    regional_weight: float = 0.50,
    variance_weight: float = 0.05,
    consistency_weight: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if prediction.shape != target.shape or prediction.shape[-1] != MOTION_STATE_DIM:
        raise ValueError(f"Invalid dynamic state shapes {prediction.shape}, {target.shape}")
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

    pred_dynamic = prediction * dynamic_scale + dynamic_mean
    target_dynamic = target * dynamic_scale + dynamic_mean
    pred_absolute = pred_dynamic + identity_raw[:, None]
    target_absolute = target_dynamic + identity_raw[:, None]
    pred_region = pred_absolute[..., PCA] @ pca_components + pca_mean
    target_region = target_absolute[..., PCA] @ pca_components + pca_mean
    regional = F.smooth_l1_loss(pred_region, target_region)

    pred_std = prediction.std(dim=(0, 1), unbiased=False)
    target_std = target.std(dim=(0, 1), unbiased=False)
    variance = F.relu(0.5 * target_std.detach() - pred_std).mean()

    chin_from_pca = pred_region.reshape(*pred_region.shape[:2], -1, 3)[
        ..., chin_regional_index, :
    ]
    chin_consistency = F.smooth_l1_loss(
        chin_from_pca, pred_absolute[..., CHIN]
    )
    points = pred_absolute[..., GEOMETRY][..., :80].reshape(
        *pred_absolute.shape[:2], 40, 2
    )
    width = torch.amax(points[..., 0], dim=-1) - torch.amin(
        points[..., 0], dim=-1
    )
    height = torch.amax(points[..., 1], dim=-1) - torch.amin(
        points[..., 1], dim=-1
    )
    geometry_opening = height / width.clamp_min(1e-5)
    jaw_opening = pred_absolute[..., JAW].squeeze(-1)
    jaw_geometry_consistency = F.smooth_l1_loss(
        _standardize_curve(geometry_opening), _standardize_curve(jaw_opening)
    )
    consistency = chin_consistency + jaw_geometry_consistency

    total = (
        semantic
        + velocity_weight * velocity
        + acceleration_weight * acceleration
        + regional_weight * regional
        + variance_weight * variance
        + consistency_weight * consistency
    )
    return total, {
        "semantic": semantic,
        "velocity": velocity,
        "acceleration": acceleration,
        "regional": regional,
        "variance": variance,
        "consistency": consistency,
        "chin_consistency": chin_consistency,
        "jaw_geometry_consistency": jaw_geometry_consistency,
    }


__all__ = [
    "IdentityFactoredAudioMotionConfig",
    "IdentityFactoredAudioMotionModel",
    "identity_factored_audio_motion_loss",
]
