from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from stage1_0319.models.audio_encoder import AudioContextEncoder

from .model_v2 import ResidualBlock
from .model_v5_dinet import (
    ChannelAffineDeformation,
    ConvNormAct,
    FeatureEncoder,
    GeometryPoseEncoder,
    rectangular_hole_mask,
)
from .model_v6_spatial import SpatialConditionEncoder
from .rasterizer import GeometryRasterizer


class FeatureWiseLinearModulation(nn.Module):
    """Channel-wise FiLM with a near-identity initialization."""

    def __init__(self, channels: int, condition_dim: int, scale: float = 0.25) -> None:
        super().__init__()
        self.scale = float(scale)
        self.affine = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, channels * 2),
        )
        nn.init.normal_(self.affine[-1].weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.affine[-1].bias)

    def forward(self, feature: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.affine(condition).chunk(2, dim=1)
        gamma = torch.tanh(gamma)[:, :, None, None]
        beta = torch.tanh(beta)[:, :, None, None]
        return feature * (1.0 + self.scale * gamma) + self.scale * beta


class AudioMotionFusion(nn.Module):
    """Keep geometry as the base motion and add a gated phonetic residual."""

    def __init__(self, geometry_dim: int, audio_dim: int, out_dim: int) -> None:
        super().__init__()
        self.audio_projection = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Linear(audio_dim, out_dim),
            nn.SiLU(inplace=True),
        )
        self.geometry_projection = (
            nn.Identity()
            if geometry_dim == out_dim
            else nn.Linear(geometry_dim, out_dim)
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(geometry_dim + audio_dim),
            nn.Linear(geometry_dim + audio_dim, out_dim),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.audio_projection[1].weight)
        nn.init.zeros_(self.audio_projection[1].bias)

    def forward(
        self,
        geometry_motion: torch.Tensor,
        audio_embedding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = torch.cat([geometry_motion, audio_embedding], dim=1)
        gate = self.gate(inputs)
        fused = self.geometry_projection(geometry_motion) + gate * self.audio_projection(audio_embedding)
        return fused, gate


class AudioFiLMFusionDecoder(nn.Module):
    def __init__(
        self,
        feature_channels: int,
        base_channels: int,
        condition_dim: int,
        film_scale: float,
    ) -> None:
        super().__init__()
        self.confidence = nn.Sequential(
            ConvNormAct(feature_channels * 2 + 1, base_channels * 2),
            ResidualBlock(base_channels * 2),
            nn.Conv2d(base_channels * 2, 1, 3, padding=1),
        )
        self.decode_quarter = nn.Sequential(
            ConvNormAct(feature_channels * 3 + 2, feature_channels),
            ResidualBlock(feature_channels),
            ResidualBlock(feature_channels),
        )
        self.quarter_film = FeatureWiseLinearModulation(
            feature_channels, condition_dim, scale=film_scale
        )
        self.decode_half = nn.Sequential(
            ConvNormAct(feature_channels, base_channels * 2),
            ResidualBlock(base_channels * 2),
        )
        self.half_film = FeatureWiseLinearModulation(
            base_channels * 2, condition_dim, scale=film_scale
        )
        self.decode_full = nn.Sequential(
            ConvNormAct(base_channels * 2, base_channels),
            ResidualBlock(base_channels),
        )
        self.full_film = FeatureWiseLinearModulation(
            base_channels, condition_dim, scale=film_scale
        )
        self.rgb = nn.Conv2d(base_channels, 3, 3, padding=1)
        self.alpha = nn.Conv2d(base_channels, 1, 3, padding=1)
        self.lip_logits = nn.Conv2d(base_channels, 1, 3, padding=1)
        nn.init.zeros_(self.alpha.weight)
        nn.init.constant_(self.alpha.bias, -2.0)

    def forward(
        self,
        source_feature: torch.Tensor,
        deformed_reference: torch.Tensor,
        hole_mask: torch.Tensor,
        film_condition: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hole_quarter = F.interpolate(
            hole_mask,
            size=source_feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        confidence = torch.sigmoid(
            self.confidence(
                torch.cat([source_feature, deformed_reference, hole_quarter], dim=1)
            )
        )
        fused = source_feature * (1.0 - confidence) + deformed_reference * confidence
        x = torch.cat(
            [source_feature, deformed_reference, fused, confidence, hole_quarter],
            dim=1,
        )
        x = self.quarter_film(self.decode_quarter(x), film_condition)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.half_film(self.decode_half(x), film_condition)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.full_film(self.decode_full(x), film_condition)
        return torch.sigmoid(self.rgb(x)), self.alpha(x), confidence, self.lip_logits(x)


class AudioFiLMDINetGenerator(nn.Module):
    """DINet renderer conditioned by source, reference, geometry, pose, and audio.

    Geometry maps determine where the target mouth should be. The fused
    geometry/audio vector controls AdaAT deformation, while audio-aware FiLM
    modulates the reference feature and every decoder resolution.
    """

    def __init__(
        self,
        image_size: int = 192,
        base_channels: int = 48,
        hole_width_ratio: float = 0.72,
        hole_height_ratio: float = 0.66,
        hole_center_y_ratio: float = 0.52,
        feather_radius: int = 5,
        geometry_sigma: float = 2.4,
        geometry_scale: float = 0.92,
        spatial_gain_init: float = 0.15,
        audio_feature_dim: int = 768,
        audio_hidden_dim: int = 256,
        audio_dropout: float = 0.1,
        audio_window_branches: int = 3,
        audio_fusion: str = "learned_gate",
        audio_fusion_hidden_dim: int = 256,
        film_scale: float = 0.25,
        reference_count: int = 5,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.hole_width_ratio = float(hole_width_ratio)
        self.hole_height_ratio = float(hole_height_ratio)
        self.hole_center_y_ratio = float(hole_center_y_ratio)
        self.feather_radius = int(feather_radius)
        self.audio_feature_dim = int(audio_feature_dim)
        self.audio_window_branches = int(audio_window_branches)
        self.reference_count = max(1, int(reference_count))
        feature_channels = int(base_channels) * 4

        self.rasterizer = GeometryRasterizer(
            image_size=image_size,
            sigma=geometry_sigma,
            geometry_scale=geometry_scale,
            use_mouth_topology=True,
            include_lip_mask_condition=True,
        )
        self.source_encoder = FeatureEncoder(4, base_channels)
        self.reference_encoder = FeatureEncoder(
            3 * self.reference_count,
            base_channels,
        )
        self.spatial_encoder = SpatialConditionEncoder(
            self.rasterizer.condition_channels, base_channels
        )
        self.spatial_source = nn.Conv2d(feature_channels, feature_channels, 1)
        self.spatial_reference = nn.Conv2d(feature_channels, feature_channels, 1)
        self.spatial_gain = nn.Parameter(torch.tensor(float(spatial_gain_init)))
        nn.init.zeros_(self.spatial_source.weight)
        nn.init.zeros_(self.spatial_source.bias)
        nn.init.zeros_(self.spatial_reference.weight)
        nn.init.zeros_(self.spatial_reference.bias)

        self.alignment_encoder = nn.Sequential(
            ConvNormAct(feature_channels * 2, 128, stride=2),
            ResidualBlock(128),
            ConvNormAct(128, 128, stride=2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.geometry_encoder = GeometryPoseEncoder(128)
        self.audio_encoder = AudioContextEncoder(
            feature_dim=audio_feature_dim,
            hidden_dim=audio_hidden_dim,
            dropout=audio_dropout,
            multi_window_fusion=audio_fusion,
            num_window_branches=audio_window_branches,
            fusion_hidden_dim=audio_fusion_hidden_dim,
        )
        self.motion_fusion = AudioMotionFusion(128, audio_hidden_dim, 128)
        film_condition_dim = 128 + audio_hidden_dim

        self.reference_pre = nn.Sequential(
            ResidualBlock(feature_channels),
            ResidualBlock(feature_channels),
        )
        self.reference_film = FeatureWiseLinearModulation(
            feature_channels, film_condition_dim, scale=film_scale
        )
        self.deformation = ChannelAffineDeformation(256, feature_channels)
        self.reference_post = nn.Sequential(
            ResidualBlock(feature_channels),
            ResidualBlock(feature_channels),
        )
        self.post_deformation_film = FeatureWiseLinearModulation(
            feature_channels, film_condition_dim, scale=film_scale
        )
        self.decoder = AudioFiLMFusionDecoder(
            feature_channels=feature_channels,
            base_channels=base_channels,
            condition_dim=film_condition_dim,
            film_scale=film_scale,
        )

    def build_hole_mask(self, image: torch.Tensor) -> torch.Tensor:
        return rectangular_hole_mask(
            image,
            width_ratio=self.hole_width_ratio,
            height_ratio=self.hole_height_ratio,
            center_y_ratio=self.hole_center_y_ratio,
        )

    def forward(
        self,
        source_roi: torch.Tensor,
        reference_roi: torch.Tensor,
        geometry81: torch.Tensor,
        pose6: torch.Tensor,
        audio_window: torch.Tensor,
        hole_mask: torch.Tensor | None = None,
        mouth_alignment5: torch.Tensor | None = None,
        mouth_projection63: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if audio_window.ndim not in {3, 4}:
            raise ValueError(
                "audio_window must be [B, W, F] or [B, N, W, F], "
                f"got {tuple(audio_window.shape)}"
            )
        if audio_window.shape[0] != source_roi.shape[0]:
            raise ValueError("audio_window and image batch sizes differ")
        if audio_window.shape[-1] != self.audio_feature_dim:
            raise ValueError(
                f"Expected audio feature dim {self.audio_feature_dim}, got {audio_window.shape[-1]}"
            )
        if audio_window.ndim == 4 and audio_window.shape[1] != self.audio_window_branches:
            raise ValueError(
                f"Expected {self.audio_window_branches} audio branches, got {audio_window.shape[1]}"
            )
        if reference_roi.ndim == 5:
            if reference_roi.shape[1] != self.reference_count:
                raise ValueError(
                    f"Expected {self.reference_count} reference ROIs, got "
                    f"{reference_roi.shape[1]}"
                )
            if reference_roi.shape[2] != 3:
                raise ValueError(
                    "Reference sequence must be [B, K, 3, H, W], got "
                    f"{tuple(reference_roi.shape)}"
                )
            reference_input = reference_roi.flatten(1, 2)
        elif reference_roi.ndim == 4:
            expected_channels = 3 * self.reference_count
            if reference_roi.shape[1] != expected_channels:
                raise ValueError(
                    "Channel-concatenated reference must be "
                    f"[B, {expected_channels}, H, W], got "
                    f"{tuple(reference_roi.shape)}"
                )
            reference_input = reference_roi
        else:
            raise ValueError(
                "Reference ROI must be [B, K, 3, H, W] or "
                f"[B, 3K, H, W], got {tuple(reference_roi.shape)}"
            )

        if hole_mask is None:
            hole_mask = self.build_hole_mask(source_roi)
        hole_mask = hole_mask.to(dtype=source_roi.dtype).clamp(0.0, 1.0)
        masked_source = source_roi * (1.0 - hole_mask)

        raster = self.rasterizer(
            geometry81.float(),
            pose6.float(),
            None if mouth_alignment5 is None else mouth_alignment5.float(),
            (
                None
                if mouth_projection63 is None
                else mouth_projection63.float()
            ),
        )
        geometry_condition = raster["condition"].to(dtype=source_roi.dtype)
        spatial = self.spatial_encoder(geometry_condition)
        spatial_gain = self.spatial_gain.clamp(0.0, 1.0)

        source_feature = self.source_encoder(torch.cat([masked_source, hole_mask], dim=1))
        reference_feature = self.reference_encoder(reference_input)
        source_feature = source_feature + spatial_gain * self.spatial_source(spatial)

        geometry_motion = self.geometry_encoder(geometry81, pose6)
        audio_embedding = self.audio_encoder(audio_window)
        fused_motion, audio_motion_gate = self.motion_fusion(
            geometry_motion, audio_embedding
        )
        film_condition = torch.cat([geometry_motion, audio_embedding], dim=1)

        alignment = self.alignment_encoder(
            torch.cat([source_feature, reference_feature], dim=1)
        ).flatten(1)
        reference_feature = self.reference_pre(reference_feature)
        reference_feature = self.reference_film(reference_feature, film_condition)
        deformed_reference, transform = self.deformation(
            reference_feature,
            torch.cat([alignment, fused_motion], dim=1),
        )
        deformed_reference = self.reference_post(deformed_reference)
        deformed_reference = self.post_deformation_film(
            deformed_reference, film_condition
        )
        deformed_reference = (
            deformed_reference
            + spatial_gain * self.spatial_reference(spatial)
        )
        synthesis, alpha_logits, feature_confidence, lip_logits = self.decoder(
            source_feature,
            deformed_reference,
            hole_mask,
            film_condition,
        )

        learned_alpha = torch.sigmoid(alpha_logits)
        if self.feather_radius > 0:
            soft_hole = F.avg_pool2d(
                hole_mask,
                kernel_size=self.feather_radius * 2 + 1,
                stride=1,
                padding=self.feather_radius,
            )
        else:
            soft_hole = hole_mask
        replace_alpha = hole_mask + (1.0 - hole_mask) * learned_alpha * soft_hole
        rgb = source_roi * (1.0 - replace_alpha) + synthesis * replace_alpha

        result = {
            "rgb": rgb.clamp(0.0, 1.0),
            "synthesis_rgb": synthesis,
            "replace_alpha": replace_alpha,
            "learned_alpha": learned_alpha,
            "alpha_logits": alpha_logits,
            "feature_confidence": feature_confidence,
            "hole_mask": hole_mask,
            "masked_source": masked_source,
            "deformed_reference_feature": deformed_reference,
            "transform_scale": transform["scale"],
            "transform_angle": transform["angle"],
            "transform_translation": transform["translation"],
            "geometry_condition": geometry_condition,
            "geometry_lip_mask": raster["lip_mask"].to(dtype=source_roi.dtype),
            "geometry_inner_mouth_mask": raster["inner_mouth_mask"].to(
                dtype=source_roi.dtype
            ),
            "geometry_pixel_points": raster["pixel_points"],
            "predicted_lip_logits": lip_logits,
            "predicted_lip_mask": torch.sigmoid(lip_logits),
            "audio_embedding": audio_embedding,
            "geometry_motion": geometry_motion,
            "fused_motion": fused_motion,
            "audio_motion_gate": audio_motion_gate,
            "reference_count": torch.as_tensor(
                self.reference_count,
                device=source_roi.device,
            ),
        }
        if mouth_alignment5 is not None:
            result["mouth_alignment5"] = mouth_alignment5
        if mouth_projection63 is not None:
            result["mouth_projection63"] = mouth_projection63
        if self.audio_encoder.last_fusion_weights is not None:
            result["audio_fusion_weights"] = self.audio_encoder.last_fusion_weights
        return result


def load_visual_weights(
    model: nn.Module,
    checkpoint: str,
    device: torch.device,
) -> tuple[list[str], list[str]]:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = dict(payload.get("model", payload))
    reference_key = "reference_encoder.net.0.net.0.weight"
    target_state = model.state_dict()
    if (
        reference_key in state
        and reference_key in target_state
        and state[reference_key].shape != target_state[reference_key].shape
    ):
        source_weight = state[reference_key]
        target_weight = target_state[reference_key]
        if (
            source_weight.ndim == 4
            and source_weight.shape[1] == 3
            and target_weight.shape[1] % 3 == 0
            and source_weight.shape[0] == target_weight.shape[0]
            and source_weight.shape[2:] == target_weight.shape[2:]
        ):
            repeat_count = target_weight.shape[1] // 3
            state[reference_key] = source_weight.repeat(
                1,
                repeat_count,
                1,
                1,
            ) / float(repeat_count)
    incompatible = model.load_state_dict(state, strict=False)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)
