from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v2 import ResidualBlock
from .model_v5_dinet import (
    ChannelAffineDeformation,
    ConvNormAct,
    FeatureEncoder,
    GeometryPoseEncoder,
    rectangular_hole_mask,
)
from .rasterizer import GeometryRasterizer


class SpatialConditionEncoder(nn.Module):
    def __init__(self, condition_channels: int, base_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvNormAct(condition_channels, base_channels),
            ConvNormAct(base_channels, base_channels * 2, stride=2),
            ResidualBlock(base_channels * 2),
            ConvNormAct(base_channels * 2, base_channels * 4, stride=2),
            ResidualBlock(base_channels * 4),
        )

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        return self.net(condition)


class SpatialFusionDecoder(nn.Module):
    """V5-compatible decoder with an auxiliary geometry occupancy head."""

    def __init__(self, feature_channels: int, base_channels: int) -> None:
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
        self.decode_half = nn.Sequential(
            ConvNormAct(feature_channels, base_channels * 2),
            ResidualBlock(base_channels * 2),
        )
        self.decode_full = nn.Sequential(
            ConvNormAct(base_channels * 2, base_channels),
            ResidualBlock(base_channels),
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hole_quarter = F.interpolate(hole_mask, size=source_feature.shape[-2:], mode="bilinear", align_corners=False)
        confidence = torch.sigmoid(
            self.confidence(torch.cat([source_feature, deformed_reference, hole_quarter], dim=1))
        )
        fused = source_feature * (1.0 - confidence) + deformed_reference * confidence
        x = torch.cat([source_feature, deformed_reference, fused, confidence, hole_quarter], dim=1)
        x = self.decode_quarter(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.decode_half(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.decode_full(x)
        return torch.sigmoid(self.rgb(x)), self.alpha(x), confidence, self.lip_logits(x)


class SpatialGeometryConditionedDINetGenerator(nn.Module):
    """V6 DINet renderer with explicit pose-adapted geometry maps.

    V5 only transforms geometry81 into a global motion vector. V6 keeps that
    path for checkpoint compatibility and adds a spatial path whose quarter-
    resolution features are injected into both source and reference streams.
    The auxiliary lip head is supervised against the same geometry raster,
    making geometry usage observable and directly trainable.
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
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.hole_width_ratio = float(hole_width_ratio)
        self.hole_height_ratio = float(hole_height_ratio)
        self.hole_center_y_ratio = float(hole_center_y_ratio)
        self.feather_radius = int(feather_radius)
        feature_channels = int(base_channels) * 4

        self.rasterizer = GeometryRasterizer(
            image_size=image_size,
            sigma=geometry_sigma,
            geometry_scale=geometry_scale,
            use_mouth_topology=True,
            include_lip_mask_condition=True,
        )
        self.source_encoder = FeatureEncoder(4, base_channels)
        self.reference_encoder = FeatureEncoder(3, base_channels)
        self.spatial_encoder = SpatialConditionEncoder(self.rasterizer.condition_channels, base_channels)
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
        self.reference_pre = nn.Sequential(ResidualBlock(feature_channels), ResidualBlock(feature_channels))
        self.deformation = ChannelAffineDeformation(256, feature_channels)
        self.reference_post = nn.Sequential(ResidualBlock(feature_channels), ResidualBlock(feature_channels))
        self.decoder = SpatialFusionDecoder(feature_channels, base_channels)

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
        hole_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if hole_mask is None:
            hole_mask = self.build_hole_mask(source_roi)
        hole_mask = hole_mask.to(dtype=source_roi.dtype).clamp(0.0, 1.0)
        raster = self.rasterizer(geometry81.float(), pose6.float())
        condition = raster["condition"].to(dtype=source_roi.dtype)
        spatial = self.spatial_encoder(condition)
        gain = self.spatial_gain.clamp(0.0, 1.0)

        masked_source = source_roi * (1.0 - hole_mask)
        source_feature = self.source_encoder(torch.cat([masked_source, hole_mask], dim=1))
        reference_feature = self.reference_encoder(reference_roi)
        source_feature = source_feature + gain * self.spatial_source(spatial)

        alignment = self.alignment_encoder(torch.cat([source_feature, reference_feature], dim=1)).flatten(1)
        motion = self.geometry_encoder(geometry81, pose6)
        reference_feature = self.reference_pre(reference_feature)
        deformed_reference, transform = self.deformation(reference_feature, torch.cat([alignment, motion], dim=1))
        deformed_reference = self.reference_post(deformed_reference)
        deformed_reference = deformed_reference + gain * self.spatial_reference(spatial)
        synthesis, alpha_logits, feature_confidence, lip_logits = self.decoder(
            source_feature, deformed_reference, hole_mask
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
        return {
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
            "geometry_condition": condition,
            "geometry_lip_mask": raster["lip_mask"].to(dtype=source_roi.dtype),
            "geometry_mouth_mask": raster["mouth_mask"].to(dtype=source_roi.dtype),
            "geometry_outer_heat": condition[:, 0:1],
            "geometry_inner_heat": condition[:, 1:2],
            "predicted_lip_logits": lip_logits,
            "predicted_lip_mask": torch.sigmoid(lip_logits),
            "geometry_pixel_points": raster["pixel_points"],
        }


def load_v5_weights(model: nn.Module, checkpoint: str, device: torch.device) -> tuple[list[str], list[str]]:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = payload.get("model", payload)
    incompatible = model.load_state_dict(state, strict=False)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)
