from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v2 import ResidualBlock, norm_groups


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
            nn.GroupNorm(norm_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FeatureEncoder(nn.Module):
    def __init__(self, in_channels: int, base_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvNormAct(in_channels, base_channels),
            ConvNormAct(base_channels, base_channels * 2, stride=2),
            ResidualBlock(base_channels * 2),
            ConvNormAct(base_channels * 2, base_channels * 4, stride=2),
            ResidualBlock(base_channels * 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GeometryPoseEncoder(nn.Module):
    def __init__(self, out_channels: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(87),
            nn.Linear(87, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, geometry81: torch.Tensor, pose6: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([geometry81, pose6[:, :6]], dim=1))


class ChannelAffineDeformation(nn.Module):
    """DINet-style AdaAT implemented with per-channel 2D affine sampling."""

    def __init__(self, parameter_channels: int, feature_channels: int) -> None:
        super().__init__()
        self.feature_channels = int(feature_channels)
        self.shared = nn.Sequential(
            nn.Linear(parameter_channels, parameter_channels),
            nn.SiLU(inplace=True),
        )
        self.scale = nn.Linear(parameter_channels, feature_channels * 2)
        self.rotation = nn.Linear(parameter_channels, feature_channels)
        self.translation = nn.Linear(parameter_channels, feature_channels * 2)
        for layer in (self.scale, self.rotation, self.translation):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, feature: torch.Tensor, parameters: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, channels, height, width = feature.shape
        if channels != self.feature_channels:
            raise ValueError(f"Expected {self.feature_channels} feature channels, got {channels}")

        shared = self.shared(parameters)
        scale = 1.0 + 0.25 * torch.tanh(self.scale(shared)).view(batch, channels, 2)
        angle = 0.35 * torch.tanh(self.rotation(shared)).view(batch, channels)
        translation = 0.25 * torch.tanh(self.translation(shared)).view(batch, channels, 2)

        cos_a = torch.cos(angle)
        sin_a = torch.sin(angle)
        theta = feature.new_zeros((batch, channels, 2, 3))
        theta[:, :, 0, 0] = scale[:, :, 0] * cos_a
        theta[:, :, 0, 1] = -scale[:, :, 1] * sin_a
        theta[:, :, 1, 0] = scale[:, :, 0] * sin_a
        theta[:, :, 1, 1] = scale[:, :, 1] * cos_a
        theta[:, :, :, 2] = translation

        flat_feature = feature.reshape(batch * channels, 1, height, width)
        flat_theta = theta.reshape(batch * channels, 2, 3)
        grid = F.affine_grid(flat_theta, flat_feature.shape, align_corners=False)
        deformed = F.grid_sample(
            flat_feature,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).reshape(batch, channels, height, width)
        return deformed, {"scale": scale, "angle": angle, "translation": translation}


class FusionDecoder(nn.Module):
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
        nn.init.zeros_(self.alpha.weight)
        nn.init.constant_(self.alpha.bias, -2.0)

    def forward(
        self,
        source_feature: torch.Tensor,
        deformed_reference: torch.Tensor,
        hole_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        return torch.sigmoid(self.rgb(x)), self.alpha(x), confidence


def rectangular_hole_mask(
    image: torch.Tensor,
    width_ratio: float = 0.72,
    height_ratio: float = 0.66,
    center_y_ratio: float = 0.52,
) -> torch.Tensor:
    batch, _, height, width = image.shape
    hole_width = max(1, round(width * float(width_ratio)))
    hole_height = max(1, round(height * float(height_ratio)))
    center_x = width // 2
    center_y = round(height * float(center_y_ratio))
    x0 = max(0, center_x - hole_width // 2)
    x1 = min(width, x0 + hole_width)
    y0 = max(0, center_y - hole_height // 2)
    y1 = min(height, y0 + hole_height)
    mask = image.new_zeros((batch, 1, height, width))
    mask[:, :, y0:y1, x0:x1] = 1.0
    return mask


class GeometryConditionedDINetGenerator(nn.Module):
    """Raw ROI renderer adapted from DINet's deformation-inpainting design.

    The fixed rectangular hole is an input contract, not a landmark-derived lip
    contour. Geometry controls feature deformation while source pixels provide
    the current frame's perioral context.
    """

    def __init__(
        self,
        image_size: int = 192,
        base_channels: int = 48,
        hole_width_ratio: float = 0.72,
        hole_height_ratio: float = 0.66,
        hole_center_y_ratio: float = 0.52,
        feather_radius: int = 5,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.hole_width_ratio = float(hole_width_ratio)
        self.hole_height_ratio = float(hole_height_ratio)
        self.hole_center_y_ratio = float(hole_center_y_ratio)
        self.feather_radius = int(feather_radius)
        feature_channels = int(base_channels) * 4

        self.source_encoder = FeatureEncoder(4, base_channels)
        self.reference_encoder = FeatureEncoder(3, base_channels)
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
        self.decoder = FusionDecoder(feature_channels, base_channels)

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
        masked_source = source_roi * (1.0 - hole_mask)
        source_feature = self.source_encoder(torch.cat([masked_source, hole_mask], dim=1))
        reference_feature = self.reference_encoder(reference_roi)

        alignment = self.alignment_encoder(torch.cat([source_feature, reference_feature], dim=1)).flatten(1)
        motion = self.geometry_encoder(geometry81, pose6)
        reference_feature = self.reference_pre(reference_feature)
        deformed_reference, transform = self.deformation(reference_feature, torch.cat([alignment, motion], dim=1))
        deformed_reference = self.reference_post(deformed_reference)
        synthesis, alpha_logits, feature_confidence = self.decoder(source_feature, deformed_reference, hole_mask)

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
        }
