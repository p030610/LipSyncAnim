from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v2 import ResidualBlock
from .model_v3 import PoseAwareRoiGeneratorV3


class ReplaceAlphaHead(nn.Module):
    """Predict which pixels in a rectangular ROI must be regenerated."""

    def __init__(self, condition_channels: int, channels: int = 48, blocks: int = 4) -> None:
        super().__init__()
        in_channels = 3 + 3 + condition_channels + 3
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(int(blocks))])
        self.out = nn.Conv2d(channels, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, -2.0)

    def forward(
        self,
        reference: torch.Tensor,
        candidate: torch.Tensor,
        condition: torch.Tensor,
        mouth_mask: torch.Tensor,
        lip_mask: torch.Tensor,
        teeth_map: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([reference, candidate, condition, mouth_mask, lip_mask, teeth_map], dim=1)
        logits = self.out(self.blocks(self.stem(x)))
        rectangle_support = F.max_pool2d(mouth_mask, kernel_size=15, stride=1, padding=7).clamp(0.0, 1.0)
        raw_alpha = torch.sigmoid(logits)
        closed_alpha = F.max_pool2d(raw_alpha, kernel_size=9, stride=1, padding=4)
        smooth_alpha = F.avg_pool2d(closed_alpha, kernel_size=9, stride=1, padding=4)
        generated_core = lip_mask.clamp(0.0, 1.0)
        alpha = generated_core + (1.0 - generated_core) * smooth_alpha * rectangle_support
        return logits, alpha


class PoseAwareRoiGeneratorV4(nn.Module):
    """Semantic raw-ROI renderer with learned old/new-mouth replacement alpha.

    V3 remains the RGB candidate renderer. V4 makes the final raw ROI part of
    the trainable model: reference skin is copied outside the learned mouth
    union, while generated RGB is used inside it. This prevents an unconstrained
    full-rectangle decoder from painting lip chroma onto perioral skin.
    """

    def __init__(
        self,
        image_size: int = 192,
        base_channels: int = 64,
        detail_channels: int = 64,
        detail_blocks: int = 6,
        residual_scale: float = 0.42,
        texture_scale: float = 0.16,
        alpha_channels: int = 48,
        alpha_blocks: int = 4,
        raster_sigma: float = 2.4,
        geometry_scale: float = 0.92,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.renderer = PoseAwareRoiGeneratorV3(
            image_size=image_size,
            base_channels=base_channels,
            detail_channels=detail_channels,
            detail_blocks=detail_blocks,
            residual_scale=residual_scale,
            texture_scale=texture_scale,
            raster_sigma=raster_sigma,
            geometry_scale=geometry_scale,
            use_mouth_topology=True,
        )
        self.alpha_head = ReplaceAlphaHead(
            condition_channels=self.renderer.coarse.rasterizer.condition_channels,
            channels=alpha_channels,
            blocks=alpha_blocks,
        )

    def forward(self, reference_roi: torch.Tensor, geometry81: torch.Tensor, pose6: torch.Tensor) -> dict[str, torch.Tensor]:
        rendered = self.renderer(reference_roi, geometry81, pose6)
        candidate = rendered["rgb"]
        alpha_logits, replace_alpha = self.alpha_head(
            reference_roi,
            candidate,
            rendered["condition"],
            rendered["mouth_mask"],
            rendered["lip_mask"],
            rendered["teeth_map"],
        )
        rgb = reference_roi * (1.0 - replace_alpha) + candidate * replace_alpha
        return {
            **rendered,
            "candidate_rgb": candidate,
            "rgb": rgb.clamp(0.0, 1.0),
            "replace_alpha": replace_alpha,
            "alpha_logits": alpha_logits,
        }
