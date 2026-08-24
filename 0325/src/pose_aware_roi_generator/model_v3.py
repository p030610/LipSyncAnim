from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from .model import PoseAwareRoiGenerator
from .model_v2 import DetailConvBlock, ResidualBlock, local_highpass


class TextureGatedDetailEnhancer(nn.Module):
    """Aggressive residual enhancer with a direct reference high-frequency path.

    V2 already receives the reference high-pass signal as input, but the network
    still has to synthesize every detail through the residual head.  This module
    adds a small learned gate that can copy usable high-frequency reference
    texture into the mouth/teeth region while still allowing a learned residual.
    """

    def __init__(
        self,
        condition_channels: int,
        base_channels: int = 64,
        residual_blocks: int = 6,
        residual_scale: float = 0.42,
        texture_scale: float = 0.16,
    ) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.texture_scale = float(texture_scale)
        in_channels = 3 + 3 + 3 + 3 + condition_channels + 2
        self.stem = DetailConvBlock(in_channels, base_channels)
        self.blocks = nn.Sequential(*[ResidualBlock(base_channels) for _ in range(int(residual_blocks))])
        self.residual_head = nn.Conv2d(base_channels, 3, 3, padding=1)
        self.texture_gate = nn.Sequential(
            nn.Conv2d(base_channels, max(16, base_channels // 2), 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(16, base_channels // 2), 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        coarse_rgb: torch.Tensor,
        reference_roi: torch.Tensor,
        condition: torch.Tensor,
        mouth_mask: torch.Tensor,
        teeth_map: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        ref_high = local_highpass(reference_roi)
        coarse_high = local_highpass(coarse_rgb)
        detail_input = torch.cat(
            [
                coarse_rgb,
                reference_roi,
                coarse_high,
                ref_high,
                condition,
                mouth_mask,
                teeth_map,
            ],
            dim=1,
        )
        feat = self.blocks(self.stem(detail_input))
        learned_residual = torch.tanh(self.residual_head(feat)) * self.residual_scale
        texture_gate = self.texture_gate(feat)
        texture_residual = texture_gate * ref_high * self.texture_scale

        detail_mask = (mouth_mask * 1.25 + teeth_map * 1.60).clamp(0.0, 1.0)
        detail_mask = F.avg_pool2d(detail_mask, kernel_size=9, stride=1, padding=4).clamp(0.0, 1.0)
        residual = learned_residual + texture_residual
        rgb = (coarse_rgb + residual * detail_mask).clamp(0.0, 1.0)
        return {
            "rgb": rgb,
            "detail_residual": residual,
            "learned_residual": learned_residual,
            "texture_residual": texture_residual,
            "texture_gate": texture_gate,
            "detail_mask": detail_mask,
        }


class PoseAwareRoiGeneratorV3(nn.Module):
    """V2-style coarse renderer plus stronger texture-gated detail enhancer."""

    def __init__(
        self,
        image_size: int = 192,
        base_channels: int = 64,
        detail_channels: int = 64,
        detail_blocks: int = 6,
        residual_scale: float = 0.42,
        texture_scale: float = 0.16,
        raster_sigma: float = 2.4,
        geometry_scale: float = 0.92,
        use_mouth_topology: bool = False,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.base_channels = int(base_channels)
        self.detail_channels = int(detail_channels)
        self.coarse = PoseAwareRoiGenerator(
            image_size=image_size,
            base_channels=base_channels,
            raster_sigma=raster_sigma,
            geometry_scale=geometry_scale,
            use_mouth_topology=use_mouth_topology,
        )
        self.detail = TextureGatedDetailEnhancer(
            condition_channels=self.coarse.rasterizer.condition_channels,
            base_channels=detail_channels,
            residual_blocks=detail_blocks,
            residual_scale=residual_scale,
            texture_scale=texture_scale,
        )

    def forward(self, reference_roi: torch.Tensor, geometry81: torch.Tensor, pose6: torch.Tensor) -> dict[str, torch.Tensor]:
        coarse_out = self.coarse(reference_roi, geometry81, pose6)
        detail_out = self.detail(
            coarse_out["rgb"],
            reference_roi,
            coarse_out["condition"],
            coarse_out["mouth_mask"],
            coarse_out["teeth_map"],
        )
        return {
            **coarse_out,
            "coarse_rgb": coarse_out["rgb"],
            "rgb": detail_out["rgb"],
            "detail_residual": detail_out["detail_residual"],
            "learned_residual": detail_out["learned_residual"],
            "texture_residual": detail_out["texture_residual"],
            "texture_gate": detail_out["texture_gate"],
            "detail_mask": detail_out["detail_mask"],
        }


class PatchDiscriminator(nn.Module):
    """Small conditional PatchGAN discriminator for ROI sharpness."""

    def __init__(self, in_channels: int, base_channels: int = 48) -> None:
        super().__init__()
        ch = int(base_channels)
        self.layers = nn.ModuleList(
            [
                spectral_norm(nn.Conv2d(in_channels, ch, 4, stride=2, padding=1)),
                spectral_norm(nn.Conv2d(ch, ch * 2, 4, stride=2, padding=1)),
                spectral_norm(nn.Conv2d(ch * 2, ch * 4, 4, stride=2, padding=1)),
                spectral_norm(nn.Conv2d(ch * 4, ch * 8, 4, stride=1, padding=1)),
            ]
        )
        self.out = spectral_norm(nn.Conv2d(ch * 8, 1, 4, stride=1, padding=1))
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        feats: list[torch.Tensor] = []
        h = x
        for layer in self.layers:
            h = self.act(layer(h))
            feats.append(h)
        logits = self.out(h)
        return logits, feats
