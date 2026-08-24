from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import PoseAwareRoiGenerator


def norm_groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class DetailConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = norm_groups(out_ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = norm_groups(channels)
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


def local_highpass(x: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    padding = kernel_size // 2
    low = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=padding)
    return x - low


class DetailEnhancer(nn.Module):
    """Mouth/teeth-focused residual refiner for high-frequency ROI detail."""

    def __init__(
        self,
        condition_channels: int,
        base_channels: int = 48,
        residual_blocks: int = 4,
        residual_scale: float = 0.16,
    ) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        in_channels = 3 + 3 + 3 + 3 + condition_channels + 2
        self.stem = DetailConvBlock(in_channels, base_channels)
        self.blocks = nn.Sequential(*[ResidualBlock(base_channels) for _ in range(int(residual_blocks))])
        self.out = nn.Conv2d(base_channels, 3, 3, padding=1)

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
        residual = torch.tanh(self.out(self.blocks(self.stem(detail_input)))) * self.residual_scale

        # Keep refinement concentrated around the mouth and teeth. The soft mask
        # prevents the enhancer from changing the entire ROI just to win L1 loss.
        detail_mask = (mouth_mask * 1.15 + teeth_map * 1.25).clamp(0.0, 1.0)
        detail_mask = F.avg_pool2d(detail_mask, kernel_size=9, stride=1, padding=4).clamp(0.0, 1.0)
        rgb = (coarse_rgb + residual * detail_mask).clamp(0.0, 1.0)
        return {
            "rgb": rgb,
            "detail_residual": residual,
            "detail_mask": detail_mask,
        }


class PoseAwareRoiGeneratorV2(nn.Module):
    """Two-stage pose-aware ROI renderer.

    Stage 1 reuses the V1 pose-aware renderer to produce a coarse RGB ROI.
    Stage 2 predicts a mouth/teeth-gated residual from the coarse image,
    reference texture, and rasterized geometry condition.
    """

    def __init__(
        self,
        image_size: int = 192,
        base_channels: int = 64,
        detail_channels: int = 48,
        detail_blocks: int = 4,
        residual_scale: float = 0.16,
        raster_sigma: float = 2.4,
        geometry_scale: float = 0.92,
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
        )
        self.detail = DetailEnhancer(
            condition_channels=self.coarse.rasterizer.condition_channels,
            base_channels=detail_channels,
            residual_blocks=detail_blocks,
            residual_scale=residual_scale,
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
            "detail_mask": detail_out["detail_mask"],
        }
