from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rasterizer import GeometryRasterizer


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.AvgPool2d(2), ConvBlock(in_ch, out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class FiLM(nn.Module):
    def __init__(self, channels: int, style_dim: int) -> None:
        super().__init__()
        self.to_gamma_beta = nn.Sequential(
            nn.Linear(style_dim, style_dim),
            nn.SiLU(inplace=True),
            nn.Linear(style_dim, channels * 2),
        )

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.to_gamma_beta(style).chunk(2, dim=-1)
        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]
        return x * (1.0 + gamma) + beta


class ReferenceEncoder(nn.Module):
    def __init__(self, in_ch: int = 3, base_ch: int = 64) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch)
        self.enc2 = DownBlock(base_ch, base_ch * 2)
        self.enc3 = DownBlock(base_ch * 2, base_ch * 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.style = nn.Sequential(
            nn.Linear(base_ch * 4, base_ch * 4),
            nn.SiLU(inplace=True),
            nn.Linear(base_ch * 4, base_ch * 4),
        )

    def forward(self, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r1 = self.enc1(ref)
        r2 = self.enc2(r1)
        r3 = self.enc3(r2)
        style = self.style(self.pool(r3).flatten(1))
        return r1, r2, r3, style


class ConditionEncoder(nn.Module):
    def __init__(self, in_ch: int, base_ch: int = 64) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch)
        self.enc2 = DownBlock(base_ch, base_ch * 2)
        self.enc3 = DownBlock(base_ch * 2, base_ch * 4)

    def forward(self, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c1 = self.enc1(condition)
        c2 = self.enc2(c1)
        c3 = self.enc3(c2)
        return c1, c2, c3


class PoseAwareRoiGenerator(nn.Module):
    """Reference-conditioned pose-aware ROI neural renderer."""

    def __init__(
        self,
        image_size: int = 192,
        base_channels: int = 64,
        raster_sigma: float = 2.4,
        geometry_scale: float = 0.92,
        use_mouth_topology: bool = False,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.base_channels = int(base_channels)
        self.rasterizer = GeometryRasterizer(
            image_size=image_size,
            sigma=raster_sigma,
            geometry_scale=geometry_scale,
            use_mouth_topology=use_mouth_topology,
        )
        cond_ch = self.rasterizer.condition_channels
        b = self.base_channels
        self.ref_encoder = ReferenceEncoder(3, b)
        self.cond_encoder = ConditionEncoder(cond_ch, b)
        self.bottleneck = ConvBlock(b * 8, b * 8)
        self.film = FiLM(b * 8, b * 4)
        self.up2 = UpBlock(b * 8, b * 4, b * 4)
        self.up1 = UpBlock(b * 4, b * 2, b * 2)
        self.out = nn.Sequential(
            ConvBlock(b * 2, b),
            nn.Conv2d(b, 3, 1),
        )

    def forward(self, reference_roi: torch.Tensor, geometry81: torch.Tensor, pose6: torch.Tensor) -> dict[str, torch.Tensor]:
        raster = self.rasterizer(geometry81, pose6)
        condition = raster["condition"]

        r1, r2, r3, style = self.ref_encoder(reference_roi)
        c1, c2, c3 = self.cond_encoder(condition)

        x = self.bottleneck(torch.cat([c3, r3], dim=1))
        x = self.film(x, style)
        x = self.up2(x, torch.cat([c2, r2], dim=1))
        x = self.up1(x, torch.cat([c1, r1], dim=1))
        rgb = torch.sigmoid(self.out(x))

        return {
            "rgb": rgb,
            "condition": condition,
            "mouth_mask": raster["mouth_mask"],
            "lip_mask": raster["lip_mask"],
            "teeth_map": raster["teeth_map"],
            "view_points": raster["view_points"],
            "pixel_points": raster["pixel_points"],
        }
