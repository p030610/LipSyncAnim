from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = 8 if out_channels >= 8 else 1
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.conv(x)
        return feat, self.pool(feat)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class FullFaceCompositorUNet(nn.Module):
    def __init__(self, in_channels: int = 8, base_channels: int = 32, alpha_bias: float = -2.0):
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.stem = ConvBlock(in_channels, c1)
        self.down1 = DownBlock(c1, c2)
        self.down2 = DownBlock(c2, c3)
        self.down3 = DownBlock(c3, c4)
        self.bottleneck = ConvBlock(c4, c4)
        self.up3 = UpBlock(c4, c4, c3)
        self.up2 = UpBlock(c3, c3, c2)
        self.up1 = UpBlock(c2, c2, c1)
        self.refine = ConvBlock(c1 + c1, c1)
        self.head = nn.Conv2d(c1, 4, kernel_size=1)

        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[3].fill_(float(alpha_bias))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stem = self.stem(x)
        skip1, x = self.down1(stem)
        skip2, x = self.down2(x)
        skip3, x = self.down3(x)
        x = self.bottleneck(x)
        x = self.up3(x, skip3)
        x = self.up2(x, skip2)
        x = self.up1(x, skip1)
        x = self.refine(torch.cat([x, stem], dim=1))
        out = self.head(x)
        residual = torch.tanh(out[:, :3])
        alpha = torch.sigmoid(out[:, 3:4])
        return residual, alpha


def compose_refined_image(
    pasted_rgb: torch.Tensor,
    residual_rgb: torch.Tensor,
    alpha: torch.Tensor,
    blend_mask: torch.Tensor,
) -> torch.Tensor:
    corrected = torch.clamp(pasted_rgb + residual_rgb, 0.0, 1.0)
    mix = torch.clamp(alpha * blend_mask, 0.0, 1.0)
    return pasted_rgb * (1.0 - mix) + corrected * mix
