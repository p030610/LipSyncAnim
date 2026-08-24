from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.avg_pool2d(x, 2))


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ResidualFaceBlender(nn.Module):
    """Predicts a local residual over a draft face crop.

    The network never directly replaces the full face.  It predicts a residual
    and applies it through the supplied soft mouth mask, which keeps identity
    and background mostly anchored to the deterministic draft.
    """

    def __init__(self, in_channels: int = 15, base_channels: int = 48, residual_scale: float = 0.35) -> None:
        super().__init__()
        ch = int(base_channels)
        self.residual_scale = float(residual_scale)
        self.stem = ConvBlock(in_channels, ch)
        self.down1 = DownBlock(ch, ch * 2)
        self.down2 = DownBlock(ch * 2, ch * 4)
        self.down3 = DownBlock(ch * 4, ch * 6)
        self.mid = ConvBlock(ch * 6, ch * 6)
        self.up2 = UpBlock(ch * 6, ch * 4, ch * 4)
        self.up1 = UpBlock(ch * 4, ch * 2, ch * 2)
        self.up0 = UpBlock(ch * 2, ch, ch)
        self.residual_head = nn.Conv2d(ch, 3, 3, padding=1)
        self.alpha_head = nn.Sequential(nn.Conv2d(ch, 1, 3, padding=1), nn.Sigmoid())

    def forward(self, x: torch.Tensor, draft: torch.Tensor, soft_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        s0 = self.stem(x)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        h = self.down3(s2)
        h = self.mid(h)
        h = self.up2(h, s2)
        h = self.up1(h, s1)
        h = self.up0(h, s0)
        residual = torch.tanh(self.residual_head(h)) * self.residual_scale
        alpha = self.alpha_head(h) * soft_mask.clamp(0.0, 1.0)
        rgb = (draft + residual * alpha).clamp(0.0, 1.0)
        return {"rgb": rgb, "residual": residual, "alpha": alpha}


class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels: int = 8, base_channels: int = 48) -> None:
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
        return self.out(h), feats


def build_blender_input(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    draft = batch["draft"]
    original_context = batch["original_context"]
    masked = batch["masked"]
    hard_mask = batch["hard_mask"]
    soft_mask = batch["soft_mask"]
    edge_ring = batch["edge_ring"]
    return torch.cat([original_context, masked, draft, hard_mask, soft_mask, edge_ring, draft - masked], dim=1)


def build_disc_input(image: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([image, batch["draft"], batch["soft_mask"], batch["edge_ring"]], dim=1)
