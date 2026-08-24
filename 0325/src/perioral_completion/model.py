from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .masks import composite_completed_rgb, composite_region_preserving_rgb


def _groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = _groups(out_channels)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = ConvBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(F.avg_pool2d(x, 2))


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class GeometryFiLM(nn.Module):
    def __init__(self, condition_dim: int, channels: int) -> None:
        super().__init__()
        hidden = max(128, channels)
        self.net = nn.Sequential(
            nn.Linear(condition_dim, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels * 2),
        )

    def forward(self, feature: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.net(condition).chunk(2, dim=1)
        return feature * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


def local_highpass(image: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    padding = kernel_size // 2
    low = F.avg_pool2d(image, kernel_size, stride=1, padding=padding)
    return image - low


class PerioralCompletionNet(nn.Module):
    """Directly completes perioral RGB from original context and renderer output.

    Original-mouth pixels are absent from ``context_hole``. The raw draft gives
    target structure, restored_detail supplies an optional texture prior, and
    geometry81+pose6 condition the bottleneck. Final composition always uses an
    opaque mouth-union core; only the narrow outer feather can be adjusted.
    """

    context_channels = 6
    source_channels = 8
    condition_dim = 87

    def __init__(self, base_channels: int = 48, alpha_delta_scale: float = 0.25) -> None:
        super().__init__()
        ch = int(base_channels)
        self.base_channels = ch
        self.alpha_delta_scale = float(alpha_delta_scale)

        self.context_stem = ConvBlock(self.context_channels, ch)
        self.source_stem = ConvBlock(self.source_channels, ch)
        self.fuse = ConvBlock(ch * 2, ch)
        self.down1 = DownBlock(ch, ch * 2)
        self.down2 = DownBlock(ch * 2, ch * 4)
        self.down3 = DownBlock(ch * 4, ch * 6)
        self.mid = ConvBlock(ch * 6, ch * 6)
        self.geometry_film = GeometryFiLM(self.condition_dim, ch * 6)
        self.up2 = UpBlock(ch * 6, ch * 4, ch * 4)
        self.up1 = UpBlock(ch * 4, ch * 2, ch * 2)
        self.up0 = UpBlock(ch * 2, ch, ch)
        self.rgb_head = nn.Conv2d(ch, 3, 3, padding=1)
        self.alpha_head = nn.Conv2d(ch, 1, 3, padding=1)

    def _decode_features(
        self,
        context_hole: torch.Tensor,
        raw_draft: torch.Tensor,
        restored_detail: torch.Tensor,
        original_lip: torch.Tensor,
        generated_lip: torch.Tensor,
        core_mask: torch.Tensor,
        base_alpha: torch.Tensor,
        geometry81: torch.Tensor,
        pose6: torch.Tensor,
        detail_available: torch.Tensor,
    ) -> torch.Tensor:
        context_input = torch.cat([context_hole, original_lip, core_mask, base_alpha], dim=1)
        source_input = torch.cat([raw_draft, restored_detail, generated_lip, detail_available], dim=1)
        s0 = self.fuse(torch.cat([self.context_stem(context_input), self.source_stem(source_input)], dim=1))
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        h = self.mid(self.down3(s2))
        condition = torch.cat([geometry81, pose6], dim=1)
        h = self.geometry_film(h, condition)
        h = self.up2(h, s2)
        h = self.up1(h, s1)
        return self.up0(h, s0)

    def forward(
        self,
        original_rgb: torch.Tensor,
        context_hole: torch.Tensor,
        raw_draft: torch.Tensor,
        restored_detail: torch.Tensor,
        original_lip: torch.Tensor,
        generated_lip: torch.Tensor,
        core_mask: torch.Tensor,
        base_alpha: torch.Tensor,
        geometry81: torch.Tensor,
        pose6: torch.Tensor,
        detail_available: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if detail_available is None:
            detail_available = torch.ones_like(core_mask)
        elif detail_available.ndim == 2:
            detail_available = detail_available[:, :, None, None].expand_as(core_mask)

        h = self._decode_features(
            context_hole,
            raw_draft,
            restored_detail,
            original_lip,
            generated_lip,
            core_mask,
            base_alpha,
            geometry81,
            pose6,
            detail_available,
        )

        completed_rgb = torch.sigmoid(self.rgb_head(h))
        alpha_delta = self.alpha_head(h)
        final_rgb, alpha = composite_completed_rgb(
            completed_rgb,
            original_rgb,
            core_mask,
            base_alpha,
            alpha_delta,
            max_delta=self.alpha_delta_scale,
        )
        return {
            "rgb": final_rgb,
            "completed_rgb": completed_rgb,
            "alpha": alpha,
            "alpha_delta": torch.tanh(alpha_delta),
        }


class RegionPreservingPerioralNet(PerioralCompletionNet):
    """Preserve GFPGAN mouth RGB and learn only hole completion plus ring correction."""

    def __init__(
        self,
        base_channels: int = 48,
        alpha_delta_scale: float = 0.25,
        ring_residual_scale: float = 0.08,
    ) -> None:
        super().__init__(base_channels=base_channels, alpha_delta_scale=alpha_delta_scale)
        self.ring_residual_scale = float(ring_residual_scale)
        self.ring_residual_head = nn.Conv2d(self.base_channels, 3, 3, padding=1)

    def forward(
        self,
        original_rgb: torch.Tensor,
        context_hole: torch.Tensor,
        raw_draft: torch.Tensor,
        restored_rgb: torch.Tensor,
        restored_detail: torch.Tensor,
        original_lip: torch.Tensor,
        generated_lip: torch.Tensor,
        keep_alpha: torch.Tensor,
        inner_ring: torch.Tensor,
        core_mask: torch.Tensor,
        base_alpha: torch.Tensor,
        geometry81: torch.Tensor,
        pose6: torch.Tensor,
        detail_available: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if detail_available is None:
            detail_available = torch.ones_like(core_mask)
        elif detail_available.ndim == 2:
            detail_available = detail_available[:, :, None, None].expand_as(core_mask)

        h = self._decode_features(
            context_hole,
            raw_draft,
            restored_detail,
            original_lip,
            generated_lip,
            core_mask,
            base_alpha,
            geometry81,
            pose6,
            detail_available,
        )
        completed_rgb = torch.sigmoid(self.rgb_head(h))
        alpha_delta = self.alpha_head(h)
        ring_residual = torch.tanh(self.ring_residual_head(h)) * self.ring_residual_scale
        final_rgb, alpha, source_rgb = composite_region_preserving_rgb(
            completed_rgb=completed_rgb,
            restored_rgb=restored_rgb,
            original_rgb=original_rgb,
            keep_alpha=keep_alpha,
            core_mask=core_mask,
            base_alpha=base_alpha,
            alpha_delta=alpha_delta,
            ring_residual=ring_residual,
            inner_ring=inner_ring,
            max_alpha_delta=self.alpha_delta_scale,
        )
        return {
            "rgb": final_rgb,
            "completed_rgb": completed_rgb,
            "source_rgb": source_rgb,
            "alpha": alpha,
            "alpha_delta": torch.tanh(alpha_delta),
            "ring_residual": ring_residual,
        }


def build_perioral_model(config: dict) -> PerioralCompletionNet:
    architecture = str(config.get("architecture", "direct")).lower()
    common = {
        "base_channels": int(config.get("base_channels", 48)),
        "alpha_delta_scale": float(config.get("alpha_delta_scale", 0.25)),
    }
    if architecture in {"region_preserve", "region_preserve_v2"}:
        return RegionPreservingPerioralNet(
            **common,
            ring_residual_scale=float(config.get("ring_residual_scale", 0.08)),
        )
    if architecture != "direct":
        raise ValueError(f"Unsupported perioral architecture: {architecture}")
    return PerioralCompletionNet(**common)
