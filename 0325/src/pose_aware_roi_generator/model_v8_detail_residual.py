from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses_v2 import gaussian_blur


class DetailResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = min(8, channels)
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


@dataclass(frozen=True)
class DetailResidualConfig:
    channels: int = 32
    blocks: int = 4
    residual_scale: float = 0.12
    support_dilate: int = 7
    support_feather_kernel: int = 9
    highpass_kernel: int = 9
    highpass_sigma: float = 1.6
    support_mode: str = "outer_lip"
    lip_boundary_width: int = 2


class V8LipDetailResidualHead(nn.Module):
    """Adds a zero-initialized high-frequency residual inside the lip support."""

    input_channels = 11

    def __init__(self, config: DetailResidualConfig | None = None) -> None:
        super().__init__()
        self.config = config or DetailResidualConfig()
        channels = int(self.config.channels)
        self.stem = nn.Sequential(
            nn.Conv2d(self.input_channels, channels, 3, padding=1),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[DetailResidualBlock(channels) for _ in range(self.config.blocks)]
        )
        self.output = nn.Conv2d(channels, 4, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        with torch.no_grad():
            self.output.bias[3] = 2.0

    def support_mask(
        self,
        lip_mask: torch.Tensor,
        inner_mouth_mask: torch.Tensor,
    ) -> torch.Tensor:
        mode = str(self.config.support_mode).lower()
        if mode == "outer_lip":
            support = torch.maximum(lip_mask, inner_mouth_mask)
        elif mode == "inner_lip_edge":
            width = max(1, int(self.config.lip_boundary_width))
            eroded_lip = 1.0 - F.max_pool2d(
                1.0 - lip_mask.clamp(0.0, 1.0),
                kernel_size=width * 2 + 1,
                stride=1,
                padding=width,
            )
            lip_boundary = (lip_mask - eroded_lip).clamp(0.0, 1.0)
            support = torch.maximum(inner_mouth_mask, lip_boundary)
        else:
            raise ValueError(f"Unsupported detail support mode: {mode}")
        support = support.clamp(0.0, 1.0)
        radius = max(0, int(self.config.support_dilate))
        if radius > 0:
            support = F.max_pool2d(
                support,
                kernel_size=radius * 2 + 1,
                stride=1,
                padding=radius,
            )
        kernel = max(1, int(self.config.support_feather_kernel))
        if kernel % 2 == 0:
            kernel += 1
        if kernel > 1:
            support = gaussian_blur(
                support,
                kernel_size=kernel,
                sigma=max(1.0, kernel / 6.0),
            )
        return support.clamp(0.0, 1.0)

    def forward(
        self,
        base_rgb: torch.Tensor,
        synthesis_rgb: torch.Tensor,
        masked_source: torch.Tensor,
        lip_mask: torch.Tensor,
        inner_mouth_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        support = self.support_mask(lip_mask, inner_mouth_mask)
        features = self.stem(
            torch.cat(
                [
                    base_rgb,
                    synthesis_rgb,
                    masked_source,
                    lip_mask,
                    inner_mouth_mask,
                ],
                dim=1,
            )
        )
        raw = self.output(self.blocks(features))
        raw_residual = raw[:, :3]
        gate = torch.sigmoid(raw[:, 3:4])
        low_residual = gaussian_blur(
            raw_residual,
            kernel_size=self.config.highpass_kernel,
            sigma=self.config.highpass_sigma,
        )
        highpass_residual = raw_residual - low_residual
        residual = (
            torch.tanh(highpass_residual)
            * float(self.config.residual_scale)
            * gate
            * support
        )
        rgb = (base_rgb + residual).clamp(0.0, 1.0)
        return {
            "rgb": rgb,
            "base_rgb": base_rgb,
            "detail_residual": residual,
            "raw_detail_residual": raw_residual,
            "detail_gate": gate,
            "detail_support": support,
        }


def config_from_mapping(mapping: dict[str, object]) -> DetailResidualConfig:
    defaults = DetailResidualConfig()
    return DetailResidualConfig(
        channels=int(mapping.get("detail_channels", defaults.channels)),
        blocks=int(mapping.get("detail_blocks", defaults.blocks)),
        residual_scale=float(
            mapping.get("detail_residual_scale", defaults.residual_scale)
        ),
        support_dilate=int(
            mapping.get("detail_support_dilate", defaults.support_dilate)
        ),
        support_feather_kernel=int(
            mapping.get(
                "detail_support_feather_kernel",
                defaults.support_feather_kernel,
            )
        ),
        highpass_kernel=int(
            mapping.get("detail_highpass_kernel", defaults.highpass_kernel)
        ),
        highpass_sigma=float(
            mapping.get("detail_highpass_sigma", defaults.highpass_sigma)
        ),
        support_mode=str(
            mapping.get("detail_support_mode", defaults.support_mode)
        ),
        lip_boundary_width=int(
            mapping.get("detail_lip_boundary_width", defaults.lip_boundary_width)
        ),
    )


def load_detail_head(
    checkpoint: str,
    device: torch.device,
) -> tuple[V8LipDetailResidualHead, dict[str, object]]:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    config = dict(payload.get("config", {}))
    head = V8LipDetailResidualHead(config_from_mapping(config)).to(device)
    head.load_state_dict(payload["detail_head"], strict=True)
    return head.eval(), config
