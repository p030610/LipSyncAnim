from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 4, 2, 1),
            nn.GroupNorm(1, out_channels),
            nn.SiLU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class PyramidEncoder(nn.Module):
    def __init__(self, in_channels: int, base_channels: int) -> None:
        super().__init__()
        channels = [base_channels * (2**index) for index in range(5)]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], 3, 1, 1),
            nn.GroupNorm(1, channels[0]),
            nn.SiLU(),
        )
        self.down = nn.ModuleList(
            DownBlock(channels[index], channels[index + 1]) for index in range(4)
        )

    def forward(self, value: torch.Tensor) -> list[torch.Tensor]:
        features = [self.stem(value)]
        for block in self.down:
            features.append(block(features[-1]))
        return features


class BottleneckCrossAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        heads = 8 if channels % 8 == 0 else 4
        self.norm_query = nn.LayerNorm(channels)
        self.norm_context = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.output_norm = nn.LayerNorm(channels)

    def forward(self, source: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = source.shape
        query = source.flatten(2).transpose(1, 2)
        key_value = context.flatten(2).transpose(1, 2)
        attended, _ = self.attention(
            self.norm_query(query),
            self.norm_context(key_value),
            self.norm_context(key_value),
            need_weights=False,
        )
        output = self.output_norm(query + attended)
        return output.transpose(1, 2).reshape(batch, channels, height, width)


class TemporalConvBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.depthwise = nn.Conv1d(
            channels, channels, 3, padding=dilation, dilation=dilation, groups=channels
        )
        self.project = nn.Conv1d(channels, channels, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.project(F.silu(self.depthwise(self.norm(value))))


class Wav2VecAudioAdapter(nn.Module):
    def __init__(self, output_channels: int = 128) -> None:
        super().__init__()
        self.input_projection = nn.Linear(768, output_channels)
        self.temporal_blocks = nn.ModuleList(
            TemporalConvBlock(output_channels, dilation) for dilation in (1, 2, 4)
        )
        self.attention_score = nn.Linear(output_channels, 1)
        self.center_strength = nn.Parameter(torch.tensor(1.0))

    def forward(self, audio_window: torch.Tensor) -> torch.Tensor:
        sequence = self.input_projection(audio_window)
        temporal = sequence.transpose(1, 2)
        for block in self.temporal_blocks:
            temporal = block(temporal)
        sequence = temporal.transpose(1, 2)
        positions = torch.arange(17, device=sequence.device, dtype=sequence.dtype)
        centered_bias = -(positions - 8).abs() * F.softplus(self.center_strength)
        weights = torch.softmax(self.attention_score(sequence).squeeze(-1) + centered_bias, dim=1)
        return torch.sum(sequence * weights.unsqueeze(-1), dim=1)


class CompactFFCResidual(nn.Module):
    def __init__(self, channels: int, geometry_dim: int, identity_dim: int) -> None:
        super().__init__()
        local_channels = channels // 2
        global_channels = channels - local_channels
        self.local_channels = local_channels
        self.norm = nn.GroupNorm(1, channels, affine=False)
        self.local = nn.Sequential(
            nn.Conv2d(local_channels, local_channels, 3, 1, 1, groups=local_channels),
            nn.Conv2d(local_channels, local_channels, 1),
        )
        self.global_mix = nn.Sequential(
            nn.Conv2d(global_channels, global_channels, 3, 1, 2, dilation=2, groups=global_channels),
            nn.Conv2d(global_channels, global_channels, 1),
        )
        self.cross_mix = nn.Conv2d(channels, channels, 1)
        self.geometry_film = nn.Linear(geometry_dim, channels * 2)
        self.audio_film = nn.Linear(128, channels * 2)
        self.identity_film = nn.Linear(identity_dim, channels * 2)

    @staticmethod
    def _film(parameters: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale, shift = parameters.chunk(2, dim=1)
        return scale[:, :, None, None], shift[:, :, None, None]

    def forward(
        self,
        value: torch.Tensor,
        geometry: torch.Tensor,
        audio: torch.Tensor | None,
        identity: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.norm(value)
        geometry_scale, geometry_shift = self._film(self.geometry_film(geometry))
        identity_scale, identity_shift = self._film(self.identity_film(identity))
        scale = geometry_scale + identity_scale
        shift = geometry_shift + identity_shift
        if audio is not None:
            audio_scale, audio_shift = self._film(self.audio_film(audio))
            scale = scale + audio_scale
            shift = shift + audio_shift
        conditioned = normalized * (1 + scale) + shift
        local, global_value = conditioned.split(
            (self.local_channels, conditioned.shape[1] - self.local_channels), dim=1
        )
        global_context = F.adaptive_avg_pool2d(global_value, 1)
        mixed = torch.cat(
            (self.local(local), self.global_mix(global_value) + global_context), dim=1
        )
        return value + self.cross_mix(F.silu(mixed))


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, 1, 1),
            nn.GroupNorm(1, out_channels),
            nn.SiLU(),
        )

    def forward(self, value: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        resized = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat((resized, skip), dim=1))


class SharedDecoder(nn.Module):
    def __init__(self, base_channels: int) -> None:
        super().__init__()
        channels = [base_channels * (2**index) for index in range(5)]
        self.up = nn.ModuleList(
            UpBlock(channels[index], channels[index - 1], channels[index - 1])
            for index in range(4, 0, -1)
        )

    def forward(self, value: torch.Tensor, source_features: list[torch.Tensor]) -> torch.Tensor:
        output = value
        for block, skip in zip(self.up, reversed(source_features[:-1])):
            output = block(output, skip)
        return output


__all__ = [
    "BottleneckCrossAttention",
    "CompactFFCResidual",
    "PyramidEncoder",
    "SharedDecoder",
    "Wav2VecAudioAdapter",
]
