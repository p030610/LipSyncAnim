from __future__ import annotations

from dataclasses import dataclass
from typing import Final, TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .contract_lnet_v1 import (
    ARCHITECTURE_ID,
    MASK_TOLERANCE,
    LNetV1ContractError,
    LNetV1ModelBatch,
    effective_edit_support,
    validate_model_batch,
)
from .lnet_blocks_v1 import (
    BottleneckCrossAttention,
    CompactFFCResidual,
    PyramidEncoder,
    SharedDecoder,
    Wav2VecAudioAdapter,
)
from .rasterizer import LowerFaceRasterizerV2


class LNetV1Diagnostics(TypedDict):
    architecture_id: str
    cross_attention_resolution: tuple[int, int]
    ffc_residual_blocks: int
    audio_window: tuple[int, int]
    reference_count: int
    full_reference_spatial_access: bool


@dataclass(frozen=True, slots=True)
class LowerFaceLNetV1Config:
    base_channels: int = 36
    raster_sigma: float = 2.5

    def __post_init__(self) -> None:
        if self.base_channels < 4 or self.base_channels % 4 != 0:
            raise ValueError("base_channels must be a positive multiple of four")


class _IdentityEncoder(nn.Module):
    def __init__(self, base_channels: int, output_channels: int) -> None:
        super().__init__()
        self.encoder = PyramidEncoder(3, max(base_channels // 2, 4))
        self.project = nn.Linear(max(base_channels // 2, 4) * 16, output_channels)

    def forward(self, references_rgb: torch.Tensor) -> torch.Tensor:
        batch, references = references_rgb.shape[:2]
        reduced = F.interpolate(
            references_rgb.flatten(0, 1), size=(64, 80), mode="bilinear", align_corners=False
        )
        encoded = self.encoder(reduced)[-1]
        tokens = self.project(F.adaptive_avg_pool2d(encoded, 1).flatten(1))
        return tokens.view(batch, references, -1).mean(dim=1)


class LowerFaceLNetV1(nn.Module):
    architecture_id: Final = ARCHITECTURE_ID

    def __init__(self, config: LowerFaceLNetV1Config | None = None) -> None:
        super().__init__()
        self.config = config or LowerFaceLNetV1Config()
        base = self.config.base_channels
        bottleneck = base * 16
        self.rasterizer = LowerFaceRasterizerV2((256, 320), self.config.raster_sigma)
        self.source_encoder = PyramidEncoder(7, base)
        self.geometry_encoder = PyramidEncoder(17, base)
        self.reference_encoder = PyramidEncoder(3, base)
        self.identity_encoder = _IdentityEncoder(base, bottleneck)
        self.geometry_attention = BottleneckCrossAttention(bottleneck)
        self.reference_attention = BottleneckCrossAttention(bottleneck)
        self.audio_adapter = Wav2VecAudioAdapter()
        self.geometry_token = nn.Linear(81, bottleneck)
        self.bottleneck_blocks = nn.ModuleList(
            CompactFFCResidual(bottleneck, bottleneck, bottleneck) for _ in range(4)
        )
        self.decoder = SharedDecoder(base)
        self.direct_head = nn.Conv2d(base, 3, 3, 1, 1)
        self.reference_head = nn.Conv2d(base, 3, 3, 1, 1)
        self.transition_head = nn.Conv2d(base, 3, 3, 1, 1)

    def diagnostics(self) -> LNetV1Diagnostics:
        return {
            "architecture_id": self.architecture_id,
            "cross_attention_resolution": (16, 20),
            "ffc_residual_blocks": len(self.bottleneck_blocks),
            "audio_window": (17, 768),
            "reference_count": 5,
            "full_reference_spatial_access": False,
        }

    @staticmethod
    def _check_ownership(batch: LNetV1ModelBatch) -> torch.Tensor:
        ownership = torch.cat(
            (
                batch.direct_rgb_ownership_mask.float(),
                batch.safe_reference_skin_mask.float(),
                batch.mouth_skin_transition_mask.float(),
            ),
            dim=1,
        )
        partition = ownership.sum(dim=1, keepdim=True)
        edit = batch.edit_union_mask.float()
        edit_support = effective_edit_support(edit)
        if torch.any(partition > 1 + MASK_TOLERANCE):
            raise LNetV1ContractError("V5 ownership masks overlap")
        if torch.any(edit_support & (torch.abs(partition - 1) > MASK_TOLERANCE)):
            raise LNetV1ContractError(
                "V5 ownership must fully assign effective edit support"
            )
        if torch.any((~edit_support) & torch.any(ownership > 0, dim=1, keepdim=True)):
            raise LNetV1ContractError("V5 ownership escapes the effective edit support")
        if torch.any((~edit_support) & (batch.alpha_target_mask > 0)):
            raise LNetV1ContractError("V5 alpha escapes the effective edit support")
        if torch.any((batch.nose_exclusion_mask > 0.5) & (batch.alpha_target_mask > 0)):
            raise ValueError("V5 alpha enters the nose exclusion")
        return ownership

    def _spatial_conditions(self, batch: LNetV1ModelBatch) -> torch.Tensor:
        allowed = torch.ones_like(batch.alpha_target_mask)
        raster = self.rasterizer(batch.target_points_px, batch.target_points_px, allowed)
        teeth = batch.geometry81[:, 80:81, None, None].expand_as(allowed)
        masks = (
            batch.source_lip_support_mask,
            batch.target_lip_support_mask,
            batch.direct_rgb_ownership_mask,
            batch.safe_reference_skin_mask,
            batch.mouth_skin_transition_mask,
            batch.edit_union_mask,
            batch.alpha_target_mask,
            batch.nose_exclusion_mask,
        )
        return torch.cat((raster["condition"], teeth, *masks), dim=1)

    def forward(
        self, *, audio_enabled: bool = True, **inputs: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        batch = validate_model_batch(inputs)
        ownership = self._check_ownership(batch)
        alpha = batch.alpha_target_mask.float()
        height, width = batch.source_rgb.shape[-2:]
        y = torch.linspace(-1, 1, height, device=batch.source_rgb.device, dtype=batch.source_rgb.dtype)
        x = torch.linspace(-1, 1, width, device=batch.source_rgb.device, dtype=batch.source_rgb.dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        coordinates = torch.stack((xx, yy))[None].expand(len(batch.source_rgb), -1, -1, -1)
        source_input = torch.cat(
            (batch.source_masked, batch.edit_union_mask, alpha, coordinates), dim=1
        )
        spatial_raster = self._spatial_conditions(batch).to(batch.source_rgb.dtype)
        source_features = self.source_encoder(source_input)
        geometry_features = self.geometry_encoder(spatial_raster)

        safe_reference_mean = batch.references_skin_rgb.mean(dim=1)
        spatial_reference_features = self.reference_encoder(safe_reference_mean)
        bottleneck = self.geometry_attention(source_features[-1], geometry_features[-1])
        bottleneck = self.reference_attention(bottleneck, spatial_reference_features[-1])
        identity = self.identity_encoder(batch.references_rgb)
        geometry = self.geometry_token(batch.geometry81)
        audio = self.audio_adapter(batch.audio_window) if audio_enabled else None
        for block in self.bottleneck_blocks:
            bottleneck = block(bottleneck, geometry, audio, identity)

        decoded = self.decoder(bottleneck, source_features)
        direct_mouth_rgb = torch.sigmoid(self.direct_head(decoded))
        reference_skin_rgb = torch.sigmoid(self.reference_head(decoded))
        transition_rgb = torch.sigmoid(self.transition_head(decoded))
        completed = (
            direct_mouth_rgb * ownership[:, 0:1]
            + reference_skin_rgb * ownership[:, 1:2]
            + transition_rgb * ownership[:, 2:3]
        )
        final = batch.source_rgb * (1 - alpha) + completed * alpha
        final = torch.where(alpha.expand_as(final) == 0, batch.source_rgb, final).clamp(0, 1)
        return {
            "direct_mouth_rgb": direct_mouth_rgb,
            "reference_skin_rgb": reference_skin_rgb,
            "transition_rgb": transition_rgb,
            "completed_lower_face": completed,
            "final_output": final,
            "output": final,
            "alpha": alpha,
            "target_points_px": batch.target_points_px,
            "spatial_raster": spatial_raster,
            "ownership": ownership,
            "spatial_reference_bottleneck": spatial_reference_features[-1],
            "identity_token": identity,
            "audio_token": audio if audio is not None else identity.new_zeros(len(identity), 128),
        }


__all__ = ["LowerFaceLNetV1", "LowerFaceLNetV1Config"]
