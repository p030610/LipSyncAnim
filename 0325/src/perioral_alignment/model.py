from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pose_aware_roi_generator.rasterizer import GeometryRasterizer


def _group_count(channels: int) -> int:
    for groups in (16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


class FeatureEncoder(nn.Module):
    def __init__(self, in_channels: int, base_channels: int) -> None:
        super().__init__()
        channels = (base_channels, base_channels * 2, base_channels * 3, base_channels * 4)
        self.blocks = nn.ModuleList(
            [
                ConvBlock(in_channels, channels[0]),
                ConvBlock(channels[0], channels[1], stride=2),
                ConvBlock(channels[1], channels[2], stride=2),
                ConvBlock(channels[2], channels[3], stride=2),
            ]
        )

    def forward(self, value: torch.Tensor) -> list[torch.Tensor]:
        features = []
        for block in self.blocks:
            value = block(value)
            features.append(value)
        return features


class GeometryAnchoredAlignNet(nn.Module):
    """Residual feature registration around a projection63 mouth anchor.

    Geometry fixes the generated mouth location. The network can only predict a
    bounded residual flow and completion inside the source/generated mouth union.
    Original pixels outside that union are copied exactly to the output.
    """

    architecture_version = "geometry_anchored_alignnet_v1"

    def __init__(
        self,
        image_size: int = 192,
        base_channels: int = 40,
        max_flow_pixels: float = 6.0,
        core_erode: int = 1,
        union_dilate: int = 12,
        feather_radius: int = 3,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.max_flow_pixels = float(max_flow_pixels)
        self.core_erode = max(0, int(core_erode))
        self.union_dilate = max(1, int(union_dilate))
        self.feather_radius = max(1, int(feather_radius))
        self.rasterizer = GeometryRasterizer(
            image_size=image_size,
            sigma=2.4,
            geometry_scale=0.6667,
            use_mouth_topology=True,
            include_lip_mask_condition=True,
        )
        condition_channels = self.rasterizer.condition_channels
        # RGB plus union/core/ring/raw-alpha masks and XY coordinates.
        branch_channels = 3 + condition_channels + 6
        self.context_encoder = FeatureEncoder(branch_channels, base_channels)
        self.candidate_encoder = FeatureEncoder(branch_channels, base_channels)
        bottleneck_channels = base_channels * 8
        self.flow_head = nn.Sequential(
            ConvBlock(bottleneck_channels + condition_channels, base_channels * 4),
            nn.Conv2d(base_channels * 4, 3, 3, 1, 1),
        )
        nn.init.zeros_(self.flow_head[-1].weight)
        nn.init.zeros_(self.flow_head[-1].bias)

        decoder_in = base_channels * 8 + condition_channels + 1
        self.decode3 = ConvBlock(decoder_in, base_channels * 4)
        self.decode2 = ConvBlock(base_channels * 4 + base_channels * 6, base_channels * 3)
        self.decode1 = ConvBlock(base_channels * 3 + base_channels * 4, base_channels * 2)
        self.decode0 = ConvBlock(base_channels * 2 + base_channels * 2, base_channels)
        self.rgb_head = nn.Conv2d(base_channels, 6, 3, 1, 1)
        self.alpha_head = nn.Conv2d(base_channels, 1, 3, 1, 1)
        nn.init.zeros_(self.rgb_head.weight)
        nn.init.zeros_(self.rgb_head.bias)
        nn.init.zeros_(self.alpha_head.weight)
        nn.init.zeros_(self.alpha_head.bias)

        coordinates = torch.linspace(-1.0, 1.0, image_size)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.register_buffer("coordinates", torch.stack([xx, yy])[None], persistent=False)

    @staticmethod
    def _erode(mask: torch.Tensor, radius: int) -> torch.Tensor:
        if radius <= 0:
            return mask
        return -F.max_pool2d(-mask, radius * 2 + 1, stride=1, padding=radius)

    @staticmethod
    def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
        if radius <= 0:
            return mask
        return F.max_pool2d(mask, radius * 2 + 1, stride=1, padding=radius)

    @staticmethod
    def _blur(image: torch.Tensor, radius: int = 12) -> torch.Tensor:
        kernel = radius * 2 + 1
        return F.avg_pool2d(image, kernel, stride=1, padding=radius)

    def build_masks(
        self,
        generated_lip: torch.Tensor,
        original_lip: torch.Tensor,
        raw_alpha: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Rasterizer masks have long sigmoid tails. Sharpen them before
        # morphology or those tails would make almost half of the ROI editable.
        generated_lip = ((generated_lip - 0.30) / 0.40).clamp(0.0, 1.0)
        original_lip = ((original_lip - 0.30) / 0.40).clamp(0.0, 1.0)
        core = self._erode(generated_lip, self.core_erode)
        lip_union = torch.maximum(generated_lip, original_lip)
        union = self._dilate(lip_union, self.union_dilate)
        # Raw alpha is accepted only near a valid lip contour. Rectangular ROI
        # corners therefore cannot expand the editable support.
        alpha_near_lips = raw_alpha.clamp(0.0, 1.0) * self._dilate(
            lip_union, self.union_dilate + self.feather_radius
        )
        union = torch.maximum(union, alpha_near_lips)
        opaque = self._erode(union, self.feather_radius)
        ring = (union - opaque).clamp(0.0, 1.0)
        hole = (opaque - core).clamp(0.0, 1.0)
        return {
            "core": core,
            "hole": hole,
            "opaque": opaque,
            "ring": ring,
            "union": union,
        }

    @staticmethod
    def _warp(value: torch.Tensor, flow_pixels: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = value.shape
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=value.device, dtype=value.dtype),
            torch.linspace(-1.0, 1.0, width, device=value.device, dtype=value.dtype),
            indexing="ij",
        )
        base = torch.stack([x, y], dim=-1)[None].expand(batch, -1, -1, -1)
        normalized = torch.stack(
            [
                2.0 * flow_pixels[:, 0] / max(width - 1, 1),
                2.0 * flow_pixels[:, 1] / max(height - 1, 1),
            ],
            dim=-1,
        )
        return F.grid_sample(
            value,
            base + normalized,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def forward(
        self,
        source_face: torch.Tensor,
        candidate_face: torch.Tensor,
        raw_alpha: torch.Tensor,
        geometry81: torch.Tensor,
        pose6: torch.Tensor,
        projection63: torch.Tensor,
        original_geometry81: torch.Tensor | None = None,
        original_projection63: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        target_maps = self.rasterizer(
            geometry81.float(), pose6.float(), mouth_projection63=projection63.float()
        )
        if original_geometry81 is None:
            original_geometry81 = geometry81
        if original_projection63 is None:
            original_projection63 = projection63
        source_maps = self.rasterizer(
            original_geometry81.float(),
            pose6.float(),
            mouth_projection63=original_projection63.float(),
        )
        masks = self.build_masks(
            target_maps["lip_mask"].to(source_face.dtype),
            source_maps["lip_mask"].to(source_face.dtype),
            raw_alpha.to(source_face.dtype),
        )
        context = source_face * (1.0 - masks["opaque"]) + self._blur(source_face) * masks["opaque"]
        condition = target_maps["condition"].to(source_face.dtype)
        coords = self.coordinates.to(dtype=source_face.dtype).expand(source_face.shape[0], -1, -1, -1)
        shared = torch.cat(
            [condition, masks["core"], masks["hole"], masks["ring"], raw_alpha, coords], dim=1
        )
        context_features = self.context_encoder(torch.cat([context, shared], dim=1))
        candidate_features = self.candidate_encoder(torch.cat([candidate_face, shared], dim=1))

        condition_low = F.interpolate(condition, context_features[-1].shape[-2:], mode="bilinear", align_corners=False)
        motion = self.flow_head(torch.cat([context_features[-1], candidate_features[-1], condition_low], dim=1))
        low_flow = torch.tanh(motion[:, :2]) * self.max_flow_pixels
        confidence_low = torch.sigmoid(motion[:, 2:3])
        flow = F.interpolate(low_flow, self.image_size, mode="bilinear", align_corners=False)
        confidence = F.interpolate(confidence_low, self.image_size, mode="bilinear", align_corners=False)

        warped = []
        for feature in candidate_features:
            feature_flow = F.interpolate(flow, feature.shape[-2:], mode="bilinear", align_corners=False)
            feature_flow = feature_flow * (feature.shape[-1] / self.image_size)
            warped.append(self._warp(feature, feature_flow))
        warped_candidate = self._warp(candidate_face, flow)

        value = self.decode3(torch.cat([context_features[3], warped[3], condition_low, confidence_low], dim=1))
        value = F.interpolate(value, context_features[2].shape[-2:], mode="bilinear", align_corners=False)
        value = self.decode2(torch.cat([value, context_features[2], warped[2]], dim=1))
        value = F.interpolate(value, context_features[1].shape[-2:], mode="bilinear", align_corners=False)
        value = self.decode1(torch.cat([value, context_features[1], warped[1]], dim=1))
        value = F.interpolate(value, context_features[0].shape[-2:], mode="bilinear", align_corners=False)
        value = self.decode0(torch.cat([value, context_features[0], warped[0]], dim=1))

        candidate_delta, context_delta = torch.tanh(self.rgb_head(value)).chunk(2, dim=1)
        candidate_detail = (warped_candidate + 0.30 * candidate_delta).clamp(0.0, 1.0)
        context_completion = (context + 0.55 * context_delta).clamp(0.0, 1.0)
        aligned_or_completed = (
            confidence * candidate_detail + (1.0 - confidence) * context_completion
        )
        completion = (
            candidate_detail * masks["core"]
            + aligned_or_completed * (1.0 - masks["core"])
        ).clamp(0.0, 1.0)
        ring_alpha = torch.sigmoid(self.alpha_head(value)) * masks["ring"]
        alpha = (masks["opaque"] + ring_alpha).clamp(0.0, 1.0)
        output = source_face * (1.0 - alpha) + completion * alpha
        return {
            "output": output.clamp(0.0, 1.0),
            "completion": completion,
            "warped_candidate": warped_candidate,
            "context_completion": context_completion,
            "flow": flow,
            "confidence": confidence,
            "alpha": alpha,
            "ring_alpha": ring_alpha,
            **masks,
            "target_lip_mask": target_maps["lip_mask"],
            "original_lip_mask": source_maps["lip_mask"],
        }


__all__ = ["GeometryAnchoredAlignNet"]
