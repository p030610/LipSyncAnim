from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_v2 import ResidualBlock
from .model_v5_dinet import ConvNormAct, FeatureEncoder
from .model_v6_spatial import SpatialGeometryConditionedDINetGenerator


class DenseLandmarkWarp(nn.Module):
    """Warp reference RGB into target ROI coordinates from paired mouth points."""

    def __init__(self, image_size: int, sigma: float = 14.0) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.sigma = float(sigma)
        axis = torch.arange(self.image_size, dtype=torch.float32)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("grid_x", xx[None, None], persistent=False)
        self.register_buffer("grid_y", yy[None, None], persistent=False)

    def forward(
        self,
        reference: torch.Tensor,
        target_points: torch.Tensor,
        reference_points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_x = target_points[..., 0, None, None]
        target_y = target_points[..., 1, None, None]
        distance2 = (self.grid_x - target_x).square() + (self.grid_y - target_y).square()
        weights = torch.exp(-distance2 / (2.0 * self.sigma * self.sigma))
        weight_sum = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)

        displacement = reference_points - target_points
        dx = (weights * displacement[..., 0, None, None]).sum(dim=1, keepdim=True) / weight_sum
        dy = (weights * displacement[..., 1, None, None]).sum(dim=1, keepdim=True) / weight_sum
        confidence = (1.0 - torch.exp(-weight_sum)).clamp(0.0, 1.0)
        sample_x = self.grid_x + dx * confidence
        sample_y = self.grid_y + dy * confidence
        scale = float(max(1, self.image_size - 1))
        sample_grid = torch.stack(
            [sample_x[:, 0] / scale * 2.0 - 1.0, sample_y[:, 0] / scale * 2.0 - 1.0],
            dim=-1,
        )
        warped = F.grid_sample(
            reference,
            sample_grid.to(dtype=reference.dtype),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return warped, confidence.to(dtype=reference.dtype), sample_grid


class ThinPlateSplineLandmarkWarp(nn.Module):
    """Regularized inverse TPS warp from target landmarks to reference RGB."""

    def __init__(self, image_size: int, sigma: float = 14.0, regularization: float = 1e-4) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.sigma = float(sigma)
        self.regularization = float(regularization)
        axis = torch.linspace(-1.0, 1.0, self.image_size, dtype=torch.float32)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("normalized_grid", torch.stack([xx, yy], dim=-1)[None], persistent=False)

    @staticmethod
    def _kernel(distance2: torch.Tensor) -> torch.Tensor:
        return distance2 * torch.log(distance2.clamp_min(1e-8))

    def forward(
        self,
        reference: torch.Tensor,
        target_points: torch.Tensor,
        reference_points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Solve in float32 even under autocast; small landmark systems are
        # numerically fragile in fp16.
        scale = float(max(1, self.image_size - 1))
        target = target_points.float() / scale * 2.0 - 1.0
        source = reference_points.float() / scale * 2.0 - 1.0
        batch, count, _ = target.shape
        pairwise2 = torch.cdist(target, target).square()
        kernel = self._kernel(pairwise2)
        eye = torch.eye(count, device=target.device, dtype=target.dtype)[None]
        kernel = kernel + self.regularization * eye
        ones = torch.ones(batch, count, 1, device=target.device, dtype=target.dtype)
        affine_basis = torch.cat([ones, target], dim=-1)
        zeros = torch.zeros(batch, 3, 3, device=target.device, dtype=target.dtype)
        system = torch.cat(
            [
                torch.cat([kernel, affine_basis], dim=-1),
                torch.cat([affine_basis.transpose(1, 2), zeros], dim=-1),
            ],
            dim=1,
        )
        rhs = torch.cat(
            [source, torch.zeros(batch, 3, 2, device=target.device, dtype=target.dtype)],
            dim=1,
        )
        parameters = torch.linalg.solve(system, rhs)
        radial_weights = parameters[:, :count]
        affine_weights = parameters[:, count:]

        query = self.normalized_grid.expand(batch, -1, -1, -1).reshape(batch, -1, 2)
        query_distance2 = torch.cdist(query, target).square()
        mapped = self._kernel(query_distance2) @ radial_weights
        query_basis = torch.cat(
            [torch.ones(batch, query.shape[1], 1, device=query.device, dtype=query.dtype), query],
            dim=-1,
        )
        sample_grid = (mapped + query_basis @ affine_weights).reshape(
            batch, self.image_size, self.image_size, 2
        )
        sigma_normalized = max(1e-4, 2.0 * self.sigma / scale)
        confidence = torch.exp(
            -query_distance2.amin(dim=-1) / (2.0 * sigma_normalized * sigma_normalized)
        ).reshape(batch, 1, self.image_size, self.image_size)
        warped = F.grid_sample(
            reference,
            sample_grid.to(dtype=reference.dtype),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return warped, confidence.to(dtype=reference.dtype), sample_grid


class GeometryCoupledRefiner(nn.Module):
    """Predict layer appearance while geometry masks perform the final spatial composition."""

    def __init__(
        self,
        condition_channels: int,
        base_channels: int = 32,
        residual_scale: float = 0.25,
        minimum_warp_mix: float = 0.25,
        strict_semantic_layers: bool = False,
        direct_inner_layer: bool = False,
    ) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.minimum_warp_mix = float(minimum_warp_mix)
        self.strict_semantic_layers = bool(strict_semantic_layers)
        self.direct_inner_layer = bool(direct_inner_layer)
        in_channels = 3 + 3 + 3 + condition_channels + 1 + 1 + 1
        self.full = nn.Sequential(ConvNormAct(in_channels, base_channels), ResidualBlock(base_channels))
        self.half_block = nn.Sequential(
            ConvNormAct(base_channels, base_channels * 2, stride=2),
            ResidualBlock(base_channels * 2),
        )
        self.quarter_block = nn.Sequential(
            ConvNormAct(base_channels * 2, base_channels * 4, stride=2),
            ResidualBlock(base_channels * 4),
            ResidualBlock(base_channels * 4),
        )
        self.up_half = nn.Sequential(
            ConvNormAct(base_channels * 4 + base_channels * 2, base_channels * 2),
            ResidualBlock(base_channels * 2),
        )
        self.up_full = nn.Sequential(
            ConvNormAct(base_channels * 2 + base_channels, base_channels),
            ResidualBlock(base_channels),
        )
        self.layers = nn.Conv2d(base_channels, 9, 3, padding=1)
        nn.init.zeros_(self.layers.weight)
        nn.init.zeros_(self.layers.bias)
        self.warp_mix_logit = nn.Parameter(torch.tensor(-2.944439))

    def forward(
        self,
        base_rgb: torch.Tensor,
        warped_reference: torch.Tensor,
        masked_source: torch.Tensor,
        condition: torch.Tensor,
        warp_confidence: torch.Tensor,
        outer_mask: torch.Tensor,
        inner_mask: torch.Tensor,
        hole_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        inputs = torch.cat(
            [base_rgb, warped_reference, masked_source, condition, warp_confidence, outer_mask, inner_mask],
            dim=1,
        )
        x_full = self.full(inputs)
        x_half = self.half_block(x_full)
        x_quarter = self.quarter_block(x_half)
        x = F.interpolate(x_quarter, size=x_half.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up_half(torch.cat([x, x_half], dim=1))
        x = F.interpolate(x, size=x_full.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up_full(torch.cat([x, x_full], dim=1))
        skin_logits, lip_logits, inner_logits = self.layers(x).chunk(3, dim=1)
        skin_delta = torch.tanh(skin_logits)
        lip_delta = torch.tanh(lip_logits)
        inner_delta = torch.tanh(inner_logits)

        scale = self.residual_scale
        warp_mix = self.minimum_warp_mix + (1.0 - self.minimum_warp_mix) * torch.sigmoid(
            self.warp_mix_logit
        )
        if self.strict_semantic_layers:
            # Do not let a mouth already present in the V6 draft leak into every layer.
            hole = hole_mask.clamp(0.0, 1.0)
            skin_fill = torch.sigmoid(skin_logits)
            skin_rgb = (masked_source * (1.0 - hole) + skin_fill * hole).clamp(0.0, 1.0)
            # Lip-band RGB is structurally forbidden from painting a second mouth.
            # Only the target inner mask may reveal the mouth-interior layer.
            lip_rgb = (
                warped_reference + (scale * lip_delta if self.direct_inner_layer else 0.0)
            ).clamp(0.0, 1.0)
            if self.direct_inner_layer:
                # The V6 draft often contains a mouth from the wrong geometry. A
                # direct layer prevents those teeth/lips from surviving as a skip.
                inner_rgb = torch.sigmoid(inner_logits)
            else:
                inner_rgb = (base_rgb + inner_delta).clamp(0.0, 1.0)
        else:
            skin_rgb = (base_rgb + scale * skin_delta).clamp(0.0, 1.0)
            lip_rgb = (
                base_rgb
                + warp_mix * warp_confidence * (warped_reference - base_rgb)
                + scale * lip_delta
            ).clamp(0.0, 1.0)
            inner_rgb = (base_rgb + scale * inner_delta).clamp(0.0, 1.0)

        inner = torch.minimum(inner_mask, outer_mask).clamp(0.0, 1.0)
        lip_band = (outer_mask - inner).clamp(0.0, 1.0)
        skin_weight = (1.0 - outer_mask).clamp(0.0, 1.0)
        synthesis = skin_rgb * skin_weight + lip_rgb * lip_band + inner_rgb * inner
        normalizer = (skin_weight + lip_band + inner).clamp_min(1e-4)
        synthesis = synthesis / normalizer
        return {
            "rgb": synthesis.clamp(0.0, 1.0),
            "skin_rgb": skin_rgb,
            "lip_rgb": lip_rgb,
            "inner_rgb": inner_rgb,
            "lip_band": lip_band,
            "warp_mix": warp_mix,
        }


class GeometryDrivenDINetGenerator(nn.Module):
    """V7 renderer: V6 backbone plus explicit landmark warp and geometry-coupled RGB layers."""

    def __init__(
        self,
        image_size: int = 192,
        base_channels: int = 48,
        hole_width_ratio: float = 0.72,
        hole_height_ratio: float = 0.66,
        hole_center_y_ratio: float = 0.52,
        feather_radius: int = 5,
        geometry_sigma: float = 2.4,
        geometry_scale: float = 0.92,
        spatial_gain_init: float = 0.15,
        warp_sigma: float = 14.0,
        refiner_channels: int = 32,
        refiner_residual_scale: float = 0.25,
        minimum_warp_mix: float = 0.25,
        strict_semantic_layers: bool = False,
        direct_inner_layer: bool = False,
        warp_mode: str = "dense",
        tps_regularization: float = 1e-4,
        isolate_lip_appearance: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = SpatialGeometryConditionedDINetGenerator(
            image_size=image_size,
            base_channels=base_channels,
            hole_width_ratio=hole_width_ratio,
            hole_height_ratio=hole_height_ratio,
            hole_center_y_ratio=hole_center_y_ratio,
            feather_radius=feather_radius,
            geometry_sigma=geometry_sigma,
            geometry_scale=geometry_scale,
            spatial_gain_init=spatial_gain_init,
        )
        if warp_mode == "dense":
            self.warp = DenseLandmarkWarp(image_size=image_size, sigma=warp_sigma)
        elif warp_mode == "tps":
            self.warp = ThinPlateSplineLandmarkWarp(
                image_size=image_size, sigma=warp_sigma, regularization=tps_regularization
            )
        else:
            raise ValueError(f"Unsupported warp_mode: {warp_mode}")
        self.warp_mode = str(warp_mode)
        self.isolate_lip_appearance = bool(isolate_lip_appearance)
        self.refiner = GeometryCoupledRefiner(
            condition_channels=self.backbone.rasterizer.condition_channels,
            base_channels=refiner_channels,
            residual_scale=refiner_residual_scale,
            minimum_warp_mix=minimum_warp_mix,
            strict_semantic_layers=strict_semantic_layers,
            direct_inner_layer=direct_inner_layer,
        )

    @property
    def rasterizer(self):
        return self.backbone.rasterizer

    def build_hole_mask(self, image: torch.Tensor) -> torch.Tensor:
        return self.backbone.build_hole_mask(image)

    def forward(
        self,
        source_roi: torch.Tensor,
        reference_roi: torch.Tensor,
        geometry81: torch.Tensor,
        pose6: torch.Tensor,
        reference_geometry81: torch.Tensor,
        reference_pose6: torch.Tensor,
        hole_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        base = self.backbone(source_roi, reference_roi, geometry81, pose6, hole_mask=hole_mask)
        target_raster = self.rasterizer(geometry81.float(), pose6.float())
        reference_raster = self.rasterizer(reference_geometry81.float(), reference_pose6.float())
        warped_reference, warp_confidence, sample_grid = self.warp(
            reference_roi,
            target_raster["pixel_points"],
            reference_raster["pixel_points"],
        )
        reference_outer = reference_raster["lip_mask"].to(dtype=reference_roi.dtype)
        reference_inner = reference_raster["inner_mouth_mask"].to(dtype=reference_roi.dtype)
        reference_lip_band = (reference_outer - reference_inner).clamp(0.0, 1.0)
        warped_reference_lip_band = F.grid_sample(
            reference_lip_band,
            sample_grid.to(dtype=reference_lip_band.dtype),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).clamp(0.0, 1.0)
        lip_color = (
            (reference_roi * reference_lip_band).sum(dim=(2, 3), keepdim=True)
            / reference_lip_band.sum(dim=(2, 3), keepdim=True).clamp_min(1e-4)
        )
        sanitized_warped_reference = (
            warped_reference * warped_reference_lip_band
            + lip_color * (1.0 - warped_reference_lip_band)
        )
        # Direct semantic mode must not receive a spatial copy of the reference
        # mouth. Its lip silhouette is defined exclusively by the target masks.
        lip_appearance_reference = (
            lip_color.expand_as(reference_roi)
            if self.isolate_lip_appearance
            else sanitized_warped_reference
        )
        outer = target_raster["lip_mask"].to(dtype=source_roi.dtype)
        inner = target_raster["inner_mouth_mask"].to(dtype=source_roi.dtype)
        refined = self.refiner(
            base["synthesis_rgb"],
            lip_appearance_reference if self.refiner.strict_semantic_layers else warped_reference,
            base["masked_source"],
            base["geometry_condition"],
            warp_confidence,
            outer,
            inner,
            base["replace_alpha"],
        )
        synthesis = refined["rgb"]
        rgb = source_roi * (1.0 - base["replace_alpha"]) + synthesis * base["replace_alpha"]
        base.update(
            {
                "rgb": rgb.clamp(0.0, 1.0),
                "synthesis_rgb": synthesis,
                "v6_synthesis_rgb": base["synthesis_rgb"],
                "warped_reference_rgb": warped_reference,
                "sanitized_warped_reference_rgb": sanitized_warped_reference,
                "lip_appearance_reference_rgb": lip_appearance_reference,
                "warped_reference_lip_band": warped_reference_lip_band,
                "warp_confidence": warp_confidence,
                "warp_sample_grid": sample_grid,
                "geometry_lip_mask": outer,
                "geometry_inner_mouth_mask": inner,
                "geometry_lip_band": refined["lip_band"],
                "skin_layer_rgb": refined["skin_rgb"],
                "lip_layer_rgb": refined["lip_rgb"],
                "inner_layer_rgb": refined["inner_rgb"],
                "warp_mix": refined["warp_mix"],
                "reference_geometry_pixel_points": reference_raster["pixel_points"],
            }
        )
        return base


class GeometryImageProbe(nn.Module):
    """Regress canonical geometry81 while retaining mouth-local spatial layout."""

    def __init__(self, base_channels: int = 24) -> None:
        super().__init__()
        self.encoder = FeatureEncoder(3, base_channels)
        channels = base_channels * 4
        self.tail = nn.Sequential(
            ConvNormAct(channels, channels * 2, stride=2),
            ResidualBlock(channels * 2),
            ConvNormAct(channels * 2, channels * 2, stride=2),
            ResidualBlock(channels * 2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.pose = nn.Sequential(nn.Linear(6, 32), nn.SiLU(inplace=True), nn.Linear(32, 32))
        self.head = nn.Sequential(
            nn.Linear(channels * 2 * 6 * 6 + 32, 512),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 81),
        )

    def forward(self, image: torch.Tensor, pose6: torch.Tensor) -> torch.Tensor:
        feature = self.tail(self.encoder(image)).flatten(1)
        raw = self.head(torch.cat([feature, self.pose(pose6)], dim=1))
        return torch.cat([raw[:, :80], torch.sigmoid(raw[:, 80:81])], dim=1)


def make_ema_probe(probe: GeometryImageProbe) -> GeometryImageProbe:
    ema = copy.deepcopy(probe).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema_probe(ema: nn.Module, probe: nn.Module, decay: float) -> None:
    for ema_parameter, parameter in zip(ema.parameters(), probe.parameters()):
        ema_parameter.lerp_(parameter, 1.0 - float(decay))
    for ema_buffer, buffer in zip(ema.buffers(), probe.buffers()):
        ema_buffer.copy_(buffer)


def load_v6_backbone(model: GeometryDrivenDINetGenerator, checkpoint: str, device: torch.device) -> tuple[list[str], list[str]]:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    state = payload.get("model", payload)
    incompatible = model.backbone.load_state_dict(state, strict=False)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)
