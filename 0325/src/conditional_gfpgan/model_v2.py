from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import ConditionalGFPGANEnhancer, load_gfpgan_prior


def _small_init(module: nn.Module, std: float = 1e-4) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ConditionalGFPGANEnhancerV2(ConditionalGFPGANEnhancer):
    """Condition-required mouth enhancer built on the GFPGANv1.3 prior.

    GFPGAN contributes image and feature priors, but never replaces the face
    directly. Geometry, teeth and audio reach the final detail decoder through
    explicit paths. The projected mouth core is always opaque; only its outer
    feather is learned, so alpha cannot collapse to a raw-image bypass.
    """

    architecture_version = "conditional_gfpgan_v2_local_roi"

    def __init__(
        self,
        vendor_root: str | Path,
        face_size: int = 512,
        roi_size: int = 192,
        audio_feature_dim: int = 768,
        audio_hidden_dim: int = 256,
        audio_contexts: str | tuple[int, ...] = "1,2,3",
        condition_channels: int = 32,
        film_scale: float = 0.20,
        residual_scale: float = 0.35,
        core_dilate: int = 2,
        feather_radius: int = 5,
    ) -> None:
        super().__init__(
            vendor_root=vendor_root,
            face_size=face_size,
            roi_size=roi_size,
            audio_feature_dim=audio_feature_dim,
            audio_hidden_dim=audio_hidden_dim,
            audio_contexts=audio_contexts,
            condition_channels=condition_channels,
            film_scale=film_scale,
            residual_scale=residual_scale,
            support_dilate=core_dilate,
        )
        self.core_dilate = max(0, int(core_dilate))
        self.feather_radius = max(1, int(feather_radius))

        # Small non-zero initialization allows gradients to reach condition
        # encoders on the first step while remaining close to pretrained GFPGAN.
        for adapter in self.spatial_adapters:
            _small_init(adapter)
        for film in self.global_films:
            _small_init(film.affine[-1])

        last_channels = self.backbone.conv_body_up[-1].conv2.out_channels
        self.audio_detail = nn.Sequential(
            nn.Linear(audio_hidden_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 16),
        )
        self.teeth_detail = nn.Sequential(
            nn.Linear(1, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, 4),
        )
        detail_channels = last_channels + 3 + 3 + condition_channels + 16 + 4
        self.detail_head = nn.Sequential(
            nn.Conv2d(detail_channels, 96, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 64, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 32, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, 3, 1, 1),
        )
        self.boundary_alpha_head = nn.Sequential(
            nn.Conv2d(last_channels + condition_channels + 2, 32, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 3, 1, 1),
        )
        self.condition_decoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(last_channels, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 81),
        )
        _small_init(self.detail_head[-1])
        _small_init(self.boundary_alpha_head[-1])
        nn.init.constant_(self.boundary_alpha_head[-1].bias, 0.0)

        # V1 heads are intentionally unused and excluded from training.
        for module in (self.residual_head, self.alpha_head):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def set_train_stage(self, stage: str) -> None:
        super().set_train_stage(stage)
        for module in (self.residual_head, self.alpha_head):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def _core_and_ring(
        self,
        lip_mask: torch.Tensor,
        raw_alpha: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Convert the differentiable polygon into an opaque center while
        # retaining a narrow soft transition at its boundary.
        core = ((lip_mask - 0.30) / 0.35).clamp(0.0, 1.0)
        if self.core_dilate > 0:
            radius = self.core_dilate
            core = F.max_pool2d(
                core, kernel_size=radius * 2 + 1, stride=1, padding=radius
            )
        outer = F.max_pool2d(
            core,
            kernel_size=self.feather_radius * 2 + 1,
            stride=1,
            padding=self.feather_radius,
        )
        ring = (outer - core).clamp(0.0, 1.0) * raw_alpha.clamp(0.0, 1.0)
        support = (core + ring).clamp(0.0, 1.0)
        return core, ring, support

    def forward(
        self,
        raw_face: torch.Tensor,
        raw_alpha: torch.Tensor,
        geometry81: torch.Tensor,
        pose6: torch.Tensor,
        projection63: torch.Tensor,
        roi_box: torch.Tensor,
        audio_window: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        maps = self.condition_builder(geometry81, pose6, projection63, roi_box)
        condition_map = maps["condition"].to(raw_face.dtype)
        spatial = self.spatial_stem(condition_map)
        audio = self.audio_encoder(audio_window)
        global_condition = self.geometry_audio(
            torch.cat([geometry81.float(), audio.float()], dim=1)
        ).to(raw_face.dtype)

        x = raw_face * 2.0 - 1.0
        conditions: list[torch.Tensor] = []
        skips: list[torch.Tensor] = []
        feat = F.leaky_relu_(self.backbone.conv_body_first(x), 0.2)
        for block in self.backbone.conv_body_down:
            feat = block(feat)
            skips.insert(0, feat)
        feat = F.leaky_relu_(self.backbone.final_conv(feat), 0.2)
        style_code = self.backbone.final_linear(feat.flatten(1))
        if self.backbone.different_w:
            style_code = style_code.view(style_code.size(0), -1, 512)

        for index, block in enumerate(self.backbone.conv_body_up):
            feat = block(feat + skips[index])
            spatial_level = F.interpolate(
                spatial, size=feat.shape[-2:], mode="bilinear", align_corners=False
            )
            feat = feat + self.spatial_adapters[index](spatial_level)
            feat = self.global_films[index](feat, global_condition)
            conditions.extend(
                [
                    self.backbone.condition_scale[index](feat),
                    self.backbone.condition_shift[index](feat),
                ]
            )

        prior, _ = self.backbone.stylegan_decoder(
            [style_code],
            conditions,
            return_latents=False,
            input_is_latent=self.backbone.input_is_latent,
            randomize_noise=False,
        )
        prior = ((prior + 1.0) * 0.5).clamp(0.0, 1.0)
        spatial_full = F.interpolate(
            spatial, size=raw_face.shape[-2:], mode="bilinear", align_corners=False
        )
        feat_local = self.condition_builder.crop(feat, roi_box)
        prior_local = self.condition_builder.crop(prior, roi_box)
        raw_local = self.condition_builder.crop(raw_face, roi_box)
        spatial_local = self.condition_builder.crop(spatial_full, roi_box)
        audio_map = self.audio_detail(audio.float()).to(raw_face.dtype)
        local_size = feat_local.shape[-1]
        audio_map = audio_map[:, :, None, None].expand(
            -1, -1, local_size, local_size
        )
        teeth_map = self.teeth_detail(geometry81[:, 80:81].float()).to(raw_face.dtype)
        teeth_map = teeth_map[:, :, None, None].expand(
            -1, -1, local_size, local_size
        )
        detail_input = torch.cat(
            [
                feat_local,
                prior_local,
                raw_local,
                spatial_local,
                audio_map,
                teeth_map,
            ],
            dim=1,
        )
        detail_residual_local = torch.tanh(self.detail_head(detail_input))
        detail_residual = self.condition_builder._paste(
            detail_residual_local, roi_box
        )
        candidate = (raw_face + self.residual_scale * detail_residual).clamp(0.0, 1.0)

        core, ring, support = self._core_and_ring(
            maps["lip_mask"].to(raw_face.dtype), raw_alpha
        )
        ring_local = self.condition_builder.crop(ring, roi_box)
        raw_alpha_local = self.condition_builder.crop(raw_alpha, roi_box)
        alpha_input = torch.cat(
            [feat_local, spatial_local, ring_local, raw_alpha_local], dim=1
        )
        ring_alpha_local = (
            torch.sigmoid(self.boundary_alpha_head(alpha_input)) * ring_local
        )
        ring_alpha = self.condition_builder._paste(ring_alpha_local, roi_box) * ring
        alpha = (core + ring_alpha).clamp(0.0, 1.0)
        enhanced = raw_face * (1.0 - alpha) + candidate * alpha
        decoded_geometry81 = self.condition_decoder(feat_local.float())
        decoded_geometry81 = torch.cat(
            [decoded_geometry81[:, :80], torch.sigmoid(decoded_geometry81[:, 80:81])],
            dim=1,
        )
        return {
            "enhanced": enhanced.clamp(0.0, 1.0),
            "prior": prior,
            "candidate": candidate,
            "residual": detail_residual,
            "alpha": alpha,
            "core": core,
            "ring": ring,
            "ring_alpha": ring_alpha,
            "support": support,
            "condition_map": condition_map,
            "lip_mask": maps["lip_mask"],
            "inner_mouth_mask": maps["inner_mouth_mask"],
            "audio_embedding": audio,
            "decoded_geometry81": decoded_geometry81,
        }


__all__ = ["ConditionalGFPGANEnhancerV2", "load_gfpgan_prior"]
