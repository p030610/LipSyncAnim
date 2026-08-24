from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from pose_aware_roi_generator.audio_conditioning import parse_audio_contexts
from pose_aware_roi_generator.rasterizer import GeometryRasterizer
from stage1_0319.models.audio_encoder import AudioContextEncoder


def _import_gfpgan(vendor_root: str | Path):
    from lipsync_postprocess.torchvision_compat import install_torchvision_compat

    install_torchvision_compat()
    root = str(Path(vendor_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean

    return GFPGANv1Clean


class GlobalFiLM(nn.Module):
    """Near-identity global modulation for one GFPGAN U-Net level."""

    def __init__(self, condition_dim: int, channels: int, scale: float) -> None:
        super().__init__()
        self.scale = float(scale)
        self.affine = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, channels * 2),
        )
        nn.init.zeros_(self.affine[-1].weight)
        nn.init.zeros_(self.affine[-1].bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.affine(condition).chunk(2, dim=1)
        gamma = torch.tanh(gamma)[:, :, None, None]
        beta = torch.tanh(beta)[:, :, None, None]
        return x * (1.0 + self.scale * gamma) + self.scale * beta


class FullFaceConditionMap(nn.Module):
    """Rasterize ROI-space projection63 and place it in a 512 face crop."""

    def __init__(self, face_size: int, roi_size: int = 192) -> None:
        super().__init__()
        self.face_size = int(face_size)
        coordinates = torch.arange(self.face_size, dtype=torch.float32) + 0.5
        grid_y, grid_x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.register_buffer("face_grid_x", grid_x[None], persistent=False)
        self.register_buffer("face_grid_y", grid_y[None], persistent=False)
        self.rasterizer = GeometryRasterizer(
            image_size=roi_size,
            sigma=2.4,
            geometry_scale=0.6667,
            use_mouth_topology=True,
            include_lip_mask_condition=True,
        )

    def _paste(
        self,
        roi_tensor: torch.Tensor,
        roi_box: torch.Tensor,
    ) -> torch.Tensor:
        boxes = roi_box.to(device=roi_tensor.device, dtype=roi_tensor.dtype)
        x = boxes[:, 0:1, None].clamp(0, self.face_size - 1)
        y = boxes[:, 1:2, None].clamp(0, self.face_size - 1)
        width = boxes[:, 2:3, None].clamp_min(1.0)
        height = boxes[:, 3:4, None].clamp_min(1.0)
        width = torch.minimum(width, self.face_size - x)
        height = torch.minimum(height, self.face_size - y)

        grid_x = self.face_grid_x.to(dtype=roi_tensor.dtype)
        grid_y = self.face_grid_y.to(dtype=roi_tensor.dtype)
        normalized_x = 2.0 * (grid_x - x) / width - 1.0
        normalized_y = 2.0 * (grid_y - y) / height - 1.0
        grid = torch.stack((normalized_x, normalized_y), dim=-1)
        pasted = F.grid_sample(
            roi_tensor,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        inside = (
            (grid_x >= x)
            & (grid_x < x + width)
            & (grid_y >= y)
            & (grid_y < y + height)
        )
        return pasted * inside[:, None].to(dtype=roi_tensor.dtype)

    def crop(self, image: torch.Tensor, roi_box: torch.Tensor) -> torch.Tensor:
        """Differentiably normalize variable mouth boxes to rasterizer size."""
        size = self.rasterizer.image_size
        image_height, image_width = image.shape[-2:]
        boxes = roi_box.to(device=image.device, dtype=image.dtype)
        x = boxes[:, 0:1, None].clamp(0, image_width - 1)
        y = boxes[:, 1:2, None].clamp(0, image_height - 1)
        width = torch.minimum(boxes[:, 2:3, None].clamp_min(1.0), image_width - x)
        height = torch.minimum(boxes[:, 3:4, None].clamp_min(1.0), image_height - y)
        coordinates = torch.arange(size, device=image.device, dtype=image.dtype) + 0.5
        relative_x = coordinates[None, None, :] * width / size
        relative_y = coordinates[None, :, None] * height / size
        relative_x = torch.maximum(
            torch.minimum(relative_x, width - 0.5), relative_x.new_tensor(0.5)
        )
        relative_y = torch.maximum(
            torch.minimum(relative_y, height - 0.5), relative_y.new_tensor(0.5)
        )
        grid_x = (2.0 * (x + relative_x) / image_width - 1.0).expand(
            -1, size, -1
        )
        grid_y = (2.0 * (y + relative_y) / image_height - 1.0).expand(
            -1, -1, size
        )
        return F.grid_sample(
            image,
            torch.stack((grid_x, grid_y), dim=-1),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )

    def forward(
        self,
        geometry81: torch.Tensor,
        pose6: torch.Tensor,
        projection63: torch.Tensor,
        roi_box: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        raster = self.rasterizer(
            geometry81.float(),
            pose6.float(),
            mouth_projection63=projection63.float(),
        )
        return {
            "condition": self._paste(raster["condition"], roi_box),
            "lip_mask": self._paste(raster["lip_mask"], roi_box),
            "inner_mouth_mask": self._paste(
                raster["inner_mouth_mask"], roi_box
            ),
        }


class ConditionalGFPGANEnhancer(nn.Module):
    """GFPGAN prior with geometry maps and audio/teeth feature modulation.

    The StyleGAN2 prior proposes mouth detail. A support-gated residual head
    limits all changes to the projected mouth/perioral region.
    """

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
        residual_scale: float = 0.20,
        support_dilate: int = 9,
    ) -> None:
        super().__init__()
        if face_size != 512:
            raise ValueError("The GFPGANv1.3 prior requires a 512 face crop")
        GFPGANv1Clean = _import_gfpgan(vendor_root)
        self.face_size = int(face_size)
        self.residual_scale = float(residual_scale)
        self.support_dilate = max(0, int(support_dilate))
        self.backbone = GFPGANv1Clean(
            out_size=face_size,
            num_style_feat=512,
            channel_multiplier=2,
            decoder_load_path=None,
            fix_decoder=False,
            num_mlp=8,
            input_is_latent=True,
            different_w=True,
            narrow=1,
            sft_half=True,
        )
        self.condition_builder = FullFaceConditionMap(face_size, roi_size)
        condition_map_channels = self.condition_builder.rasterizer.condition_channels
        self.spatial_stem = nn.Sequential(
            nn.Conv2d(condition_map_channels, condition_channels, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(condition_channels, condition_channels, 3, 1, 1),
            nn.SiLU(inplace=True),
        )

        contexts = parse_audio_contexts(audio_contexts)
        self.audio_encoder = AudioContextEncoder(
            feature_dim=audio_feature_dim,
            hidden_dim=audio_hidden_dim,
            dropout=0.1,
            multi_window_fusion="learned_gate",
            num_window_branches=len(contexts),
            fusion_hidden_dim=audio_hidden_dim,
        )
        self.geometry_audio = nn.Sequential(
            nn.LayerNorm(81 + audio_hidden_dim),
            nn.Linear(81 + audio_hidden_dim, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 256),
            nn.SiLU(inplace=True),
        )

        level_channels = [
            block.conv2.out_channels for block in self.backbone.conv_body_up
        ]
        self.spatial_adapters = nn.ModuleList()
        self.global_films = nn.ModuleList()
        for channels in level_channels:
            adapter = nn.Conv2d(condition_channels, channels, 1)
            nn.init.zeros_(adapter.weight)
            nn.init.zeros_(adapter.bias)
            self.spatial_adapters.append(adapter)
            self.global_films.append(GlobalFiLM(256, channels, film_scale))

        last_channels = level_channels[-1]
        self.residual_head = nn.Sequential(
            nn.Conv2d(last_channels + 6, 64, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 32, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, 3, 1, 1),
        )
        self.alpha_head = nn.Sequential(
            nn.Conv2d(last_channels + 2, 32, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 3, 1, 1),
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        nn.init.zeros_(self.alpha_head[-1].weight)
        nn.init.constant_(self.alpha_head[-1].bias, -2.0)

    def set_train_stage(self, stage: str) -> None:
        """Configure the staged fine-tuning policy."""
        if stage not in {"adapters", "sft", "decoder_high"}:
            raise ValueError(f"Unknown train stage: {stage}")
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        if stage in {"sft", "decoder_high"}:
            for module in (
                self.backbone.conv_body_up,
                self.backbone.condition_scale,
                self.backbone.condition_shift,
                self.backbone.toRGB,
            ):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        if stage == "decoder_high":
            # Only the final two StyleGAN resolutions are allowed to adapt.
            for module in list(self.backbone.stylegan_decoder.style_convs)[-4:]:
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
            for module in list(self.backbone.stylegan_decoder.to_rgbs)[-2:]:
                for parameter in module.parameters():
                    parameter.requires_grad_(True)

    def _support_mask(
        self,
        lip_mask: torch.Tensor,
        raw_alpha: torch.Tensor,
    ) -> torch.Tensor:
        core = lip_mask
        if self.support_dilate > 0:
            radius = self.support_dilate
            core = F.max_pool2d(
                core,
                kernel_size=radius * 2 + 1,
                stride=1,
                padding=radius,
            )
        core = core.clamp(0.0, 1.0)
        # V8 replace_alpha contains an opaque rectangular hole. It is useful as
        # a weak seam-correction ring, but must not grant full replacement
        # authority outside the geometry-defined perioral core.
        ring = raw_alpha.clamp(0.0, 1.0) * (1.0 - core)
        support = core + 0.35 * ring
        support = F.avg_pool2d(support, 7, stride=1, padding=3)
        return support.clamp(0.0, 1.0)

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
        maps = self.condition_builder(
            geometry81, pose6, projection63, roi_box
        )
        spatial = self.spatial_stem(maps["condition"].to(raw_face.dtype))
        audio = self.audio_encoder(audio_window)
        global_condition = self.geometry_audio(
            torch.cat([geometry81.float(), audio.float()], dim=1)
        ).to(raw_face.dtype)

        # GFPGAN expects [-1, 1]. Keep a copy in [0, 1] for residual blending.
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
                spatial,
                size=feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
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
            # Fixed StyleGAN noise avoids frame-to-frame texture flicker.
            randomize_noise=False,
        )
        prior = ((prior + 1.0) * 0.5).clamp(0.0, 1.0)
        support = self._support_mask(
            maps["lip_mask"].to(raw_face.dtype), raw_alpha
        )
        residual_input = torch.cat([feat, prior, raw_face], dim=1)
        residual = torch.tanh(self.residual_head(residual_input))
        candidate = (prior + self.residual_scale * residual).clamp(0.0, 1.0)
        alpha_input = torch.cat([feat, support, raw_alpha], dim=1)
        learned_alpha = torch.sigmoid(self.alpha_head(alpha_input)) * support
        enhanced = raw_face * (1.0 - learned_alpha) + candidate * learned_alpha
        return {
            "enhanced": enhanced.clamp(0.0, 1.0),
            "prior": prior,
            "candidate": candidate,
            "residual": residual,
            "alpha": learned_alpha,
            "support": support,
            "condition_map": maps["condition"],
            "lip_mask": maps["lip_mask"],
            "inner_mouth_mask": maps["inner_mouth_mask"],
            "audio_embedding": audio,
        }


def load_gfpgan_prior(
    model: ConditionalGFPGANEnhancer,
    checkpoint: str | Path,
) -> None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("params_ema", payload.get("params", payload))
    model.backbone.load_state_dict(state, strict=True)
