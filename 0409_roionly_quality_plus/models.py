from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from multimodal_embedding.geometry_roi_models import GeometryRefToLatent


class EncoderResNet18(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        backbone = models.resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Linear(512, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))


class DecoderToImg(nn.Module):
    def __init__(self, latent_dim: int, output_size: int) -> None:
        super().__init__()
        self.output_size = int(output_size)
        self.fc = nn.Linear(latent_dim, 256 * 6 * 6)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(16, 3, 4, 2, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(z.size(0), 256, 6, 6)
        x = self.deconv[:-1](x)
        x = self.deconv[-1](x)
        x = F.interpolate(x, size=(self.output_size, self.output_size), mode="bilinear", align_corners=False)
        return torch.sigmoid(x)


class RoiAutoencoder(nn.Module):
    def __init__(self, latent_dim: int, output_size: int) -> None:
        super().__init__()
        self.encoder = EncoderResNet18(latent_dim)
        self.decoder = DecoderToImg(latent_dim, output_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return z, recon


class Stage2RoiRenderer(nn.Module):
    def __init__(
        self,
        geometry_dim: int = 81,
        latent_dim: int = 768,
        hidden_dim: int = 1024,
        dropout: float = 0.1,
        image_size: int = 144,
    ) -> None:
        super().__init__()
        self.ae = RoiAutoencoder(latent_dim, image_size)
        self.fuser = GeometryRefToLatent(
            geometry_dim=geometry_dim,
            pose_dim=0,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def encode_reference(self, ref_img: torch.Tensor) -> torch.Tensor:
        return self.ae.encoder(ref_img)

    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        return self.ae.decoder(z)

    def forward(self, ref_img: torch.Tensor, geometry: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_ref = self.encode_reference(ref_img)
        z_pred, z_geo = self.fuser(z_ref, geometry)
        recon = self.decode_latent(z_pred)
        return recon, z_geo
