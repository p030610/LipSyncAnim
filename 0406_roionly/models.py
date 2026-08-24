from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
from torchvision import models

from multimodal_embedding.geometry_roi_models import GeometryRefToLatent


class EncoderResNet18_768(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        backbone = models.resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Linear(512, 768)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))


class Decoder768ToImg(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(768, 256 * 6 * 6)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(z.size(0), 256, 6, 6)
        return self.deconv(x)


class RoiAutoencoder768(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = EncoderResNet18_768()
        self.decoder = Decoder768ToImg()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return z, recon


class Stage2RoiRenderer(nn.Module):
    def __init__(self, geometry_dim: int = 81, latent_dim: int = 768, hidden_dim: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.ae = RoiAutoencoder768()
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


def convert_legacy_lipae_state_dict(state_dict: dict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    converted: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in state_dict.items():
        new_key = key
        if key.startswith("enc.backbone."):
            new_key = "encoder.backbone." + key[len("enc.backbone.") :]
        elif key.startswith("enc.proj."):
            new_key = "encoder.proj." + key[len("enc.proj.") :]
        elif key.startswith("dec.fc."):
            new_key = "decoder.fc." + key[len("dec.fc.") :]
        elif key.startswith("dec.deconv."):
            new_key = "decoder.deconv." + key[len("dec.deconv.") :]
        converted[new_key] = value
    return converted


def load_legacy_ae_checkpoint(model: RoiAutoencoder768, checkpoint_path: str) -> tuple[list[str], list[str]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        state = ckpt["model"]
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected checkpoint format: {type(state)}")
    if any(key.startswith("ae.encoder.") or key.startswith("ae.decoder.") for key in state.keys()):
        converted = OrderedDict()
        for key, value in state.items():
            if key.startswith("ae.encoder."):
                converted[key[len("ae.") :]] = value
            elif key.startswith("ae.decoder."):
                converted[key[len("ae.") :]] = value
    elif any(key.startswith("encoder.") or key.startswith("decoder.") for key in state.keys()):
        converted = OrderedDict((key, value) for key, value in state.items() if key.startswith("encoder.") or key.startswith("decoder."))
    else:
        converted = convert_legacy_lipae_state_dict(state)
    missing, unexpected = model.load_state_dict(converted, strict=False)
    return missing, unexpected
