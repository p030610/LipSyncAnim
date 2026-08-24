import torch
import torch.nn as nn
from torchvision import models


def _legacy_decoder_96(latent_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(latent_dim, 512),
        nn.Unflatten(1, (512, 1, 1)),
        nn.ConvTranspose2d(512, 256, kernel_size=4),                        # 1->4
        nn.BatchNorm2d(256), nn.ReLU(),
        nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),   # 4->8
        nn.BatchNorm2d(128), nn.ReLU(),
        nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),    # 8->16
        nn.BatchNorm2d(64), nn.ReLU(),
        nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),     # 16->32
        nn.BatchNorm2d(32), nn.ReLU(),
        # 핵심 수정: output_padding=1 추가로 32*3-2+4-1+1 = 96 크기 보장
        nn.ConvTranspose2d(32, 16, kernel_size=4, stride=3, padding=1, output_padding=1), # 32->96
        nn.Conv2d(16, 3, kernel_size=3, padding=1),
        nn.Sigmoid()
    )


def _power2_decoder(latent_dim: int, start_size: int, output_size: int) -> nn.Sequential:
    if output_size % start_size != 0:
        raise ValueError(f"output_size={output_size} must be divisible by start_size={start_size}")
    upsample_steps = 0
    size = start_size
    while size < output_size:
        size *= 2
        upsample_steps += 1
    if size != output_size:
        raise ValueError(f"output_size={output_size} must be reachable by stride-2 upsampling from {start_size}")

    channels = [512, 256, 128, 64, 32, 16, 16]
    layers: list[nn.Module] = [
        nn.Linear(latent_dim, 512 * start_size * start_size),
        nn.Unflatten(1, (512, start_size, start_size)),
    ]
    in_ch = 512
    for step in range(upsample_steps):
        out_ch = channels[min(step + 1, len(channels) - 1)]
        layers.extend(
            [
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
            ]
        )
        in_ch = out_ch
    layers.extend([nn.Conv2d(in_ch, 3, kernel_size=3, padding=1), nn.Sigmoid()])
    return nn.Sequential(*layers)


# 1. 시각 분기: Encoder 포함. 기본 96x96은 기존 checkpoint와 호환되도록 유지한다.
class LipAE(nn.Module):
    def __init__(self, latent_dim=768, output_size=96):
        super().__init__()
        self.output_size = int(output_size)
        # Encoder: ResNet18을 사용하여 특징 추출
        res = models.resnet18(weights=None)
        res.fc = nn.Linear(512, latent_dim)
        self.encoder = res

        if self.output_size == 96:
            self.decoder = _legacy_decoder_96(latent_dim)
        elif self.output_size == 128:
            self.decoder = _power2_decoder(latent_dim, start_size=4, output_size=128)
        elif self.output_size == 192:
            self.decoder = _power2_decoder(latent_dim, start_size=6, output_size=192)
        elif self.output_size == 256:
            self.decoder = _power2_decoder(latent_dim, start_size=4, output_size=256)
        else:
            raise ValueError(f"Unsupported LipAE output_size={output_size}. Supported: 96, 128, 192, 256")

    def forward(self, x):
        z_v = self.encoder(x)
        recon_img = self.decoder(z_v)
        return z_v, recon_img

# 2. 오디오 분기: 소규모 미세 조정을 위한 프로젝터
class AudioProjector(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, dim)
        )
    def forward(self, x):
        return self.net(x)
