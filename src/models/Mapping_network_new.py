import torch
import torch.nn as nn
from torchvision import models

# ============================================================================
# 1. 视觉编码器 (Encoder-Only 版)
# ============================================================================
class LipAE(nn.Module):
    """
    专门为对比学习优化的版本。
    去掉了 Decoder 的前向计算，显著降低 GPU 显存占用和计算延迟。
    """
    def __init__(self, latent_dim=768):
        super().__init__()
        # Encoder: 使用 ResNet18 作为骨干网络
        res = models.resnet18(weights=None)
        # 将最后的全连接层修改为输出指定的 latent_dim (768)
        res.fc = nn.Linear(512, latent_dim)
        self.encoder = res

        # 虽然保留了参数定义，但在 forward 中不会被调用。
        # 这样做是为了保持类的结构完整性，且不影响计算开销。
        self.decoder_hidden = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.Unflatten(1, (512, 1, 1)),
            nn.ConvTranspose2d(512, 256, kernel_size=4),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=3, padding=1, output_padding=1),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        仅执行 Encoder 路径。
        返回 (特征, None) 以保持与原有训练脚本的解构赋值兼容。
        """
        # 提取视觉特征 [Batch, 768]
        z_v = self.encoder(x)
        
        # 核心改动：直接返回 None，彻底切断 Decoder 的计算图
        # 这样 GPU 不会分配显存给反卷积层的中间特征图
        recon_img = None 
        
        return z_v, recon_img

# ============================================================================
# 2. 音频投影器 (维持原样)
# ============================================================================
class AudioProjector(nn.Module):
    """
    将音频特征对齐到视觉特征空间的投影层。
    """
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