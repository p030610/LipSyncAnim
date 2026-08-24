import os
import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import models
from tqdm import tqdm

# ==============================================================================
# 1. 路径自动对齐
# ==============================================================================
ROOT_DIR = Path.cwd()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# ==============================================================================
# 2. 核心模型定义 (精确匹配 17 层结构 + 尺寸修正)
# ==============================================================================
class AudioProjector(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
            nn.Linear(1024, dim)
        )
    def forward(self, x):
        if x.dim() == 1: x = x.unsqueeze(0)
        return self.net(x)

class LipAE(nn.Module):
    def __init__(self, latent_dim=768):
        super().__init__()
        res = models.resnet18(weights=None)
        res.fc = nn.Linear(512, latent_dim)
        self.encoder = res
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),               # 0
            nn.ReLU(),                                # 1
            nn.ConvTranspose2d(512, 256, 4, 1, 0),    # 2 -> 4x4
            nn.BatchNorm2d(256),                      # 3
            nn.ReLU(),                                # 4
            nn.ConvTranspose2d(256, 128, 4, 2, 1),    # 5 -> 8x8
            nn.BatchNorm2d(128),                      # 6
            nn.ReLU(),                                # 7
            nn.ConvTranspose2d(128, 64, 4, 2, 1),     # 8 -> 16x16
            nn.BatchNorm2d(64),                       # 9
            nn.ReLU(),                                # 10
            nn.ConvTranspose2d(64, 32, 4, 2, 1),      # 11 -> 32x32
            nn.BatchNorm2d(32),                       # 12
            nn.ReLU(),                                # 13
            # --- 尺寸修正点：添加 output_padding=1，使 95x95 变为 96x96 ---
            nn.ConvTranspose2d(32, 16, 4, 3, 1, output_padding=1), # 14 -> 96x96
            nn.Conv2d(16, 3, kernel_size=3, padding=1),# 15
            nn.Sigmoid()                              # 16
        )

    def decode(self, z):
        x = self.decoder[0](z)
        x = self.decoder[1](x)
        x = x.view(-1, 512, 1, 1)
        for i in range(2, len(self.decoder)):
            x = self.decoder[i](x)
        return x

# ==============================================================================
# 3. 推理主函数 (FPS 精准对齐 + 0000 起始命名)
# ==============================================================================
def run_collab_inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 路径配置
    JOINT_CKPT = ROOT_DIR / "checkpoints" / "collab_v3" /"best_model.pth"
    AUDIO_DIR = ROOT_DIR / "data" / "processed" / "features"
    GT_IMG_DIR = ROOT_DIR / "data" / "processed" / "Image"
    OUT_DIR = ROOT_DIR / "inference_results" 
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 加载模型
    aud_projector = AudioProjector(dim=768).to(device)
    vis_model = LipAE(latent_dim=768).to(device)

    print(f"--- [Inference Start] ---")
    print(f"Loading: {JOINT_CKPT.name}")
    
    ckpt = torch.load(str(JOINT_CKPT), map_location=device)
    aud_projector.load_state_dict(ckpt['aud'])
    vis_model.load_state_dict(ckpt['vis'])

    aud_projector.eval()
    vis_model.eval()

    # 2. 遍历音频文件
    npy_files = sorted(list(AUDIO_DIR.rglob("*.npy")))
    print(f"Found {len(npy_files)} files. Syncing frames with GT if available...")

    with torch.no_grad():
        for npy_path in tqdm(npy_files):
            if "_mapped" in npy_path.name or "checkpoint" in npy_path.name:
                continue
            
            # A. 文件夹命名：P3_4_c
            target_dir = OUT_DIR / npy_path.stem
            target_dir.mkdir(parents=True, exist_ok=True)

            # B. 帧数对齐逻辑：优先检查 GT 文件夹中的实际图片数
            px_folder = npy_path.stem.split('_')[0] + "_roi"
            gt_px_dir = GT_IMG_DIR / px_folder
            video_key = npy_path.stem.replace("_c", "")
            
            # 搜索对应的 GT 文件以确定准确帧数
            gt_frames = list(gt_px_dir.glob(f"{video_key}*.jpg"))
            if len(gt_frames) > 0:
                num_frames = len(gt_frames)
            else:
                # 兜底方案：按时长换算 (30fps / 50Hz = 0.6)
                num_frames = int(len(np.load(npy_path)) * 0.6)

            raw_audio = np.load(npy_path).astype(np.float32)
            
            for f_idx in range(num_frames):
                # C. FPS 精准步长 (50/30)
                pos = f_idx * (50.0 / 30.0)
                
                # 边界保护
                if pos >= len(raw_audio): break
                
                idx_low = int(np.floor(pos))
                idx_high = min(idx_low + 1, len(raw_audio) - 1)
                alpha = pos - idx_low
                
                # 插值获取特征
                a_vec = (1 - alpha) * raw_audio[idx_low] + alpha * raw_audio[idx_high]
                a_tensor = torch.from_numpy(a_vec).to(device).float().unsqueeze(0)
                
                # 生成图片
                z_shared = aud_projector(a_tensor)
                recon_img = vis_model.decode(z_shared) 
                
                img_np = recon_img.squeeze().cpu().permute(1, 2, 0).numpy()
                img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
                
                # D. 纯数字命名，从 0000 开始
                save_name = f"{f_idx:04d}.png" 
                Image.fromarray(img_np).save(target_dir / save_name)

    print(f"\n--- [Done] Results saved to {OUT_DIR} ---")

if __name__ == "__main__":
    run_collab_inference()