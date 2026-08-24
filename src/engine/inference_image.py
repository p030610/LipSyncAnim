import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import sys
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from pathlib import Path

# ==============================================================================
# PATH CONFIGURATION
# ==============================================================================
CURRENT_FILE = Path(__file__).resolve()
ROOT_DIR = CURRENT_FILE.parent.parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# 从你的模型结构中导入
from src.models.Image_decoder import LipAE768_DecoderOnly

# ==============================================================================
# MODEL DEFINITIONS
# ==============================================================================

class AudioProjector(nn.Module):
    """
    修正后的音频投影器：移除了 Dropout 层以确保索引 (net.3) 与 v1.pth 权重完全匹配。
    """
    def __init__(self, dim=768):
        super(AudioProjector, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 1024),      # net.0
            nn.BatchNorm1d(1024),      # net.1
            nn.ReLU(),                 # net.2
            # --- 注意：这里不能有 Dropout 或 Identity，否则 Linear 会变成 net.4 ---
            nn.Linear(1024, dim)       # net.3
        )

    def forward(self, x):
        # 增加鲁棒性：处理可能存在的 batch 或 channel 维度
        if x.dim() == 3:
            x = x.squeeze(1)
        return self.net(x)

# ==============================================================================
# INFERENCE LOGIC
# ==============================================================================

def run_inference_images(npy_path, projector_ckpt, decoder_ckpt, output_root, target_fps=30):
    """
    将音频 .npy 特征转换为重建的图像序列。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 1. 目录准备 ---
    base_name = os.path.splitext(os.path.basename(npy_path))[0]
    save_dir = os.path.join(output_root, base_name)
    os.makedirs(save_dir, exist_ok=True)

    # --- 2. 加载 Audio Projector ---
    projector = AudioProjector(dim=768).to(device)
    if os.path.exists(projector_ckpt):
        try:
            p_state = torch.load(projector_ckpt, map_location=device)
            # 兼容处理不同的保存格式
            state_dict = p_state.get("model_state_dict", p_state)
            projector.load_state_dict(state_dict)
            projector.eval()
            print(f"[Success] Audio Projector loaded: {os.path.basename(projector_ckpt)}")
        except RuntimeError as e:
            print(f"[Error] AudioProjector 权重加载失败，请检查结构: {e}")
            return
    else:
        raise FileNotFoundError(f"Projector weights not found: {projector_ckpt}")

    # --- 3. 加载 Image Decoder ---
    decoder = LipAE768_DecoderOnly().to(device)
    if os.path.exists(decoder_ckpt):
        d_state = torch.load(decoder_ckpt, map_location=device)
        # 适配 AE 训练的 state_dict 格式
        decoder.load_state_dict(d_state.get("state_dict", d_state), strict=False)
        decoder.eval()
        print(f"[Success] Image Decoder loaded: {os.path.basename(decoder_ckpt)}")
    else:
        raise FileNotFoundError(f"Decoder weights not found: {decoder_ckpt}")

    # --- 4. 音频特征处理 ---
    audio_feat = np.load(npy_path)
    audio_tensor = torch.from_numpy(audio_feat).float().to(device) 
    
    # 时间轴重采样: 50 FPS (原始) -> 30 FPS (目标)
    T_orig = audio_tensor.shape[0]
    T_target = int(T_orig * target_fps / 50) 
    
    # 使用线性插值进行对齐 [T, 768] -> [1, 768, T]
    audio_tensor = audio_tensor.t().unsqueeze(0) 
    aligned_feat = F.interpolate(
        audio_tensor, 
        size=T_target, 
        mode='linear', 
        align_corners=False
    ).squeeze(0).t() # 回到 [T_target, 768]

    # --- 5. 图像生成循环 ---
    print(f"Generating image sequence... Total frames: {T_target}")
    # 假设 Decoder 输出经过了 Normalize(0.5, 0.5) 或 Sigmoid
    # 如果输出是 [-1, 1]，请先将其映射到 [0, 1]
    to_pil = transforms.ToPILImage()

    with torch.no_grad():
        for i in tqdm(range(T_target)):
            z_audio = aligned_feat[i:i+1] # [1, 768]
            
            # Step 1: 将音频潜变量转换为图像风格潜变量
            z_image_style = projector(z_audio)
            
            # Step 2: 解码为图像
            recon_tensor = decoder(z_image_style).squeeze(0).cpu() 
            
            # 像素限制与保存 (假设输出范围接近 0-1)
            recon_tensor = torch.clamp(recon_tensor, 0, 1)
            img = to_pil(recon_tensor)
            img.save(os.path.join(save_dir, f"{i:04d}.png"))

    print(f"--- Task Complete ---")
    print(f"Images saved to: {save_dir}")

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    # 配置你的路径
    NPY_INPUT = ROOT_DIR / "data" / "processed" / "features" / "P3_16khz" / "P3_4_c.npy"
    PROJECTOR_CKPT = ROOT_DIR / "checkpoints" / "early_embedding" / "v1.pth" 
    DECODER_CKPT = ROOT_DIR / "checkpoints" / "early_Image" / "1e-4_64bs.pt" 
    OUT_ROOT = ROOT_DIR / "inference_results"

    run_inference_images(
        npy_path=str(NPY_INPUT), 
        projector_ckpt=str(PROJECTOR_CKPT), 
        decoder_ckpt=str(DECODER_CKPT), 
        output_root=str(OUT_ROOT)
    )