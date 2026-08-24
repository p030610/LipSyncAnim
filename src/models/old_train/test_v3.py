import os
import re
import sys
import random
import torch
import torch.nn as nn
import subprocess
from torchvision import transforms, models, utils
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

# ============================================================================
# 1. 路径与参数配置 (集成你的 raw/audio 结构)
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        
        # 数据根目录
        self.masked_landmark_root = self.root_dir / "data/processed/masked_landmark"
        self.aud_feat_root = self.root_dir / "data/processed/features"
        self.raw_aud_root = self.root_dir / "data/raw/audio" # 👈 原声 .wav 根目录
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"
        
        # 权重加载
        self.best_ckpt = self.root_dir / "checkpoints/stage2_fusion_v3/stage2_best.pth"
        
        # 输出配置
        self.temp_video = Path("temp_silent.mp4")
        self.final_video = Path("final_talking_head.mp4")
        self.fps = 25

# ============================================================================
# 2. U-Net 模型定义 (保持与训练一致)
# ============================================================================
class Stage2SynthesisModel(nn.Module):
    def __init__(self, latent_dim=768):
        super().__init__()
        res = models.resnet18(weights=None)
        self.enc_conv1 = nn.Sequential(res.conv1, res.bn1, res.relu) 
        self.enc_layer1 = res.layer1 
        self.enc_layer2 = res.layer2 
        self.enc_layer3 = res.layer3 
        self.enc_layer4 = res.layer4 
        self.avgpool = res.avgpool
        self.fc_enc = nn.Linear(512, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, 512 * 6 * 6) 
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1) 
        self.up2 = nn.ConvTranspose2d(512, 128, kernel_size=4, stride=2, padding=1) 
        self.up3 = nn.ConvTranspose2d(256, 64, kernel_size=4, stride=2, padding=1)  
        self.final_up = nn.ConvTranspose2d(128, 32, kernel_size=4, stride=2, padding=1) 
        self.final_conv = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, masked_img, audio_emb):
        x0 = self.enc_conv1(masked_img); x1 = self.enc_layer1(x0)
        x2 = self.enc_layer2(x1); x3 = self.enc_layer3(x2); x4 = self.enc_layer4(x3)
        z_v = self.fc_enc(self.avgpool(x4).view(x4.size(0), -1))
        z_fused = z_v + audio_emb
        d1 = self.dec_fc(z_fused).view(-1, 512, 6, 6)
        d2 = self.up1(d1)
        d3 = self.up2(torch.cat([d2, x3], dim=1))
        d4 = self.up3(torch.cat([d3, x2], dim=1))
        d5 = self.final_up(torch.cat([d4, x1], dim=1))
        return self.final_conv(d5)

# ============================================================================
# 3. 推理逻辑
# ============================================================================
def main():
    cfg = Config()
    
    # 1. 匹配数据对
    print(f"📖 正在通过字典随机匹配样本...")
    label_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
    audio_feat_map = {f.stem.lower(): f for f in cfg.aud_feat_root.rglob("*.npy")}
    
    valid_items = []
    keys = list(label_dict.keys())
    random.shuffle(keys)

    for file_key in keys:
        v_match = re.search(r'P(\d+_\d+)', file_key)
        f_match = re.search(r'f(\d+)', file_key)
        if not v_match or not f_match: continue
        
        video_id = f"P{v_match.group(1)}" # 示例: P8_136
        subject_id = video_id.split('_')[0] # 示例: P8
        
        # 推导各个文件路径
        m_path = cfg.masked_landmark_root / video_id / "masked" / f"crop_f{f_match.group(1)}_p1_mask.jpg"
        feat_path = audio_feat_map.get(video_id.lower()) or audio_feat_map.get(f"{video_id.lower()}_c")
        
        # 🌟 缝合核心：原始 .wav 路径推导
        raw_wav_path = cfg.raw_aud_root / f"{subject_id}_16khz" / f"{video_id}.wav"
        
        if m_path.exists() and feat_path and raw_wav_path.exists():
            valid_items.append({"m": m_path, "feat": feat_path, "wav": raw_wav_path, "vid": video_id})
            if len(valid_items) > 5: break # 找到几个备选就够了

    if not valid_items:
        print("❌ 路径对齐失败，请检查 raw/audio 的 Px_16khz 结构")
        return

    chosen = random.choice(valid_items)
    print(f"🎯 抽中幸运儿: {chosen['vid']} | 🎵 音轨: {chosen['wav'].name}")

    # 2. 模型加载
    from src.models.Mapping_network_new import AudioProjector
    model = Stage2SynthesisModel(768).to(cfg.device)
    aud_proj = AudioProjector(768).to(cfg.device)
    ckpt = torch.load(cfg.best_ckpt, map_location=cfg.device)
    model.load_state_dict(ckpt['model']); aud_proj.load_state_dict(ckpt['aud_proj'])
    model.eval(); aud_proj.eval()

    # 3. 渲染静默视频
    transform = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])
    img_m = transform(Image.open(chosen['m']).convert("RGB")).unsqueeze(0).to(cfg.device)
    feats = np.load(chosen['feat']).astype(np.float32)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_v = cv2.VideoWriter(str(cfg.temp_video), fourcc, cfg.fps, (96, 96))

    with torch.no_grad():
        for i in tqdm(range(len(feats)), desc="渲染连续帧"):
            z_a = aud_proj(torch.from_numpy(feats[i]).unsqueeze(0).to(cfg.device))
            pred = (model(img_m, z_a).squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            out_v.write(cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))
    out_v.release()

    # 4. 🌟 FFmpeg 缝合：将无声视频与原音轨对齐
    print(f"🎬 正在使用 FFmpeg 缝合音轨...")
    cmd = [
        'ffmpeg', '-y',
        '-i', str(cfg.temp_video),
        '-i', str(chosen['wav']),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-strict', 'experimental',
        '-map', '0:v:0', '-map', '1:a:0',
        '-shortest', # 确保长度对齐
        str(cfg.final_video)
    ]
    
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        print(f"✅ 生成成功！带音轨视频已存至: {cfg.final_video.resolve()}")
        if cfg.temp_video.exists(): cfg.temp_video.unlink() # 删除临时文件
    except Exception as e:
        print(f"❌ FFmpeg 缝合失败，请确保系统已安装 ffmpeg: {e}")

if __name__ == "__main__":
    main()