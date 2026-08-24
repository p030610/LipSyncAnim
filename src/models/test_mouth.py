import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from torchvision import models, transforms
import cv2
from tqdm import tqdm
import sys
import random
import subprocess
import re

# ============================================================================
# 1. 模型架构 (必须与 v4 训练脚本 100% 一致)
# ============================================================================
class Stage2SynthesisModel(nn.Module):
    def __init__(self, latent_dim=768):
        super().__init__()
        res = models.resnet18(weights=None)
        self.enc_conv1 = nn.Sequential(res.conv1, res.bn1, res.relu)
        self.enc_l1, self.enc_l2, self.enc_l3, self.enc_l4 = res.layer1, res.layer2, res.layer3, res.layer4
        self.fc_enc = nn.Linear(512, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, 512 * 6 * 6)
        self.up1 = nn.ConvTranspose2d(512, 256, 4, 2, 1) 
        self.up2 = nn.ConvTranspose2d(512, 128, 4, 2, 1) 
        self.up3 = nn.ConvTranspose2d(256, 64, 4, 2, 1)  
        self.up4 = nn.ConvTranspose2d(128, 32, 4, 2, 1)  
        
        self.film = nn.Linear(latent_dim, 32 * 2) 

        self.bg_feat_layer = nn.Sequential(nn.Conv2d(32, 16, 3, 1, 1), nn.ReLU())
        self.bg_out = nn.Sequential(nn.Conv2d(16, 3, 3, 1, 1), nn.Sigmoid())
        
        self.mouth_feat_layer = nn.Sequential(nn.Conv2d(32, 16, 3, 1, 1), nn.ReLU())
        self.mouth_out = nn.Sequential(nn.Conv2d(16, 3, 3, 1, 1), nn.Sigmoid())
        
        self.full_fusion = nn.Sequential(
            nn.Conv2d(32, 16, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(16, 3, 3, 1, 1), nn.Sigmoid()
        )

    def forward(self, masked_img, audio_emb):
        x0 = self.enc_conv1(masked_img); x1 = self.enc_l1(x0); x2 = self.enc_l2(x1)
        x3 = self.enc_l3(x2); x4 = self.enc_l4(x3)
        z_v = self.fc_enc(F.adaptive_avg_pool2d(x4, (1,1)).view(x4.size(0), -1))
        d = self.dec_fc(z_v).view(-1, 512, 6, 6)
        d = self.up1(d); d = self.up2(torch.cat([d, x3], dim=1))
        d = self.up3(torch.cat([d, x2], dim=1))
        d_feat = self.up4(torch.cat([d, x1], dim=1)) 
        
        gb = self.film(audio_emb)
        gamma, beta = gb.chunk(2, dim=1)
        d_feat_m = d_feat * (1 + gamma.view(-1, 32, 1, 1)) + beta.view(-1, 32, 1, 1)
        return self.mouth_out(self.mouth_feat_layer(d_feat_m))

# ============================================================================
# 2. 推理主程序
# ============================================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root_dir = Path("/home/ser/Wav2vec2.0")
    ckpt_path = root_dir / "checkpoints/stage2_fusion_v3/stage2_best.pth"
    aud_feat_dir = root_dir / "data/processed/features"
    raw_wav_root = root_dir / "data/raw/audio"
    
    feat_paths = list(aud_feat_dir.rglob("*.npy"))
    if not feat_paths: return print("❌ 没找到特征文件")
    
    # 路径匹配
    random.shuffle(feat_paths)
    chosen_feat_path, chosen_wav_path = None, None
    for f_path in feat_paths:
        v_id = f_path.stem.replace("_c", "")
        s_id = v_id.split('_')[0]
        wav_p = raw_wav_root / f"{s_id}_16khz" / f"{v_id}.wav"
        if wav_p.exists():
            chosen_feat_path, chosen_wav_path = f_path, wav_p
            break

    if not chosen_feat_path: return print("❌ 匹配音轨失败")
    print(f"🎯 音频: {chosen_feat_path.name} | 🎵 音轨: {chosen_wav_path.name}")

    if str(root_dir) not in sys.path: sys.path.insert(0, str(root_dir))
    from src.models.Mapping_network_new import AudioProjector
    
    model = Stage2SynthesisModel(768).to(device)
    aud_proj = AudioProjector(768).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model']); aud_proj.load_state_dict(ckpt['aud_proj'])
    model.eval(); aud_proj.eval()

    feats = np.load(chosen_feat_path).astype(np.float32)
    black_input = torch.zeros(1, 3, 96, 96).to(device)
    temp_v, final_v = "temp_mouth.mp4", "audio_feeling_roi_with_sound.mp4"
    
    out_video = cv2.VideoWriter(temp_v, cv2.VideoWriter_fourcc(*'mp4v'), 25, (96, 96))

    with torch.no_grad():
        for i in tqdm(range(len(feats)), desc="Rendering ROI"):
            z_a = aud_proj(torch.from_numpy(feats[i]).unsqueeze(0).to(device))
            p_m = model(black_input, z_a)
            
            # 🌟 修复关键：使用 .detach().cpu().numpy()
            img_np = p_m.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
            
            # 转换格式并保存
            img = (img_np * 255).astype(np.uint8)
            out_video.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    out_video.release()

    # FFmpeg 缝合
    subprocess.run([
        'ffmpeg', '-y', '-i', temp_v, '-i', str(chosen_wav_path),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', final_v
    ], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    
    if Path(temp_v).exists(): Path(temp_v).unlink()
    print(f"✅ 生成完毕: {Path(final_v).resolve()}")

if __name__ == "__main__":
    main()