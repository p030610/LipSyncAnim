import os
import re
import sys
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import subprocess
from torchvision import transforms, models, utils
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

# ============================================================================
# 1. 路径与配置 (对齐 v4 训练结构)
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        
        # 数据根目录
        self.masked_landmark_root = self.root_dir / "data/processed/masked_landmark"
        self.aud_feat_root = self.root_dir / "data/processed/features"
        self.raw_aud_root = self.root_dir / "data/raw/audio"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"
        
        # 🌟 指向 v4 训练出的 Best 权重
        self.best_ckpt = self.root_dir / "checkpoints/stage2_fusion_v3/stage2_best.pth"
        
        # 输出配置
        self.temp_video = Path("temp_silent.mp4")
        self.final_video = Path("final_talking_head_v4.mp4")
        self.fps = 25

# ============================================================================
# 2. 🌟 适配 v4 的解耦缝合模型结构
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

        # 背景分支 (推理时需要其特征)
        self.bg_feat_layer = nn.Sequential(nn.Conv2d(32, 16, 3, 1, 1), nn.ReLU())
        self.bg_out = nn.Sequential(nn.Conv2d(16, 3, 3, 1, 1), nn.Sigmoid())
        
        # 嘴部分支 (推理时需要其特征)
        self.mouth_feat_layer = nn.Sequential(nn.Conv2d(32, 16, 3, 1, 1), nn.ReLU())
        self.mouth_out = nn.Sequential(nn.Conv2d(16, 3, 3, 1, 1), nn.Sigmoid())
        
        # 融合分支 (这是推理时最终要用的输出)
        self.full_fusion = nn.Sequential(
            nn.Conv2d(32, 16, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(16, 3, 3, 1, 1), nn.Sigmoid()
        )

    def forward(self, masked_img, audio_emb):
        x0 = self.enc_conv1(masked_img); x1 = self.enc_l1(x0); x2 = self.enc_l2(x1)
        x3 = self.enc_l3(x2); x4 = self.enc_l4(x3)
        z_v = self.fc_enc(F.adaptive_avg_pool2d(x4, (1,1)).view(x4.size(0), -1))
        
        d = self.dec_fc(z_v).view(-1, 512, 6, 6)
        d = self.up1(d)
        d = self.up2(torch.cat([d, x3], dim=1))
        d = self.up3(torch.cat([d, x2], dim=1))
        d_feat = self.up4(torch.cat([d, x1], dim=1)) 
        
        f_bg = self.bg_feat_layer(d_feat)
        # p_bg = self.bg_out(f_bg) # 推理暂不需要
        
        gb = self.film(audio_emb)
        gamma, beta = gb.chunk(2, dim=1)
        d_feat_m = d_feat * (1 + gamma.view(-1, 32, 1, 1)) + beta.view(-1, 32, 1, 1)
        f_mouth = self.mouth_feat_layer(d_feat_m)
        # p_mouth = self.mouth_out(f_mouth) # 推理暂不需要
        
        p_full = self.full_fusion(torch.cat([f_bg, f_mouth], dim=1))
        return p_full

# ============================================================================
# 3. 推理逻辑
# ============================================================================
def main():
    cfg = Config()
    
    # 1. 匹配数据对 (照搬 v4 的三方对齐逻辑)
    print(f"📖 正在扫描字典匹配随机样本...")
    label_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
    audio_feat_map = {f.stem.lower(): f for f in cfg.aud_feat_root.rglob("*.npy")}
    
    valid_items = []
    keys = list(label_dict.keys())
    random.shuffle(keys)

    for file_key in keys:
        v_match = re.search(r'P(\d+_\d+)', file_key)
        f_match = re.search(r'f(\d+)', file_key)
        if not v_match or not f_match: continue
        
        video_id = f"P{v_match.group(1)}"
        subject_id = video_id.split('_')[0]
        
        # 路径推导
        m_path = cfg.masked_landmark_root / video_id / "masked" / f"crop_f{f_match.group(1)}_p1_mask.jpg"
        feat_path = audio_feat_map.get(video_id.lower()) or audio_feat_map.get(f"{video_id.lower()}_c")
        raw_wav_path = cfg.raw_aud_root / f"{subject_id}_16khz" / f"{video_id}.wav"
        
        if m_path.exists() and feat_path and raw_wav_path.exists():
            valid_items.append({"m": m_path, "feat": feat_path, "wav": raw_wav_path, "vid": video_id})
            if len(valid_items) > 5: break 

    if not valid_items:
        print("❌ 路径对齐失败")
        return

    chosen = random.choice(valid_items)
    print(f"🎯 抽中幸运儿: {chosen['vid']} | 🎵 音轨: {chosen['wav'].name}")

    # 2. 模型加载 (加载 v4 架构)
    sys.path.insert(0, str(cfg.root_dir))
    from src.models.Mapping_network_new import AudioProjector
    
    model = Stage2SynthesisModel(768).to(cfg.device)
    aud_proj = AudioProjector(768).to(cfg.device)
    
    ckpt = torch.load(cfg.best_ckpt, map_location=cfg.device)
    model.load_state_dict(ckpt['model'])
    aud_proj.load_state_dict(ckpt['aud_proj'])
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
            # 🌟 这里前向传播返回的是 p_full
            pred = model(img_m, z_a)
            pred_img = (pred.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            out_v.write(cv2.cvtColor(pred_img, cv2.COLOR_RGB2BGR))
    out_v.release()

    # 4. FFmpeg 缝合
    print(f"🎬 正在缝合音轨...")
    cmd = [
        'ffmpeg', '-y', '-i', str(cfg.temp_video), '-i', str(chosen['wav']),
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(cfg.final_video)
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    if cfg.temp_video.exists(): cfg.temp_video.unlink()
    print(f"✅ 生成完毕: {cfg.final_video.resolve()}")

if __name__ == "__main__":
    main()