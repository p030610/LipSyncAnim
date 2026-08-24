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
# 1. 路径与参数配置
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        self.masked_landmark_root = self.root_dir / "data/processed/masked_landmark"
        self.aud_feat_root = self.root_dir / "data/processed/features"
        self.raw_aud_root = self.root_dir / "data/raw/audio"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"
        self.best_ckpt = self.root_dir / "checkpoints/stage2_fusion_v3/stage2_best.pth"
        
        self.temp_video = Path("temp_silent.mp4")
        self.final_video = Path("final_talking_head_debug.mp4")
        self.fps = 25

# ============================================================================
# 2. 适配 v4 的解耦缝合模型结构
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
        f_bg = self.bg_feat_layer(d_feat)
        gb = self.film(audio_emb)
        gamma, beta = gb.chunk(2, dim=1)
        d_feat_m = d_feat * (1 + gamma.view(-1, 32, 1, 1)) + beta.view(-1, 32, 1, 1)
        f_mouth = self.mouth_feat_layer(d_feat_m)
        p_full = self.full_fusion(torch.cat([f_bg, f_mouth], dim=1))
        return p_full

# ============================================================================
# 3. 推理与硬排查逻辑
# ============================================================================
def main():
    cfg = Config()
    label_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
    audio_feat_map = {f.stem.lower(): f for f in cfg.aud_feat_root.rglob("*.npy")}
    
    # 随机抽样
    keys = list(label_dict.keys())
    random.shuffle(keys)
    chosen = None
    for file_key in keys:
        v_m = re.search(r'P(\d+_\d+)', file_key); f_m = re.search(r'f(\d+)', file_key)
        if not v_m or not f_m: continue
        vid, sid = f"P{v_m.group(1)}", f"P{v_m.group(1).split('_')[0]}"
        m_path = cfg.masked_landmark_root / vid / "masked" / f"crop_f{f_m.group(1)}_p1_mask.jpg"
        feat_path = audio_feat_map.get(vid.lower()) or audio_feat_map.get(f"{vid.lower()}_c")
        raw_wav_path = cfg.raw_aud_root / f"{sid}_16khz" / f"{vid}.wav"
        if m_path.exists() and feat_path and raw_wav_path.exists():
            chosen = {"m": m_path, "feat": feat_path, "wav": raw_wav_path, "vid": vid}
            break

    if not chosen: return print("❌ 找不到匹配数据")

    # 加载模型
    sys.path.insert(0, str(cfg.root_dir))
    from src.models.Mapping_network_new import AudioProjector
    model = Stage2SynthesisModel(768).to(cfg.device)
    aud_proj = AudioProjector(768).to(cfg.device)
    ckpt = torch.load(cfg.best_ckpt, map_location=cfg.device)
    model.load_state_dict(ckpt['model']); aud_proj.load_state_dict(ckpt['aud_proj'])
    model.eval(); aud_proj.eval()

    # --- 🔎 开始硬排查 ---
    print(f"\n🎯 正在排查样本: {chosen['vid']}")
    feats = np.load(chosen['feat']).astype(np.float32)
    img_m = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])(Image.open(chosen['m']).convert("RGB")).unsqueeze(0).to(cfg.device)

    print(f"--- [A] 原始音频特征差异 ---")
    print(f"Feats Shape: {feats.shape} | Std: {feats.std():.6f}")
    for k in [1, 5, 25]:
        if k < len(feats):
            d = np.abs(feats[k] - feats[0]).mean()
            print(f"帧间差异 mean|f[{k}]-f[0]|: {d:.8f}")

    print(f"\n--- [B] Projector 输出差异 ---")
    with torch.no_grad():
        z0 = aud_proj(torch.from_numpy(feats[0]).unsqueeze(0).to(cfg.device))
        z1 = aud_proj(torch.from_numpy(feats[min(10, len(feats)-1)]).unsqueeze(0).to(cfg.device))
        print(f"mean|z[10]-z[0]|: {(z0 - z1).abs().mean().item():.8e}")

    print(f"\n--- [C] 模型输出敏感度 ---")
    with torch.no_grad():
        p0 = model(img_m, z0)
        p1 = model(img_m, z1)
        # 极端测试：零输入 vs 随机噪声
        z_zero = torch.zeros(1, 768, device=cfg.device)
        z_rand = torch.randn(1, 768, device=cfg.device)
        pz = model(img_m, z_zero); pr = model(img_m, z_rand)
        
        print(f"真实帧输出差异: {(p0 - p1).abs().mean().item():.8e}")
        print(f"零 vs 随机噪声输出差异: {(pz - pr).abs().mean().item():.8e}")

    # --- 开始生成 ---
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_v = cv2.VideoWriter(str(cfg.temp_video), fourcc, cfg.fps, (96, 96))
    with torch.no_grad():
        for i in tqdm(range(len(feats)), desc="渲染中"):
            z = aud_proj(torch.from_numpy(feats[i]).unsqueeze(0).to(cfg.device))
            pred = model(img_m, z)
            img = (pred.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            out_v.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    out_v.release()
    
    subprocess.run(['ffmpeg', '-y', '-i', str(cfg.temp_video), '-i', str(chosen['wav']), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(cfg.final_video)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    if cfg.temp_video.exists(): cfg.temp_video.unlink()
    print(f"\n✅ 视频已生成: {cfg.final_video}")

if __name__ == "__main__":
    main()