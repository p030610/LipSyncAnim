import os
import re
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms, models, utils
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
import random
import cv2
import subprocess

# ============================================================================
# 1. Config (维持你的暴力参数)
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = 42
        
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        self.aud_root = self.root_dir / "data/processed/features"
        self.img_root = self.root_dir / "data/processed/Image"
        self.masked_root = self.root_dir / "data/processed/masked_landmark"
        self.raw_aud_root = self.root_dir / "data/raw/audio"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"
        self.stage1_ckpt = self.root_dir / "checkpoints/collab_v12_new/new_encoder_e350.pth"
        
        self.save_dir = Path("checkpoints/stage2_fusion_v5")
        self.preview_dir = Path("previews_stage2_v5")
        self.video_preview_dir = Path("previews_videos_v5")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.video_preview_dir.mkdir(parents=True, exist_ok=True)
        
        self.batch_size = 128
        self.lr = 1e-4
        self.num_epochs = 500
        self.val_split = 0.05
        
        self.save_every_n = 50           
        self.video_every_n = 5           
        self.var_sample_size = 10        
        
        self.w_l1_mouth = 10.0           
        self.w_l2_bg = 1.0               
        self.w_l3_full = 1.0             
        self.w_l4_var = 50.0          
        self.var_margin = 0.1            

# ============================================================================
# 2. Model Architecture (修复关键处)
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
        
        # 🌟 修复点：去掉 Sequential 不支持的关键字参数
        f_bg = self.bg_feat_layer(d_feat) 
        p_bg = self.bg_out(f_bg)
        
        gb = self.film(audio_emb); gamma, beta = gb.chunk(2, dim=1)
        d_feat_m = d_feat * (1 + gamma.view(-1, 32, 1, 1)) + beta.view(-1, 32, 1, 1)
        f_mouth = self.mouth_feat_layer(d_feat_m)
        p_mouth = self.mouth_out(f_mouth)
        
        p_full = self.full_fusion(torch.cat([f_bg, f_mouth], dim=1))
        return p_full, p_bg, p_mouth

# ============================================================================
# 3. Dataset
# ============================================================================
class Stage2Dataset(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg
        data_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
        self.audio_map = {f.stem.lower(): f for f in cfg.aud_root.rglob("*.npy")}
        self.data_items = []
        for fk in tqdm(data_dict.keys(), desc="Aligning Data"):
            v_m = re.search(r'P(\d+_\d+)', fk); f_m = re.search(r'f(\d+)', fk)
            if not v_m or not f_m: continue
            vid, sid, fid = f"P{v_m.group(1)}", f"P{v_m.group(1).split('_')[0]}", f_m.group(1)
            m_path = cfg.masked_root / vid / "masked" / f"crop_f{fid}_p1_mask.jpg"
            o_path = cfg.masked_root / vid / "original" / f"crop_f{fid}_p1_mask.jpg"
            roi_folder = cfg.img_root / f"{sid}_roi"
            roi_path = next((roi_folder / n for n in [f"{vid}_f{fid}.jpg", f"{vid}_fx{fid}.jpg"] if (roi_folder / n).exists()), None)
            aud_path = self.audio_map.get(vid.lower()) or self.audio_map.get(f"{vid.lower()}_c")
            if m_path.exists() and o_path.exists() and roi_path and aud_path:
                self.data_items.append({"m": m_path, "o": o_path, "roi": roi_path, "aud": aud_path, "idx": int(fid), "vid": vid})
        self.tf = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])

    def __len__(self): return len(self.data_items)
    def __getitem__(self, idx):
        item = self.data_items[idx]
        aud_feat = np.load(item["aud"]).astype(np.float32)
        pos = min(int(item["idx"] * 5 / 3), len(aud_feat) - 1)
        return {"m": self.tf(Image.open(item["m"])), "o": self.tf(Image.open(item["o"])), 
                "roi": self.tf(Image.open(item["roi"])), "aud": torch.from_numpy(aud_feat[pos]), 
                "raw_aud_path": str(item["aud"]), "vid": item["vid"]}

# ============================================================================
# 4. 视频预览逻辑
# ============================================================================
def save_preview_video(epoch, model, aud_proj, val_ds, cfg):
    model.eval(); aud_proj.eval()
    idx = random.randint(0, len(val_ds)-1)
    item = val_ds[idx]
    vid = item['vid']; sid = vid.split('_')[0]
    wav_path = cfg.raw_aud_root / f"{sid}_16khz" / f"{vid}.wav"
    im_m = item['m'].unsqueeze(0).to(cfg.device)
    full_aud = np.load(item['raw_aud_path']).astype(np.float32)
    temp_v = cfg.video_preview_dir / f"temp_{epoch+1}.mp4"
    final_v = cfg.video_preview_dir / f"epoch_{epoch+1}_{vid}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_v = cv2.VideoWriter(str(temp_v), fourcc, 25, (96, 96))
    with torch.no_grad():
        render_len = min(125, len(full_aud)) 
        for i in range(render_len):
            z = aud_proj(torch.from_numpy(full_aud[i]).unsqueeze(0).to(cfg.device))
            pf, _, _ = model(im_m, z)
            img = (pf.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            out_v.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    out_v.release()
    if wav_path.exists():
        subprocess.run(['ffmpeg', '-y', '-i', str(temp_v), '-i', str(wav_path), '-c:v', 'copy', '-c:a', 'aac', '-map', '0:v:0', '-map', '1:a:0', '-shortest', str(final_v)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        if temp_v.exists(): temp_v.unlink()

# ============================================================================
# 5. Main Loop
# ============================================================================
def main():
    cfg = Config()
    full_ds = Stage2Dataset(cfg)
    train_ds, val_ds = random_split(full_ds, [len(full_ds)-int(len(full_ds)*cfg.val_split), int(len(full_ds)*cfg.val_split)], generator=torch.Generator().manual_seed(cfg.seed))
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=4)
    preview_loader = DataLoader(val_ds, batch_size=8, shuffle=True)
    sys.path.insert(0, str(cfg.root_dir))
    from src.models.Mapping_network_new import AudioProjector
    model = Stage2SynthesisModel(768).to(cfg.device)
    aud_proj = AudioProjector(768).to(cfg.device)
    if cfg.stage1_ckpt.exists():
        ckpt = torch.load(cfg.stage1_ckpt, map_location=cfg.device)
        v_state = ckpt.get('vis_state_dict', {}); m_state = model.state_dict()
        filtered_v = {k: v for k, v in v_state.items() if k in m_state and v.size() == m_state[k].size()}
        m_state.update(filtered_v); model.load_state_dict(m_state)
        aud_proj.load_state_dict(ckpt.get('aud_state_dict', {}))
    optimizer = optim.AdamW([{'params': model.parameters()}, {'params': aud_proj.parameters()}], lr=cfg.lr)
    
    # 🌟 打印倍率后的 Loss 头
    print(f"{'Epoch':<5} | {'Total':<8} | {'w*L1(M)':<8} | {'w*L2(B)':<8} | {'w*L3(F)':<8} | {'w*L4(V)':<8}")
    print("-" * 75)

    for epoch in range(cfg.num_epochs):
        model.train(); aud_proj.train()
        sums = {"total":0, "l1":0, "l2":0, "l3":0, "l4":0}
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}", leave=False)
        for batch in pbar:
            im, io, ir, aud = batch["m"].to(cfg.device), batch["o"].to(cfg.device), batch["roi"].to(cfg.device), batch["aud"].to(cfg.device)
            p_f, p_bg, p_m = model(im, aud_proj(aud))
            l1, l2, l3 = F.l1_loss(p_m, ir), F.l1_loss(p_bg, im), F.l1_loss(p_f, io)
            perm = torch.randperm(aud.size(0), device=cfg.device)
            _, _, p_m_neg = model(im, aud_proj(aud[perm]))
            l4 = F.relu(cfg.var_margin - torch.mean(torch.abs(p_m - p_m_neg)))
            loss = cfg.w_l3_full*l3 + cfg.w_l1_mouth*l1 + cfg.w_l2_bg*l2 + cfg.w_l4_var*l4
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            sums["total"]+=loss.item(); sums["l1"]+=l1.item(); sums["l2"]+=l2.item(); sums["l3"]+=l3.item(); sums["l4"]+=l4.item()

        n = len(loader)
        # 🌟 打印时乘上倍率
        print(f"{epoch+1:<5} | "
              f"{sums['total']/n:<8.4f} | "
              f"{sums['l1']*cfg.w_l1_mouth/n:<8.4f} | "
              f"{sums['l2']*cfg.w_l2_bg/n:<8.4f} | "
              f"{sums['l3']*cfg.w_l3_full/n:<8.4f} | "
              f"{sums['l4']*cfg.w_l4_var/n:<8.6f}")

        if (epoch + 1) % cfg.save_every_n == 0:
            torch.save({'model': model.state_dict(), 'aud_proj': aud_proj.state_dict()}, cfg.save_dir / f"checkpoint_e{epoch+1}.pth")
        if (epoch + 1) % cfg.video_every_n == 0:
            save_preview_video(epoch, model, aud_proj, val_ds, cfg)
        with torch.no_grad():
            rb = next(iter(preview_loader))
            pf, _, _ = model(rb["m"].to(cfg.device), aud_proj(rb["aud"].to(cfg.device)))
            preview_ts = torch.cat([rb["m"][:4].cpu(), rb["o"][:4].cpu(), pf[:4].cpu()], dim=0)
            utils.save_image(preview_ts, cfg.preview_dir / f"e{epoch+1:03d}.jpg", nrow=4)

if __name__ == "__main__":
    main()