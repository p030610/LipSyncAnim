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
import pandas as pd

# ============================================================================
# 1. Config
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = 42
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        self.aud_root = self.root_dir / "data/processed/features"
        self.img_root = self.root_dir / "data/processed/Image"
        self.masked_root = self.root_dir / "data/processed/masked_landmark"
        self.mask_coord_root = self.root_dir / "mask_coordinates"
        self.raw_aud_root = self.root_dir / "data/raw/audio"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"
        self.stage1_ckpt = self.root_dir / "checkpoints/collab_v12_new/new_encoder_e350.pth"
        
        self.save_dir = Path("checkpoints/stage2_fusion_v6")
        self.preview_dir = Path("previews_stage2_v6")
        self.video_preview_dir = Path("previews_videos_v6")
        for p in [self.save_dir, self.preview_dir, self.video_preview_dir]: p.mkdir(parents=True, exist_ok=True)
        
        self.batch_size = 128
        self.lr = 1e-4
        self.num_epochs = 500
        self.val_split = 0.05
        
        # 🌟 调整为用户要求的 10 轮逻辑
        self.save_every_n = 50
        self.video_every_n = 10
        self.image_every_n = 10
        
        self.w_l1_mouth = 5.0      
        self.w_l2_bg = 1.0         
        self.w_l3_full = 1.0       
        self.w_l4_fusion_roi = 50.0 

# ============================================================================
# 2. Model Architecture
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
        d = self.up3(torch.cat([d, x2], dim=1)); d_feat = self.up4(torch.cat([d, x1], dim=1)) 
        f_bg = self.bg_feat_layer(d_feat); p_bg = self.bg_out(f_bg)
        gb = self.film(audio_emb); gamma, beta = gb.chunk(2, dim=1)
        d_feat_m = d_feat * (1 + gamma.view(-1, 32, 1, 1)) + beta.view(-1, 32, 1, 1)
        f_mouth = self.mouth_feat_layer(d_feat_m); p_mouth = self.mouth_out(f_mouth)
        p_full = self.full_fusion(torch.cat([f_bg, f_mouth], dim=1))
        return p_full, p_bg, p_mouth

# ============================================================================
# 3. Dataset (🌟 IO 缓存 + 匹配优化)
# ============================================================================
class Stage2Dataset(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg
        data_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
        self.audio_map = {f.stem.lower(): f for f in cfg.aud_root.rglob("*.npy")}
        self.data_items = []
        
        # 🌟 IO 缓存优化
        self.coord_cache = {} 
        unique_vids = set()
        for fk in data_dict.keys():
            v_match = re.search(r'P(\d+_\d+)', fk)
            if v_match: unique_vids.add(f"P{v_match.group(1)}")

        print(f"📦 正在缓存 {len(unique_vids)} 个视频的坐标数据...")
        for vid in tqdm(unique_vids, leave=False):
            sid = vid.split('_')[0]
            c_dir = cfg.mask_coord_root / f"{sid}_roi" / vid
            if not c_dir.exists(): c_dir = cfg.mask_coord_root / vid
            meta_p = c_dir / "meta.csv"; npy_p = c_dir / "lip_rois.npy"
            if meta_p.exists() and npy_p.exists():
                self.coord_cache[vid] = {"df": pd.read_csv(meta_p), "rois": np.load(npy_p)}

        # 样本匹配逻辑
        for fk in tqdm(data_dict.keys(), desc="Aligning"):
            v_m = re.search(r'P(\d+_\d+)', fk); f_m = re.search(r'f(\d+)', fk)
            if not v_m or not f_m: continue
            vid, fid = f"P{v_m.group(1)}", f_m.group(1)
            orig_dir = cfg.masked_root / vid / "original"
            o_path = orig_dir / f"crop_f{fid}_p1_mask.jpg"
            aud_path = self.audio_map.get(vid.lower()) or self.audio_map.get(f"{vid.lower()}_c")
            
            if o_path.exists() and aud_path and vid in self.coord_cache:
                df = self.coord_cache[vid]["df"]
                # 🌟 修复正则警告
                pattern = rf"^crop_f{fid}_p\d+(?:_mask)?\.jpg$"
                matches = df[df['filename'].str.contains(pattern, regex=True, na=False)]
                if not matches.empty:
                    self.data_items.append({"o": o_path, "vid": vid, "row_idx": matches.index[0], "aud": aud_path, "fid": int(fid)})

        print(f"✅ 有效样本: {len(self.data_items)}")
        self.tf = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])

    def __len__(self): return len(self.data_items)
    def __getitem__(self, idx):
        item = self.data_items[idx]
        img_o = Image.open(item["o"]).convert("RGB"); W, H = img_o.size
        roi_box = self.coord_cache[item["vid"]]["rois"][item["row_idx"]]
        x, y, w, h = map(int, roi_box)
        img_m_np = np.array(img_o).copy(); img_m_np[y:y+h, x:x+w, :] = 0
        img_roi = img_o.crop((x, y, x + w, y + h))
        box_norm = torch.tensor([x/W, y/H, (x+w)/W, (y+h)/H])
        aud_feat = np.load(item["aud"]).astype(np.float32)
        aud_pos = min(int(item["fid"] * 5 / 3), len(aud_feat) - 1)
        return {"m": self.tf(Image.fromarray(img_m_np)), "o": self.tf(img_o), "roi": self.tf(img_roi), 
                "aud": torch.from_numpy(aud_feat[aud_pos]), "box_n": box_norm, "raw_aud": str(item["aud"]), "vid": item["vid"]}

# ============================================================================
# 4. Helpers (🌟 预览视频函数)
# ============================================================================
def save_preview_video(epoch, model, aud_proj, val_ds, cfg):
    model.eval(); aud_proj.eval()
    item = val_ds[random.randint(0, len(val_ds)-1)]
    vid = item['vid']; sid = vid.split('_')[0]; wav_path = cfg.raw_aud_root / f"{sid}_16khz" / f"{vid}.wav"
    im_m = item['m'].unsqueeze(0).to(cfg.device)
    full_aud = np.load(item['raw_aud']).astype(np.float32)
    temp_v = cfg.video_preview_dir / f"temp_{epoch+1}.mp4"; final_v = cfg.video_preview_dir / f"epoch_{epoch+1}_{vid}.mp4"
    out_v = cv2.VideoWriter(str(temp_v), cv2.VideoWriter_fourcc(*'mp4v'), 25, (96, 96))
    with torch.no_grad():
        for i in range(min(125, len(full_aud))):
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
    val_size = int(len(full_ds) * cfg.val_split)
    train_ds, val_ds = random_split(full_ds, [len(full_ds)-val_size, val_size], generator=torch.Generator().manual_seed(cfg.seed))
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    preview_loader = DataLoader(val_ds, batch_size=8, shuffle=True)

    sys.path.insert(0, str(cfg.root_dir))
    from src.models.Mapping_network_new import AudioProjector
    model = Stage2SynthesisModel(768).to(cfg.device); aud_proj = AudioProjector(768).to(cfg.device)

    # 🌟 加载权重
    if cfg.stage1_ckpt.exists():
        ckpt = torch.load(cfg.stage1_ckpt, map_location=cfg.device)
        v_state = ckpt.get('vis_state_dict', {}); m_state = model.state_dict()
        filtered_v = {k: v for k, v in v_state.items() if k in m_state and v.size() == m_state[k].size()}
        m_state.update(filtered_v); model.load_state_dict(m_state); aud_proj.load_state_dict(ckpt.get('aud_state_dict', {}))

    optimizer = optim.AdamW([{'params': model.parameters()}, {'params': aud_proj.parameters()}], lr=cfg.lr)
    best_loss = float('inf')

    print(f"{'Epoch':<5} | {'Total':<8} | {'w*L1(M)':<8} | {'w*L2(B)':<8} | {'w*L3(F)':<8} | {'w*L4(R)':<8} | {'Val'}")
    print("-" * 105)

    for epoch in range(cfg.num_epochs):
        model.train(); aud_proj.train()
        sums = {"t":0, "l1":0, "l2":0, "l3":0, "l4":0}
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}", leave=False)
        for b in pbar:
            im, io, ir, ad, boxes = b["m"].to(cfg.device), b["o"].to(cfg.device), b["roi"].to(cfg.device), b["aud"].to(cfg.device), b["box_n"]
            pf, pb, pm = model(im, aud_proj(ad))
            
            l1, l2, l3 = F.l1_loss(pm, ir), F.l1_loss(pb, im), F.l1_loss(pf, io)
            
            # 🌟 Loss 4: 全图抠嘴重罚
            l4_acc = 0.0
            for i in range(im.size(0)):
                x1, y1, x2, y2 = (boxes[i] * 96).long()
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(96, x2), min(96, y2)
                grabbed = pf[i:i+1, :, y1:y2, x1:x2]
                if grabbed.numel() > 0:
                    grabbed_up = F.interpolate(grabbed, size=(96, 96), mode='bilinear', align_corners=False)
                    l4_acc += F.l1_loss(grabbed_up, ir[i:i+1])
            l4 = l4_acc / im.size(0)
            
            loss = cfg.w_l3_full*l3 + cfg.w_l1_mouth*l1 + cfg.w_l2_bg*l2 + cfg.w_l4_fusion_roi*l4
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            sums["t"]+=loss.item(); sums["l1"]+=l1.item(); sums["l2"]+=l2.item(); sums["l3"]+=l3.item(); sums["l4"]+=l4.item()

        # 验证逻辑
        model.eval(); aud_proj.eval(); val_run = 0.0
        with torch.no_grad():
            for vb in val_loader:
                v_pf, _, _ = model(vb["m"].to(cfg.device), aud_proj(vb["aud"].to(cfg.device)))
                val_run += F.l1_loss(v_pf, vb["o"].to(cfg.device)).item()
        avg_val = val_run / len(val_loader)

        # 全损耗打印
        n = len(loader)
        print(f"{epoch+1:<5} | {sums['t']/n:<8.4f} | {sums['l1']*cfg.w_l1_mouth/n:<8.4f} | {sums['l2']*cfg.w_l2_bg/n:<8.4f} | {sums['l3']*cfg.w_l3_full/n:<8.4f} | {sums['l4']*cfg.w_l4_fusion_roi/n:<8.4f} | {avg_val:.4f}")

        # 🌟 自动保存 Best 模型
        if avg_val < best_loss:
            best_loss = avg_val
            torch.save({'model': model.state_dict(), 'aud_proj': aud_proj.state_dict()}, cfg.save_dir / "stage2_best.pth")
            print(f"⭐ New Best: {best_loss:.6f}")

        # 🌟 10 轮图片预览逻辑
        if (epoch + 1) % cfg.image_every_n == 0:
            with torch.no_grad():
                rb = next(iter(preview_loader))
                r_pf, _, _ = model(rb["m"].to(cfg.device), aud_proj(rb["aud"].to(cfg.device)))
                preview_ts = torch.cat([rb["m"][:4].cpu(), rb["o"][:4].cpu(), r_pf[:4].cpu()], dim=0)
                utils.save_image(preview_ts, cfg.preview_dir / f"e{epoch+1:03d}.jpg", nrow=4)

        # 🌟 10 轮视频预览逻辑
        if (epoch + 1) % cfg.video_every_n == 0:
            save_preview_video(epoch, model, aud_proj, val_ds, cfg)
            
        if (epoch + 1) % cfg.save_every_n == 0:
            torch.save({'model': model.state_dict(), 'aud_proj': aud_proj.state_dict()}, cfg.save_dir / f"checkpoint_e{epoch+1}.pth")

if __name__ == "__main__":
    main()