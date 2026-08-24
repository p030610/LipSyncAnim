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

# ============================================================================
# 1. Config
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = 42
        
        # 路径配置
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        self.aud_root = self.root_dir / "data/processed/features"
        self.img_root = self.root_dir / "data/processed/Image"
        self.masked_root = self.root_dir / "data/processed/masked_landmark"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"
        
        # 权重路径
        self.stage1_ckpt = self.root_dir / "checkpoints/collab_v12_new/new_encoder_e350.pth"
        
        self.save_dir = Path("checkpoints/stage2_fusion_v3")
        self.preview_dir = Path("previews_stage2_fusion_v3")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        
        self.batch_size = 256
        self.lr = 1e-4
        self.num_epochs = 1000
        self.val_split = 0.05
        
        # Loss 权重
        self.w_full = 2.0    # Loss 3
        self.w_mouth = 1.0   # Loss 1
        self.w_bg = 1.0      # Loss 2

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

        # 背景分支 (Loss 2)
        self.bg_feat_layer = nn.Sequential(nn.Conv2d(32, 16, 3, 1, 1), nn.ReLU())
        self.bg_out = nn.Sequential(nn.Conv2d(16, 3, 3, 1, 1), nn.Sigmoid())
        
        # 嘴部分支 (Loss 1)
        self.mouth_feat_layer = nn.Sequential(nn.Conv2d(32, 16, 3, 1, 1), nn.ReLU())
        self.mouth_out = nn.Sequential(nn.Conv2d(16, 3, 3, 1, 1), nn.Sigmoid())
        
        # 融合分支 (Loss 3)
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
        p_bg = self.bg_out(f_bg)
        
        gb = self.film(audio_emb)
        gamma, beta = gb.chunk(2, dim=1)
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
                self.data_items.append({"m": m_path, "o": o_path, "roi": roi_path, "aud": aud_path, "idx": int(fid)})
        self.tf = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])

    def __len__(self): return len(self.data_items)
    def __getitem__(self, idx):
        item = self.data_items[idx]
        aud_feat = np.load(item["aud"]).astype(np.float32)
        pos = min(int(item["idx"] * 5 / 3), len(aud_feat) - 1)
        return {"m": self.tf(Image.open(item["m"])), "o": self.tf(Image.open(item["o"])), 
                "roi": self.tf(Image.open(item["roi"])), "aud": torch.from_numpy(aud_feat[pos])}

# ============================================================================
# 4. Training Loop
# ============================================================================
def main():
    cfg = Config()
    full_ds = Stage2Dataset(cfg)
    train_ds, val_ds = random_split(full_ds, [len(full_ds)-int(len(full_ds)*cfg.val_split), int(len(full_ds)*cfg.val_split)], 
                                    generator=torch.Generator().manual_seed(cfg.seed))
    
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    # 用于随机预览的辅助 DataLoader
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
        print(f"Loaded {len(filtered_v)} visual layers and full audio projector weights.")

    optimizer = optim.AdamW([{'params': model.parameters()}, {'params': aud_proj.parameters()}], lr=cfg.lr)
    best_loss = float('inf')

    print(f"{'Epoch':<5} | {'Total':<8} | {'L1(M)':<8} | {'L2(B)':<8} | {'L3(F)':<8} | {'Val':<8}")
    print("-" * 65)

    for epoch in range(cfg.num_epochs):
        model.train(); aud_proj.train()
        sum_total, sum_l1, sum_l2, sum_l3 = 0.0, 0.0, 0.0, 0.0
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}", leave=False)
        for batch in pbar:
            im, io, ir, aud = batch["m"].to(cfg.device), batch["o"].to(cfg.device), batch["roi"].to(cfg.device), batch["aud"].to(cfg.device)
            p_f, p_bg, p_m = model(im, aud_proj(aud))
            
            l1 = F.l1_loss(p_m, ir)
            l2 = F.l1_loss(p_bg, im)
            l3 = F.l1_loss(p_f, io)
            loss = cfg.w_full*l3 + cfg.w_mouth*l1 + cfg.w_bg*l2
            
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            
            sum_total += loss.item(); sum_l1 += l1.item(); sum_l2 += l2.item(); sum_l3 += l3.item()
            pbar.set_postfix(T=f"{loss.item():.4f}", L1=f"{l1.item():.4f}", L3=f"{l3.item():.4f}")

        # 验证
        model.eval(); val_run = 0.0
        with torch.no_grad():
            for b in val_loader:
                pf, _, _ = model(b["m"].to(cfg.device), aud_proj(b["aud"].to(cfg.device)))
                val_run += F.l1_loss(pf, b["o"].to(cfg.device)).item()
        
        avg_val = val_run / len(val_loader)
        avg_total = sum_total / len(loader)
        avg_l1 = sum_l1 / len(loader)
        avg_l2 = sum_l2 / len(loader)
        avg_l3 = sum_l3 / len(loader)

        # 打印全损耗日志
        print(f"{epoch+1:<5} | {avg_total:<8.4f} | {avg_l1:<8.4f} | {avg_l2:<8.4f} | {avg_l3:<8.4f} | {avg_val:<8.4f}")

        if avg_val < best_loss:
            best_loss = avg_val
            torch.save({'model': model.state_dict(), 'aud_proj': aud_proj.state_dict()}, cfg.save_dir / "stage2_best.pth")

        # 随机预览 (每轮从验证集随机抽 8 张)
        with torch.no_grad():
            rand_batch = next(iter(preview_loader))
            pm, po = rand_batch["m"].to(cfg.device), rand_batch["o"].to(cfg.device)
            pf, _, _ = model(pm, aud_proj(rand_batch["aud"].to(cfg.device)))
            utils.save_image(torch.cat([pm, po, pf], dim=0), cfg.preview_dir / f"e{epoch+1:03d}.jpg", nrow=8)

if __name__ == "__main__":
    main()