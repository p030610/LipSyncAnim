import os
import sys
from pathlib import Path

# 🌟 核心：动态添加当前目录到 sys.path，解决平级 import 问题
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import utils
from tqdm import tqdm
import random
import cv2
import subprocess
import numpy as np

# 从当前目录“拽”入组件
from config import Config
from dataset import Stage2Dataset
from models import Stage2SynthesisModel
from loss1 import get_loss1
from loss2 import get_loss2
from loss3 import get_loss3
from loss4 import get_loss4

def save_preview_video(epoch, model, aud_proj, val_ds, cfg):
    model.eval(); aud_proj.eval()
    item = val_ds[random.randint(0, len(val_ds)-1)]
    vid = item['vid']; sid = vid.split('_')[0]
    wav_path = cfg.raw_aud_root / f"{sid}_16khz" / f"{vid}.wav"
    im_m = item['m'].unsqueeze(0).to(cfg.device)
    full_aud = np.load(item['raw_aud']).astype(np.float32)
    
    temp_v = cfg.video_preview_dir / f"temp_e{epoch+1}.mp4"
    final_v = cfg.video_preview_dir / f"epoch_{epoch+1}_{vid}.mp4"
    out_v = cv2.VideoWriter(str(temp_v), cv2.VideoWriter_fourcc(*'mp4v'), 25, (96, 96))
    
    with torch.no_grad():
        for i in range(min(125, len(full_aud))):
            aud_slice = torch.from_numpy(full_aud[i]).unsqueeze(0).to(cfg.device)
            z = aud_proj(aud_slice)
            pf, _, _ = model(im_m, z)
            img = (pf.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            out_v.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    out_v.release()
    
    if wav_path.exists():
        subprocess.run(['ffmpeg', '-y', '-i', str(temp_v), '-i', str(wav_path), 
                        '-c:v', 'copy', '-c:a', 'aac', '-map', '0:v:0', '-map', '1:a:0', 
                        '-shortest', str(final_v)], 
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        if temp_v.exists(): temp_v.unlink()

def main():
    cfg = Config()
    cfg.make_dirs()
    torch.manual_seed(cfg.seed)

    # 1. 加载数据
    full_ds = Stage2Dataset(cfg)
    val_size = int(len(full_ds) * cfg.val_split)
    train_ds, val_ds = random_split(full_ds, [len(full_ds)-val_size, val_size])
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    # 2. 初始化模型
    sys.path.insert(0, str(cfg.root_dir))
    from src.models.Mapping_network_new import AudioProjector
    model = Stage2SynthesisModel(768).to(cfg.device)
    aud_proj = AudioProjector(768).to(cfg.device)

    # 3. 加载权重
    if cfg.stage1_ckpt.exists():
        ckpt = torch.load(cfg.stage1_ckpt, map_location=cfg.device)
        model.load_state_dict(ckpt.get('vis_state_dict', {}), strict=False)
        aud_proj.load_state_dict(ckpt.get('aud_state_dict', {}), strict=False)
        print(f"✅ Loaded Stage 1 Checkpoint: {cfg.stage1_ckpt.name}")

    optimizer = optim.AdamW([{'params': model.parameters()}, {'params': aud_proj.parameters()}], lr=cfg.lr)
    best_loss = float('inf')

    print(f"\n{'Epoch':<5} | {'Total':<8} | {'L1_M':<8} | {'L2_B':<8} | {'L3_F':<8} | {'L4_R':<8} | {'Val'}")
    print("-" * 80)

    for epoch in range(cfg.num_epochs):
        model.train(); aud_proj.train()
        sum_l = {"t":0, "l1":0, "l2":0, "l3":0, "l4":0}
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}", leave=False)
        for b in pbar:
            im, io, ir, ad, boxes = b["m"].to(cfg.device), b["o"].to(cfg.device), b["roi"].to(cfg.device), b["aud"].to(cfg.device), b["box_n"].to(cfg.device)
            
            pf, pb, pm = model(im, aud_proj(ad))
            
            l1, l2, l3, l4 = get_loss1(pm, ir), get_loss2(pb, im), get_loss3(pf, io), get_loss4(pf, ir, boxes)
            loss = cfg.w_l1_mouth*l1 + cfg.w_l2_bg*l2 + cfg.w_l3_full*l3 + cfg.w_l4_fusion_roi*l4
            
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            
            sum_l["t"]+=loss.item(); sum_l["l1"]+=l1.item(); sum_l["l2"]+=l2.item(); sum_l["l3"]+=l3.item(); sum_l["l4"]+=l4.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

        # 验证
        model.eval(); aud_proj.eval(); val_run = 0.0
        with torch.no_grad():
            for vb in val_loader:
                v_pf, _, _ = model(vb["m"].to(cfg.device), aud_proj(vb["aud"].to(cfg.device)))
                val_run += torch.nn.functional.l1_loss(v_pf, vb["o"].to(cfg.device)).item()
        avg_val = val_run / len(val_loader)

        # 打印
        n = len(loader)
        print(f"{epoch+1:<5} | {sum_l['t']/n:<8.4f} | {sum_l['l1']*cfg.w_l1_mouth/n:<8.4f} | {sum_l['l2']*cfg.w_l2_bg/n:<8.4f} | {sum_l['l3']*cfg.w_l3_full/n:<8.4f} | {sum_l['l4']*cfg.w_l4_fusion_roi/n:<8.4f} | {avg_val:.4f}")

        if avg_val < best_loss:
            best_loss = avg_val
            torch.save({'model': model.state_dict(), 'aud_proj': aud_proj.state_dict()}, cfg.save_dir / "stage2_best.pth")

        if (epoch + 1) % cfg.image_every_n == 0:
            utils.save_image(torch.cat([im[:4].cpu(), io[:4].cpu(), pf[:4].cpu()], dim=0), cfg.preview_dir / f"e{epoch+1:03d}.jpg", nrow=4)

        if (epoch + 1) % cfg.video_every_n == 0:
            save_preview_video(epoch, model, aud_proj, val_ds, cfg)

if __name__ == "__main__":
    main()