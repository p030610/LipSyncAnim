import os
import re
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models, utils
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

# ============================================================================
# 1. 调试配置 (Config) - 放在最前方便调试
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = 42
        
        # 路径配置
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        self.masked_landmark_root = self.root_dir / "data/processed/masked_landmark"
        self.aud_root = self.root_dir / "data/processed/features"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"
        
        # 权重加载：使用指定的 e350 权重
        self.stage1_ckpt = self.root_dir / "checkpoints/collab_v12_new/new_encoder_e350.pth"
        
        self.save_dir = Path("checkpoints/stage2_final_v1")
        self.preview_dir = Path("previews_stage2_v1")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        
        # 训练超参数 (针对 RTX 5090 优化)
        self.batch_size = 64    
        self.lr = 1e-4
        self.num_epochs = 500
        
        # 暴力 Loss 权重
        self.lambda_id = 10.0   # 背景锁死权重 (图2)
        self.lambda_mouth = 2.0  # 嘴部重建权重 (图1)
        
        self.save_every_n = 50
        self.preview_every_n = 1 # 调频：每5个Epoch出一张预览图

# ============================================================================
# 2. U-Net 模型结构 (Skip Connections)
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
        x0 = self.enc_conv1(masked_img) 
        x1 = self.enc_layer1(x0)         
        x2 = self.enc_layer2(x1)         
        x3 = self.enc_layer3(x2)         
        x4 = self.enc_layer4(x3)         
        
        z_v = self.fc_enc(self.avgpool(x4).view(x4.size(0), -1))
        z_fused = z_v + audio_emb 
        
        d1 = self.dec_fc(z_fused).view(-1, 512, 6, 6)
        d2 = self.up1(d1) 
        d3 = self.up2(torch.cat([d2, x3], dim=1)) 
        d4 = self.up3(torch.cat([d3, x2], dim=1)) 
        d5 = self.final_up(torch.cat([d4, x1], dim=1)) 
        return self.final_conv(d5)

# ============================================================================
# 3. 字典驱动的数据集 (解析 Px_xx 和 fx)
# ============================================================================
class Stage2DictDataset(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg
        print(f"📖 正在解析配对列表: {cfg.label_dict_path}")
        label_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
        self.audio_map = {f.stem.lower(): f for f in cfg.aud_root.rglob("*.npy")}
        
        self.data_items = []
        for file_key in tqdm(label_dict.keys(), desc="数据匹配中"):
            video_match = re.search(r'P(\d+_\d+)', file_key)
            frame_match = re.search(r'f(\d+)', file_key)
            if not video_match or not frame_match: continue
            
            video_id = f"P{video_match.group(1)}"
            frame_idx = frame_match.group(1)
            
            # 路径结构：masked_landmark/P4_13/masked/crop_f107_p1_mask.jpg
            m_path = cfg.masked_landmark_root / video_id / "masked" / f"crop_f{frame_idx}_p1_mask.jpg"
            o_path = cfg.masked_landmark_root / video_id / "original" / f"crop_f{frame_idx}_p1_mask.jpg"
            
            aud_found = self.audio_map.get(video_id.lower()) or self.audio_map.get(f"{video_id.lower()}_c")
            
            if m_path.exists() and o_path.exists() and aud_found:
                self.data_items.append({
                    "m": m_path, "o": o_path, "aud": aud_found, "idx": int(frame_idx)
                })

        print(f"✅ 成功加载 {len(self.data_items)} 对训练样本。")
        self.transform = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])

    def __len__(self): return len(self.data_items)

    def __getitem__(self, idx):
        item = self.data_items[idx]
        img_m = self.transform(Image.open(item["m"]).convert("RGB"))
        img_o = self.transform(Image.open(item["o"]).convert("RGB"))
        aud_feat = np.load(item["aud"]).astype(np.float32)
        pos = min(int(item["idx"] * 5.0 / 3.0), len(aud_feat) - 1)
        return {"m": img_m, "o": img_o, "aud": torch.from_numpy(aud_feat[pos])}

# ============================================================================
# 4. 执行训练 (带详细日志)
# ============================================================================
def save_preview(epoch, img_m, img_o, pred, preview_dir):
    # 拼接预览图：输入(左) | 目标(中) | 还原(右)
    # 取Batch中前8张做成网格
    combined = torch.cat([img_m[:8], img_o[:8], pred[:8]], dim=0)
    utils.save_image(combined, preview_dir / f"epoch_{epoch+1:03d}.jpg", nrow=8)

def main():
    cfg = Config()
    dataset = Stage2DictDataset(cfg)
    if not dataset: return
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=4)

    # 导入 Mapping
    sys.path.insert(0, str(cfg.root_dir))
    from src.models.Mapping_network_new import AudioProjector
    
    model = Stage2SynthesisModel(768).to(cfg.device)
    aud_proj = AudioProjector(768).to(cfg.device)

    # 注入权重
    if cfg.stage1_ckpt.exists():
        ckpt = torch.load(cfg.stage1_ckpt, map_location=cfg.device)
        model.load_state_dict(ckpt.get('vis_state_dict', {}), strict=False)
        aud_proj.load_state_dict(ckpt.get('aud_state_dict', {}))
        print(f"✅ 成功加载 Stage 1 预训练权重")

    optimizer = optim.AdamW([
        {'params': model.parameters(), 'lr': cfg.lr},
        {'params': aud_proj.parameters(), 'lr': cfg.lr * 0.5}
    ], weight_decay=0.01)

    print(f"🚀 Stage 2")
    print(f"{'Epoch':<8} | {'Total Loss':<12} | {'ID Loss':<12} | {'Mouth Loss':<12} | {'LR':<10}")
    print("-" * 75)

    for epoch in range(cfg.num_epochs):
        model.train()
        aud_proj.train()
        
        running_loss = 0.0
        running_id = 0.0
        running_mouth = 0.0
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}", leave=False)
        for batch in pbar:
            img_m, img_o, aud = batch["m"].to(cfg.device), batch["o"].to(cfg.device), batch["aud"].to(cfg.device)
            
            z_a = aud_proj(aud)
            pred = model(img_m, z_a)
            
            # 暴力抓取黑色遮罩位置
            with torch.no_grad():
                mask = (img_m.mean(dim=1, keepdim=True) < 0.02).float() 
            
            # Loss计算
            loss_id = F.l1_loss(pred * (1 - mask), img_o * (1 - mask))
            loss_mouth = F.mse_loss(pred * mask, img_o * mask)
            total_loss = cfg.lambda_id * loss_id + cfg.lambda_mouth * loss_mouth
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            # 累加统计
            running_loss += total_loss.item()
            running_id += loss_id.item()
            running_mouth += loss_mouth.item()
            
            pbar.set_postfix(Loss=f"{total_loss.item():.4f}", Mouth=f"{loss_mouth.item():.4f}")

        # 计算 Epoch 平均值
        epoch_loss = running_loss / len(loader)
        epoch_id = running_id / len(loader)
        epoch_mouth = running_mouth / len(loader)
        current_lr = optimizer.param_groups[0]['lr']

        # 打印 Epoch 日志
        print(f"{epoch+1:<8} | {epoch_loss:<12.6f} | {epoch_id:<12.6f} | {epoch_mouth:<12.6f} | {current_lr:<10.2e}")

        # 定期保存与预览
        if (epoch + 1) % cfg.preview_every_n == 0:
            save_preview(epoch, img_m.cpu(), img_o.cpu(), pred.detach().cpu(), cfg.preview_dir)
            
        if (epoch + 1) % cfg.save_every_n == 0:
            torch.save({'model': model.state_dict(), 'aud_proj': aud_proj.state_dict(), 'epoch': epoch+1}, 
                       cfg.save_dir / f"stage2_res_e{epoch+1}.pth")

if __name__ == "__main__":
    main()