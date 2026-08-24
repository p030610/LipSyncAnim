import os
import re
import copy
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from PIL import Image

# ============================================================================
# 1. 配置管理 (增加了结构保护相关的权重)
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = 42
        
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        self.img_root = self.root_dir / "data/processed/Image"
        self.aud_root = self.root_dir / "data/processed/features"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"
        
        # 建议使用新的文件夹以区分实验
        self.ckpt_dir = Path("checkpoints/collab_0220_v2")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        
        self.batch_size = 128
        self.num_epochs = 700
        self.lr_vis = 1e-4
        self.lr_aud = 1e-4
        self.weight_decay = 0.05
        
        # --- 结构保护核心超参数 ---
        self.temp = 0.07          # 降低温度，增加对比学习的细粒度区分度
        self.lambda_recon = 2.0   # [核心] 增加重构权重，强制锁定视觉结构，防止坍塌
        self.lambda_consist = 0.5 # [核心] 新增：显式镜像一致性损失权重
        self.moco_m = 0.99        # 稍微调快动量更新，防止 Key 特征过于陈旧
        self.save_every_n_epochs = 50

# ============================================================================
# 2. 数据集加载 (保持原有逻辑)
# ============================================================================
class JointCollabDataset(Dataset):
    def __init__(self, cfg: Config):
        self.image_root = cfg.img_root
        self.audio_root = cfg.aud_root
        self.audio_map = {f.stem: f for f in self.audio_root.rglob("*.npy")}
        
        if not cfg.label_dict_path.exists():
            print(f"❌ 标签文件不存在: {cfg.label_dict_path}")
            self.data_items = []
            return

        data_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
        self.data_items = []
        
        for file_key, label in tqdm(data_dict.items(), desc="Matching Data"):
            video_match = re.search(r'P(\d+_\d+)', file_key)
            frame_match = re.search(r'f(\d+)', file_key)
            if not video_match or not frame_match: continue
            
            video_id = f"P{video_match.group(1)}" 
            subject_id = video_id.split('_')[0]   
            frame_idx = frame_match.group(1)       
            
            img_folder = self.image_root / f"{subject_id}_roi"
            possible_names = [f"{video_id}_f{frame_idx}.jpg", f"{video_id}_fx{frame_idx}.jpg"]
            
            img_path = next((img_folder / n for n in possible_names if (img_folder / n).exists()), None)
            aud_found = self.audio_map.get(video_id) or self.audio_map.get(f"{video_id}_c")
            
            if img_path and aud_found:
                self.data_items.append({
                    "img_path": img_path, "audio_path": aud_found,
                    "frame_idx": int(frame_idx), "label": int(label)
                })

        self.transform = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
        ])

    def __len__(self): return len(self.data_items)

    def __getitem__(self, idx):
        item = self.data_items[idx]
        image = self.transform(Image.open(item["img_path"]).convert("RGB"))
        audio_feat = np.load(item["audio_path"]).astype(np.float32)
        pos = min(int(item["frame_idx"] * 5.0 / 3.0), len(audio_feat) - 1)
        return {
            "image": image, 
            "audio_feat": torch.from_numpy(audio_feat[pos]), 
            "label": torch.tensor(item["label"], dtype=torch.long)
        }

# ============================================================================
# 3. 损失函数
# ============================================================================
class SymmetricSupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_a, z_v, labels):
        z_a = F.normalize(z_a, dim=-1)
        z_v = F.normalize(z_v, dim=-1)
        logits_a2v = torch.matmul(z_a, z_v.T) / self.temperature
        logits_v2a = torch.matmul(z_v, z_a.T) / self.temperature
        mask = torch.eq(labels.view(-1, 1), labels.view(1, -1)).float().to(z_a.device)
        return 0.5 * (self._compute_loss(logits_a2v, mask) + self._compute_loss(logits_v2a, mask))

    def _compute_loss(self, logits, mask):
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()
        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        pos_count = torch.clamp(mask.sum(1), min=1.0)
        return (-(mask * log_prob).sum(1) / pos_count).mean()

# ============================================================================
# 4. Trainer 类 (结构保护版)
# ============================================================================
class Trainer:
    def __init__(self, cfg: Config, vis_model, aud_projector):
        self.cfg = cfg
        self.device = cfg.device
        
        self.vis_model_q = vis_model.to(self.device)
        self.aud_projector = aud_projector.to(self.device)
        self.vis_model_k = copy.deepcopy(vis_model).to(self.device)
        
        for param in self.vis_model_k.parameters():
            param.requires_grad = False
            
        self.optimizer = optim.AdamW([
            {"params": self.vis_model_q.parameters(), "lr": cfg.lr_vis},
            {"params": self.aud_projector.parameters(), "lr": cfg.lr_aud},
        ], weight_decay=cfg.weight_decay)
        
        self.criterion_align = SymmetricSupConLoss(temperature=cfg.temp).to(self.device)
        self.criterion_recon = nn.MSELoss()

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        m = self.cfg.moco_m
        for param_q, param_k in zip(self.vis_model_q.parameters(), self.vis_model_k.parameters()):
            param_k.data = param_k.data * m + param_q.data * (1. - m)

    def train_epoch(self, loader, epoch):
        self.vis_model_q.train()
        self.aud_projector.train()
        
        sum_loss, sum_align, sum_recon, sum_sim = 0.0, 0.0, 0.0, 0.0
        
        pbar = tqdm(loader, desc=f"Epoch [{epoch+1}]", leave=False)
        for batch in pbar:
            imgs_q = batch["image"].to(self.device)
            auds = batch["audio_feat"].to(self.device)
            labels = batch["label"].to(self.device)
            
            # 1. 生成翻转图
            imgs_k = torch.flip(imgs_q, dims=[3]) 
            
            # 2. Query 前向传播 (计算梯度)
            z_v_q, recon_q = self.vis_model_q(imgs_q)
            # [核心保护] 镜像图也过 Query 编码器，强制要求其能重构，锁定视觉结构
            z_v_q_flip, recon_k_q = self.vis_model_q(imgs_k)
            z_a = self.aud_projector(auds)
            
            # 3. Key 前向传播 (动量更新)
            with torch.no_grad():
                self._momentum_update_key_encoder()
                z_v_k, _ = self.vis_model_k(imgs_k)
            
            # 4. 损失计算
            # (A) 对齐 Loss: Audio 同时与 Q 和 K 对齐
            all_z_v = torch.cat([z_v_q, z_v_k], dim=0)
            all_z_a = torch.cat([z_a, z_a], dim=0)
            all_labels = torch.cat([labels, labels], dim=0)
            loss_align = self.criterion_align(all_z_a, all_z_v, all_labels)
            
            # (B) 重构 Loss: 强制要求原图和镜像图都必须能还原回像素，防止特征坍塌
            loss_recon = self.criterion_recon(recon_q, imgs_q) + self.criterion_recon(recon_k_q, imgs_k)
            loss_recon_weighted = self.cfg.lambda_recon * loss_recon
            
            # (C) 显式一致性 Loss: 强制镜像后的特征空间必须自洽
            loss_consist = self.cfg.lambda_consist * (1.0 - F.cosine_similarity(z_v_q, z_v_k).mean())
            
            loss = loss_align + loss_recon_weighted + loss_consist
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 统计
            with torch.no_grad():
                v_norm = F.normalize(z_v_q, dim=-1)
                a_norm = F.normalize(z_a, dim=-1)
                cosine_sim = (v_norm * a_norm).sum(dim=-1).mean()
                sum_sim += cosine_sim.item()
                
            sum_loss += loss.item()
            sum_align += loss_align.item()
            sum_recon += loss_recon_weighted.item()
            
            pbar.set_postfix(Sim=f"{cosine_sim.item():.3f}", Recon=f"{loss_recon.item():.4f}")
            
        num_batches = len(loader)
        return {
            "total": sum_loss / num_batches,
            "align": sum_align / num_batches,
            "recon": sum_recon / num_batches,
            "similarity": sum_sim / num_batches 
        }

# ============================================================================
# 5. 执行函数
# ============================================================================
def main():
    cfg = Config()
    dataset = JointCollabDataset(cfg)
    
    if len(dataset) == 0:
        print("\n❌ 数据匹配失败")
        return

    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    from src.models.Mapping_network import LipAE, AudioProjector
    trainer = Trainer(cfg, LipAE(768), AudioProjector(768))

    print(f"\n🚀 开始 Safe-MoCo 训练 | 285K 满载运行中")
    print(f"策略: 双路重构锚点 + 镜像一致性约束，防止视觉坍塌")
    print(f"{'Epoch':<8} | {'Total Loss':<12} | {'Align (↓)':<12} | {'Recon*λ':<12} | {'Sim (↑)':<10}")
    print("-" * 75)

    for epoch in range(cfg.num_epochs):
        m = trainer.train_epoch(loader, epoch)
        
        print(f"E{epoch+1:04d}   "
              f"| {m['total']:<12.6f} "
              f"| {m['align']:<12.6f} "
              f"| {m['recon']:<12.6f} "
              f"| {m['similarity']:<10.4f}")
        
        if (epoch + 1) % cfg.save_every_n_epochs == 0:
            torch.save({
                "vis_q": trainer.vis_model_q.state_dict(),
                "vis_k": trainer.vis_model_k.state_dict(),
                "aud": trainer.aud_projector.state_dict()
            }, cfg.ckpt_dir / f"checkpoint_e{epoch+1}.pth")

if __name__ == "__main__":
    main()