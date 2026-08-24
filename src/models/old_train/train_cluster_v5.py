import os
import re
import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from tqdm import tqdm
from PIL import Image

# 假设模型已经在 src.models 中定义
# from src.models.Mapping_network import LipAE, AudioProjector

# ============================================================================
# 1. 配置管理 (Configuration)
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = 42
        
        # 路径配置
        self.root_dir = Path(__file__).resolve().parent.parent.parent
        self.img_root = self.root_dir / "data/processed/Image"
        self.aud_root = self.root_dir / "data/processed/features"
        #self.label_path = "./cluster_w/npca_32.npy"
        #self.order_path = "./cluster_w/npca_32.txt"
        self.label_path = "Pca256_K64_layer6_nn.npy"
        self.order_path = "Pca256_K64_layer6_nn.txt"
        self.ckpt_dir = Path("checkpoints/collab_Pca256_K64_layer6_nn")
        
        # 训练参数
        self.batch_size = 128
        self.num_epochs = 1000
        self.lr_vis = 3e-4
        self.lr_aud = 1e-4
        self.weight_decay = 0.05
        self.temp = 0.1
        self.lambda_recon = 1.0  
        
        # 验证/保存策略
        self.val_split = 0.1
        self.save_every_n_epochs = 20
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 2. 核心组件 (Loss & Dataset)
# ============================================================================
class SymmetricSupConLoss(nn.Module):
    """对称监督对比损失"""
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_a, z_v, labels):
        z_a = F.normalize(z_a, dim=-1)
        z_v = F.normalize(z_v, dim=-1)

        logits_a2v = torch.matmul(z_a, z_v.T) / self.temperature
        logits_v2a = torch.matmul(z_v, z_a.T) / self.temperature

        mask = torch.eq(labels.view(-1, 1), labels.view(1, -1)).float().to(z_a.device)

        loss_a2v = self._compute_loss(logits_a2v, mask)
        loss_v2a = self._compute_loss(logits_v2a, mask)
        return 0.5 * (loss_a2v + loss_v2a)

    def _compute_loss(self, logits, mask):
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()
        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        
        pos_count = torch.clamp(mask.sum(1), min=1.0)
        loss = -(mask * log_prob).sum(1) / pos_count
        return loss.mean()

class JointCollabDataset(Dataset):
    """联合图像音频数据集"""
    def __init__(self, cfg: Config):
        self.image_root = cfg.img_root
        self.audio_root = cfg.aud_root
        self.audio_map = {f.name: f for f in self.audio_root.rglob("*.npy")}
        self.cluster_labels = np.load(cfg.label_path)
        
        self.data_keys = []
        self.key_to_label = {}
        with open(cfg.order_path, "r") as f:
            for i, line in enumerate(f):
                key = Path(line.strip()).stem
                self.data_keys.append(key)
                self.key_to_label[key] = int(self.cluster_labels[i])

        self.transform = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data_keys)

    def __getitem__(self, idx):
        base_name = self.data_keys[idx]
        # 加载图像
        folder = f"{base_name.split('_')[0]}_roi"
        img_path = self.image_root / folder / f"{base_name}.jpg"
        image = self.transform(Image.open(img_path).convert("RGB"))

        # 加载音频 (5/3 采样对齐)
        m = re.match(r"^(.*?)(?:_fx|_f)\d+", base_name)
        key = m.group(1)
        fx = int(re.search(r"_(?:fx|f)(\d+)", base_name).group(1))
        audio_file = f"{key}_c.npy" if f"{key}_c.npy" in self.audio_map else f"{key}.npy"
        
        audio_feat = np.load(self.audio_map[audio_file]).astype(np.float32)
        pos = int(fx * 5.0 / 3.0)
        audio_vec = audio_feat[min(pos, len(audio_feat) - 1)]

        return {
            "image": image,
            "audio_feat": audio_vec,
            "label": self.key_to_label[base_name],
        }

# ============================================================================
# 3. 训练器 (Trainer)
# ============================================================================
class Trainer:
    def __init__(self, cfg: Config, vis_model, aud_projector):
        self.cfg = cfg
        self.vis_model = vis_model.to(cfg.device)
        self.aud_projector = aud_projector.to(cfg.device)
        
        self.optimizer = optim.AdamW([
            {"params": self.vis_model.parameters(), "lr": cfg.lr_vis},
            {"params": self.aud_projector.parameters(), "lr": cfg.lr_aud},
        ], weight_decay=cfg.weight_decay)

        self.criterion_align = SymmetricSupConLoss(temperature=cfg.temp).to(cfg.device)
        self.criterion_recon = nn.MSELoss()
        
        self.best_loss = float('inf')

    def save_checkpoint(self, epoch, current_loss, is_best=False):
        state = {
            "epoch": epoch,
            "vis_state_dict": self.vis_model.state_dict(),
            "aud_state_dict": self.aud_projector.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "loss": current_loss,
        }
        
        # 保存最新模型
        latest_path = self.cfg.ckpt_dir / "latest_model.pth"
        torch.save(state, latest_path)
        
        # 定期保存
        if (epoch + 1) % self.cfg.save_every_n_epochs == 0:
            periodic_path = self.cfg.ckpt_dir / f"checkpoint_e{epoch+1}.pth"
            torch.save(state, periodic_path)

        # 保存最优模型
        if is_best:
            self.best_loss = current_loss
            best_path = self.cfg.ckpt_dir / "best_model.pth"
            torch.save(state, best_path)
            print(f" >>> [Best Model Saved] Epoch {epoch+1} with Loss: {current_loss:.6f}")

    def train_epoch(self, loader, epoch):
        self.vis_model.train()
        self.aud_projector.train()
        
        total_loss = 0
        pbar = tqdm(loader, desc=f"Epoch [{epoch + 1:03d}]", leave=False)
        
        for batch in pbar:
            imgs = batch["image"].to(self.cfg.device)
            auds = batch["audio_feat"].to(self.cfg.device)
            labels = batch["label"].to(self.cfg.device)

            z_v, recon_img = self.vis_model(imgs)
            z_a = self.aud_projector(auds)

            loss_align = self.criterion_align(z_a, z_v, labels)
            loss_recon = self.criterion_recon(recon_img, imgs)
            loss = loss_align + self.cfg.lambda_recon * loss_recon

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(Align=f"{loss_align.item():.3f}", Recon=f"{loss_recon.item():.4f}")
            
        return total_loss / len(loader)

    # 验证逻辑可以根据需要扩展
    @torch.no_grad()
    def validate(self, loader):
        self.vis_model.eval()
        self.aud_projector.eval()
        val_loss = 0
        for batch in loader:
            imgs, auds, labels = batch["image"].to(self.cfg.device), batch["audio_feat"].to(self.cfg.device), batch["label"].to(self.cfg.device)
            z_v, recon_img = self.vis_model(imgs)
            z_a = self.aud_projector(auds)
            loss = self.criterion_align(z_a, z_v, labels) + self.cfg.lambda_recon * self.criterion_recon(recon_img, imgs)
            val_loss += loss.item()
        return val_loss / len(loader)

# ============================================================================
# 4. 执行入口 (Main)
# ============================================================================
def main():
    cfg = Config()
    
    # 数据准备 (包含简单的训练/验证切分)
    full_dataset = JointCollabDataset(cfg)
    train_size = int((1 - cfg.val_split) * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=4)

    # 模型初始化 (此处需替换为实际模型导入)
    # vis_model = LipAE(latent_dim=768)
    # aud_projector = AudioProjector(dim=768)
    
    # 示例占位
    from src.models.Mapping_network import LipAE, AudioProjector
    trainer = Trainer(cfg, LipAE(768), AudioProjector(768))

    print(f"Starting training on {cfg.device} | Recon Weight: {cfg.lambda_recon}")

    for epoch in range(cfg.num_epochs):
        train_loss = trainer.train_epoch(train_loader, epoch)
        val_loss = trainer.validate(val_loader)
        
        print(f"Epoch {epoch+1:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # 最优保存策略：基于验证集总损失
        is_best = val_loss < trainer.best_loss
        trainer.save_checkpoint(epoch, val_loss, is_best=is_best)

if __name__ == "__main__":
    main()