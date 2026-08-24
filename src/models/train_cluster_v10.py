import os
import re
import sys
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
# 1. 配置管理 (移除了所有 Recon 权重)
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = 42
        
        # 路径配置
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        self.img_root = self.root_dir / "data/processed/Image"
        self.aud_root = self.root_dir / "data/processed/features"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"
        
        # 结果保存路径 - 标记为 v21_new_encoder
        self.ckpt_dir = Path("checkpoints/collab_v14_0303")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        
        # 训练超参数
        # 去掉 Decoder 后，如果显存充裕，建议尝试 2048 以获得更强的全局聚类效果
        self.batch_size = 1024  
        self.num_epochs = 500  # 纯对比学习可以跑更多轮数来精炼特征空间
        
        self.lr_vis = 1e-5   
        self.lr_aud = 3e-4
        self.weight_decay = 0.05
        
        self.temp = 0.1         # 温度系数：控制聚类边界的锐利程度
        self.save_every_n_epochs = 50

# ============================================================================
# 2. 数据集解析 (逻辑保持不变)
# ============================================================================
class JointCollabDataset(Dataset):
    def __init__(self, cfg: Config):
        self.image_root = cfg.img_root
        self.audio_root = cfg.aud_root
        
        print("🔍 Scanning audio features...")
        self.audio_map = {f.stem: f for f in self.audio_root.rglob("*.npy")}
        
        if not cfg.label_dict_path.exists():
            print(f"❌ Label file not found: {cfg.label_dict_path}")
            self.data_items = []
            return

        data_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
        self.data_items = []
        
        print("🔗 Matching dictionary keys to file system...")
        for file_key, label in tqdm(data_dict.items()):
            video_match = re.search(r'P(\d+_\d+)', file_key)
            frame_match = re.search(r'f(\d+)', file_key)
            
            if not video_match or not frame_match:
                continue
            
            video_id = f"P{video_match.group(1)}"
            subject_id = video_id.split('_')[0]
            frame_idx = frame_match.group(1)
            
            img_folder = self.image_root / f"{subject_id}_roi"
            possible_img_names = [f"{video_id}_f{frame_idx}.jpg", f"{video_id}_fx{frame_idx}.jpg"]
            
            img_path = next((img_folder / name for name in possible_img_names if (img_folder / name).exists()), None)
            aud_found = self.audio_map.get(video_id) or self.audio_map.get(f"{video_id}_c")
            
            if img_path and aud_found:
                self.data_items.append({
                    "img_path": img_path,
                    "audio_path": aud_found,
                    "frame_idx": int(frame_idx),
                    "label": int(label)
                })

        print(f"✅ Successfully matched {len(self.data_items)} samples.")
        self.transform = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data_items)

    def __getitem__(self, idx):
        item = self.data_items[idx]
        image = self.transform(Image.open(item["img_path"]).convert("RGB"))
        
        audio_feat = np.load(item["audio_path"]).astype(np.float32)
        pos = min(int(item["frame_idx"] * 5.0 / 3.0), len(audio_feat) - 1)
        audio_vec = audio_feat[pos]
        
        return {
            "image": image, 
            "audio_feat": torch.from_numpy(audio_vec), 
            "label": torch.tensor(item["label"], dtype=torch.long)
        }

# ============================================================================
# 3. 全局聚类对比损失 (Global Cluster Contrastive Loss)
# ============================================================================
class GlobalClusterContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_a, z_v, labels):
        # 1. 特征归一化 (投射到单位超球面上)
        z_a = F.normalize(z_a, dim=-1)
        z_v = F.normalize(z_v, dim=-1)
        
        # 2. 将 V 和 A 拼接到同一个全空间中
        features = torch.cat([z_v, z_a], dim=0) # [2*BatchSize, Dim]
        full_labels = torch.cat([labels, labels], dim=0)
        
        batch_size = features.shape[0]
        
        # 3. 计算全特征相似度矩阵 (2B x 2B)
        logits = torch.matmul(features, features.T) / self.temperature
        
        # 4. 构造 Label Mask (同类为 1)
        mask = torch.eq(full_labels.view(-1, 1), full_labels.view(1, -1)).float().to(z_a.device)
        logits_mask = 1 - torch.eye(batch_size, device=z_a.device)
        mask = mask * logits_mask 
        
        # 5. 为了数值稳定性
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()
        
        # 6. 计算对比损失
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        
        # 对正样本覆盖处求平均
        mean_log_prob_pos = (mask * log_prob).sum(1) / torch.clamp(mask.sum(1), min=1.0)
        
        return -mean_log_prob_pos.mean()

# ============================================================================
# 4. Trainer (纯编码器版本)
# ============================================================================
class Trainer:
    def __init__(self, cfg: Config, vis_encoder, aud_projector):
        self.cfg = cfg
        self.vis_model = vis_encoder.to(cfg.device)
        self.aud_projector = aud_projector.to(cfg.device)
        
        self.optimizer = optim.AdamW([
            {"params": self.vis_model.parameters(), "lr": cfg.lr_vis},
            {"params": self.aud_projector.parameters(), "lr": cfg.lr_aud},
        ], weight_decay=cfg.weight_decay)
        
        # 仅使用对齐损失
        self.criterion = GlobalClusterContrastiveLoss(temperature=cfg.temp).to(cfg.device)

    def train_epoch(self, loader, epoch):
        self.vis_model.train()
        self.aud_projector.train()
        
        sum_loss, sum_sim = 0.0, 0.0
        pbar = tqdm(loader, desc=f"Epoch [{epoch+1}]", leave=False)
        
        for batch in pbar:
            imgs = batch["image"].to(self.cfg.device)
            auds = batch["audio_feat"].to(self.cfg.device)
            labels = batch["label"].to(self.cfg.device)
            
            # Forward: 此时 z_v 获取的是特征，recon 为 None（不产生梯度）
            z_v, _ = self.vis_model(imgs)
            z_a = self.aud_projector(auds)
            
            # Loss 计算 (只有聚类对齐)
            loss = self.criterion(z_a, z_v, labels)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 统计
            with torch.no_grad():
                v_n = F.normalize(z_v, dim=-1)
                a_n = F.normalize(z_a, dim=-1)
                cosine_sim = (v_n * a_n).sum(dim=-1).mean()
                sum_sim += cosine_sim.item()
            
            sum_loss += loss.item()
            pbar.set_postfix(Loss=f"{loss.item():.4f}", Sim=f"{cosine_sim.item():.3f}")
            
        num_batches = len(loader)
        return {
            "total": sum_loss / num_batches,
            "similarity": sum_sim / num_batches
        }

# ============================================================================
# 5. 执行函数
# ============================================================================
def main():
    cfg = Config()
    dataset = JointCollabDataset(cfg)
    
    if len(dataset) == 0:
        return

    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=4, drop_last=True)

    # 动态添加路径以寻找 src
    project_root = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "test" else Path(__file__).resolve().parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
        
    # --- 调用你刚存好的 Mapping_network_new ---
    from src.models.Mapping_network_new import LipAE, AudioProjector
    
    trainer = Trainer(cfg, LipAE(768), AudioProjector(768))

    print(f"🚀 全新 Encoder-Only 模式启动 | 目标: 极致聚类特征提取")
    print(f"{'Epoch':<8} | {'Contrastive Loss':<20} | {'Cosine Sim (A-V)':<15}")
    print("-" * 55)

    for epoch in range(cfg.num_epochs):
        m = trainer.train_epoch(loader, epoch)
        
        print(f"E{epoch+1:04d}   "
              f"| {m['total']:<20.6f} "
              f"| {m['similarity']:<15.4f}")
        
        if (epoch + 1) % cfg.save_every_n_epochs == 0:
            torch.save({
                "vis_state_dict": trainer.vis_model.state_dict(), 
                "aud_state_dict": trainer.aud_projector.state_dict(),
                "epoch": epoch + 1
            }, cfg.ckpt_dir / f"new_encoder_e{epoch+1}.pth")

if __name__ == "__main__":
    main()