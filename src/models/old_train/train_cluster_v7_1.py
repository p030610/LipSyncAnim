import os
import re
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
# 1. 设置管理 (Config)
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = 42
        
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        self.img_root = self.root_dir / "data/processed/Image"
        self.aud_root = self.root_dir / "data/processed/features"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"
        
        self.ckpt_dir = Path("checkpoints/collab_v33_final")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        
        self.batch_size = 512
        self.num_epochs = 10000
        
        # --- 学习率设置 ---
        self.lr_vis = 1e-4
        self.lr_aud = 3e-4
        self.lr_center = 5e-4  # 新增: Center Loss 的学习率通常可以比骨干网络略大
        self.weight_decay = 0.05
        
        # --- 损失函数超参 ---
        self.temp = 0.1
        self.lambda_recon = 1.0  
        self.lambda_center = 0.05 # 新增: Center Loss 的权重 (需要根据实际量级微调, 0.01~0.1 常见)
        self.num_classes = 30    # ⚠️修改点: 请务必改成你数据集中真实的类别总数 (如情感类别数或说话人ID数)
        self.feature_dim = 768    # 特征维度
        
        self.save_every_n_epochs = 50

# ============================================================================
# 2. 数据集解析 (Dataset)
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
            
            possible_img_names = [
                f"{video_id}_f{frame_idx}.jpg",
                f"{video_id}_fx{frame_idx}.jpg"
            ]
            
            img_path = None
            for name in possible_img_names:
                temp_path = img_folder / name
                if temp_path.exists():
                    img_path = temp_path
                    break
            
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
        pos = int(item["frame_idx"] * 5.0 / 3.0)
        pos = min(pos, len(audio_feat) - 1)
        audio_vec = audio_feat[pos]
        
        return {
            "image": image, 
            "audio_feat": torch.from_numpy(audio_vec), 
            "label": torch.tensor(item["label"], dtype=torch.long)
        }

# ============================================================================
# 3. 损失函数 (Loss Functions)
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

# ==========================================
# 🚀 新增: Center Loss (Prototype Loss) 模块
# ==========================================
class CenterLoss(nn.Module):
    """
    通过维护各类别的中心点，惩罚特征与自身类别中心的欧氏距离，
    从而将同类样本的分布半径“压紧”。
    """
    def __init__(self, num_classes, feat_dim):
        super(CenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        # 初始化各类别中心 (Prototype)
        self.centers = nn.Parameter(torch.randn(self.num_classes, self.feat_dim))

    def forward(self, x, labels):
        # x: [batch_size, feat_dim]
        # labels: [batch_size]
        batch_size = x.size(0)
        
        # 为了稳定，通常计算 L2 距离时先将特征归一化，使得特征与 SupCon 空间对齐
        x_norm = F.normalize(x, dim=-1)
        centers_norm = F.normalize(self.centers, dim=-1)
        
        # 提取当前 Batch 对应的类别中心
        centers_batch = centers_norm.index_select(0, labels)
        
        # 计算特征与类中心的 MSE / 欧氏距离平方
        loss = (x_norm - centers_batch).pow(2).sum() / 2.0 / batch_size
        return loss

# ============================================================================
# 4. 训练器 (Trainer)
# ============================================================================
class Trainer:
    def __init__(self, cfg: Config, vis_model, aud_projector):
        self.cfg = cfg
        self.vis_model = vis_model.to(cfg.device)
        self.aud_projector = aud_projector.to(cfg.device)
        
        # 实例化损失函数
        self.criterion_align = SymmetricSupConLoss(temperature=cfg.temp).to(cfg.device)
        self.criterion_recon = nn.MSELoss()
        # 🚀 新增: 实例化 CenterLoss
        self.criterion_center = CenterLoss(num_classes=cfg.num_classes, feat_dim=cfg.feature_dim).to(cfg.device)

        # 🚀 将 CenterLoss 的类中心参数也加入优化器，随网络一起更新
        self.optimizer = optim.AdamW([
            {"params": self.vis_model.parameters(), "lr": cfg.lr_vis},
            {"params": self.aud_projector.parameters(), "lr": cfg.lr_aud},
            {"params": self.criterion_center.parameters(), "lr": cfg.lr_center}
        ], weight_decay=cfg.weight_decay)

    def train_epoch(self, loader, epoch):
        self.vis_model.train()
        self.aud_projector.train()
        
        sum_loss = 0.0
        sum_align = 0.0
        sum_recon = 0.0
        sum_center = 0.0 # 统计中心损失
        sum_sim = 0.0  
        
        pbar = tqdm(loader, desc=f"Epoch [{epoch+1}]", leave=False)
        for batch in pbar:
            imgs = batch["image"].to(self.cfg.device)
            auds = batch["audio_feat"].to(self.cfg.device)
            labels = batch["label"].to(self.cfg.device)
            
            # Forward
            z_v, recon_img = self.vis_model(imgs)
            z_a = self.aud_projector(auds)
            
            with torch.no_grad():
                v_norm = F.normalize(z_v, dim=-1)
                a_norm = F.normalize(z_a, dim=-1)
                cosine_sim = (v_norm * a_norm).sum(dim=-1).mean()
                sum_sim += cosine_sim.item()

            # Loss 计算
            loss_align = self.criterion_align(z_a, z_v, labels)
            loss_recon_weighted = self.cfg.lambda_recon * self.criterion_recon(recon_img, imgs)
            
            # 🚀 计算 Center Loss (同时约束视频和音频向同一个类中心靠拢)
            loss_center_v = self.criterion_center(z_v, labels)
            loss_center_a = self.criterion_center(z_a, labels)
            loss_center_weighted = self.cfg.lambda_center * (loss_center_v + loss_center_a)
            
            # 总 Loss
            loss = loss_align + loss_recon_weighted + loss_center_weighted
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            sum_loss += loss.item()
            sum_align += loss_align.item()
            sum_recon += loss_recon_weighted.item()
            sum_center += loss_center_weighted.item()
            
            pbar.set_postfix(Sim=f"{cosine_sim.item():.3f}", Algn=f"{loss_align.item():.3f}", Cntr=f"{loss_center_weighted.item():.3f}")
            
        num_batches = len(loader)
        return {
            "total": sum_loss / num_batches,
            "align": sum_align / num_batches,
            "recon": sum_recon / num_batches,
            "center": sum_center / num_batches, 
            "similarity": sum_sim / num_batches  
        }

# ============================================================================
# 5. 执行主函数 (Main)
# ============================================================================
def main():
    cfg = Config()
    dataset = JointCollabDataset(cfg)
    
    if len(dataset) == 0:
        print("\n❌ 数据匹配失败")
        return

    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=4)

    # 假设你的 src 路径能正确导入
    from src.models.Mapping_network import LipAE, AudioProjector
    trainer = Trainer(cfg, LipAE(cfg.feature_dim), AudioProjector(cfg.feature_dim))

    print(f"🚀 开始训练 | 引入 CenterLoss 压紧类内半径")
    # 更新表头
    print(f"{'Epoch':<6} | {'Total Loss':<10} | {'Align(↓)':<9} | {'Recon*λ':<9} | {'Center(↓)':<9} | {'Sim (↑)':<7}")
    print("-" * 70)

    for epoch in range(cfg.num_epochs):
        m = trainer.train_epoch(loader, epoch)
        
        # 打印包含 Center Loss 的日志
        print(f"E{epoch+1:04d} "
              f"| {m['total']:<10.5f} "
              f"| {m['align']:<9.5f} "
              f"| {m['recon']:<9.5f} "
              f"| {m['center']:<9.5f} "
              f"| {m['similarity']:<7.4f}")
        
        if (epoch + 1) % cfg.save_every_n_epochs == 0:
            # 也可以选择把 center 点保存下来，用于推理或可视化
            state_dict = {
                "vis": trainer.vis_model.state_dict(), 
                "aud": trainer.aud_projector.state_dict(),
                "centers": trainer.criterion_center.state_dict()
            }
            torch.save(state_dict, cfg.ckpt_dir / f"checkpoint_e{epoch+1}.pth")

if __name__ == "__main__":
    main()