import os
import re
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from tqdm import tqdm
import numpy as np
from PIL import Image
from pathlib import Path

# 从项目路径导入模型
# 确保 LipAE 包含 encoder 和 decoder 属性，且 decoder 输出 96x96
from src.models.Mapping_network import LipAE, AudioProjector

# ==============================================================================
# 1. 训练配置中心
# ==============================================================================
class Config:
    # 路径配置
    ROOT_DIR = Path.cwd() 
    IMAGE_ROOT = ROOT_DIR / "data" / "processed" / "Image"
    AUDIO_ROOT = ROOT_DIR / "data" / "processed" / "features"
    LABEL_PATH = ROOT_DIR / "audio_labels_aligned.npy"
    ORDER_PATH = ROOT_DIR / "image_list_order.txt"
    SAVE_DIR = ROOT_DIR / "checkpoints" / "collab_v1"
    
    # 训练超参数
    BATCH_SIZE = 128      # 对应你看到的 212 步 (27070 / 128)
    EPOCHS = 1000
    VAL_SPLIT = 0.2       
    
    # 差异化学习率 (Image 大步走，Audio 小步挪)
    VIS_LR = 1e-4
    AUD_LR = 1e-5
    WEIGHT_DECAY = 1e-2
    
    # 损失平衡
    TEMP = 0.07            # InfoNCE 温度参数
    ALIGN_W = 1.0         # 对齐损权重
    RECON_W = 5.0       # 强化重构权重，确保像素清晰度

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# 2. 对称式监督对比损失
# ==============================================================================
class SymmetricSupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_a, z_v, labels):
        # L2 归一化是形成“语义团子”的关键
        z_a, z_v = F.normalize(z_a, dim=-1), F.normalize(z_v, dim=-1)
        
        logits_a2v = torch.matmul(z_a, z_v.T) / self.temperature
        logits_v2a = torch.matmul(z_v, z_a.T) / self.temperature
        
        # 构造正样本掩码：同簇 ID 视为正样本
        mask = torch.eq(labels.view(-1, 1), labels.view(1, -1)).float().to(z_a.device)
        
        loss_a2v = self.compute_loss(logits_a2v, mask)
        loss_v2a = self.compute_loss(logits_v2a, mask)
        return (loss_a2v + loss_v2a) / 2

    def compute_loss(self, logits, mask):
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()
        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        
        mask_pos_count = torch.clamp(mask.sum(1), min=1.0)
        return -(mask * log_prob).sum(1).div(mask_pos_count).mean()

# ==============================================================================
# 3. 联合加载 Dataset
# ==============================================================================
class JointCollabDataset(Dataset):
    def __init__(self, image_raw_root, audio_root, label_path, order_path):
        self.image_raw_root = Path(image_raw_root)
        self.audio_root = Path(audio_root)
        self.audio_map = {f.name: f for f in self.audio_root.rglob('*.npy')}
        self.cluster_labels = np.load(label_path)
        self.data_keys = []
        self.path_to_label = {}
        
        with open(order_path, "r") as f:
            for i, line in enumerate(f):
                base_name = Path(line.strip()).stem
                self.path_to_label[base_name] = self.cluster_labels[i]
                self.data_keys.append(base_name)

        self.transform = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
        ])

    def __len__(self): return len(self.data_keys)

    def __getitem__(self, idx):
        base_name = self.data_keys[idx]
        folder = base_name.split('_')[0] + "_roi"
        img_path = self.image_raw_root / folder / f"{base_name}.jpg"
        
        image = self.transform(Image.open(img_path).convert("RGB"))
        
        # 音频插值逻辑 (50Hz 特征对齐 30fps 视频)
        m = re.match(r"^(.*?)(?:_fx|_f)\d+", base_name)
        key = m.group(1)
        fx_search = re.search(r"_(?:fx|f)(\d+)", base_name)
        fx = int(fx_search.group(1)) if fx_search else 1
        
        aud_file = f"{key}_c.npy" if f"{key}_c.npy" in self.audio_map else f"{key}.npy"
        aud_feat = np.load(self.audio_map[aud_file]).astype(np.float32)
        
        pos = fx * (50.0 / 30.0) # 修正偏移
        audio_vec = aud_feat[min(int(pos), len(aud_feat)-1)]
        
        return {"image": image, "audio_feat": audio_vec, "label": int(self.path_to_label[base_name])}

# ==============================================================================
# 4. 训练主程序
# ==============================================================================
def train():
    cfg = Config()
    os.makedirs(cfg.SAVE_DIR, exist_ok=True)
    
    # 1. 模型初始化
    vis_model = LipAE(latent_dim=768).to(cfg.device)
    aud_projector = AudioProjector(dim=768).to(cfg.device)

    # 2. 差异化学习率优化器
    optimizer = optim.AdamW([
        {'params': vis_model.parameters(), 'lr': cfg.VIS_LR}, 
        {'params': aud_projector.parameters(), 'lr': cfg.AUD_LR}
    ], weight_decay=cfg.WEIGHT_DECAY)

    # 3. 损失函数
    criterion_align = SymmetricSupConLoss(temperature=cfg.TEMP).to(cfg.device)
    criterion_recon = nn.MSELoss()

    # 4. 数据划分
    full_dataset = JointCollabDataset(cfg.IMAGE_ROOT, cfg.AUDIO_ROOT, cfg.LABEL_PATH, cfg.ORDER_PATH)
    val_len = int(len(full_dataset) * cfg.VAL_SPLIT)
    train_dataset, val_dataset = random_split(full_dataset, [len(full_dataset)-val_len, val_len])
    
    # Batch Size 128 显著提高训练效率
    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=8)

    print(f"--- [协作训练启动] 样本数: {len(train_dataset)} | 步数: {len(train_loader)} ---")

    best_val_loss = float('inf')

    for epoch in range(cfg.EPOCHS):
        vis_model.train()
        aud_projector.train()
        
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{cfg.EPOCHS}]")
        for batch in pbar:
            # 统一使用 cfg.device 修复 NameError
            imgs = batch['image'].to(cfg.device)
            auds = batch['audio_feat'].to(cfg.device)
            labels = batch['label'].to(cfg.device)

            # 前向：视觉重构 + 音频投影
            z_v, recon_img = vis_model(imgs)
            z_a = aud_projector(auds)

            # 损失：对齐(1.0) + 重构(100.0)
            l_align = criterion_align(z_a, z_v, labels)
            l_recon = criterion_recon(recon_img, imgs)
            loss = cfg.ALIGN_W * l_align + cfg.RECON_W * l_recon

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_postfix({"Align": f"{l_align.item():.3f}", "Recon": f"{l_recon.item():.5f}"})

        # --- 验证循环 (不再崩溃) ---
        vis_model.eval()
        aud_projector.eval()
        val_align_loss = 0
        with torch.no_grad():
            for v_batch in val_loader:
                v_imgs = v_batch['image'].to(cfg.device)
                v_auds = v_batch['audio_feat'].to(cfg.device)
                v_labels = v_batch['label'].to(cfg.device)
                
                vz_v, _ = vis_model(v_imgs)
                vz_a = aud_projector(v_auds)
                val_align_loss += criterion_align(vz_a, vz_v, v_labels).item()
        
        avg_val_loss = val_align_loss / len(val_loader)
        print(f">> Epoch {epoch+1} Val Align Loss: {avg_val_loss:.4f}")

        # --- 最佳模型保存 (基于对齐度) ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'vis': vis_model.state_dict(),
                'aud': aud_projector.state_dict(),
                'val_loss': best_val_loss
            }, cfg.SAVE_DIR / "best_collab_model.pth")
            print(f"[*] 已保存当前最佳对齐模型")

        # 每 50 轮备份一次
        if (epoch + 1) % 50 == 0:
            torch.save({'vis': vis_model.state_dict(), 'aud': aud_projector.state_dict()}, 
                       cfg.SAVE_DIR / f"joint_collab_e{epoch+1}.pth")

if __name__ == "__main__":
    train()