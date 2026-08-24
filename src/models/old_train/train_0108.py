import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, Dataset
from tqdm import tqdm
import os
import numpy as np
from pathlib import Path
import random
import re

from src.models.Mapping_network import AudioProjector

# ==============================================================================
# 1. 损失函数：监督对比损失 (Supervised InfoNCE)
# ==============================================================================
class SupervisedInfoNCE(nn.Module):
    """
    实现“同簇为正，异簇为负”：同一 Batch 内 label 相同的样本互为正样本。
    """
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, queries, keys, labels):
        # 归一化特征
        queries = F.normalize(queries, dim=-1)
        keys = F.normalize(keys, dim=-1)
        
        # 计算相似度矩阵 (B, B)
        logits = torch.matmul(queries, keys.T) / self.temperature
        
        # 构造正样本掩码：同一 Batch 内 Label 相同的矩阵位置为 1
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(queries.device)
        
        # 为了数值稳定性，减去每行最大值
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()
        
        # 计算 Log-Softmax
        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        
        # 计算正样本对的平均 log-likelihood
        mask_pos_count = mask.sum(1)
        mask_pos_count = torch.where(mask_pos_count > 0, mask_pos_count, torch.ones_like(mask_pos_count))
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_count
        
        return -mean_log_prob_pos.mean()

# ==============================================================================
# 2. 增强型 Dataset (支持子目录递归与簇标签)
# ==============================================================================
class ClusteredImageAudioDataset(Dataset):
    def __init__(self, image_root, audio_root, label_path, order_path, use_precomputed=True):
        self.image_root = os.path.abspath(image_root)
        self.audio_root = os.path.abspath(audio_root)
        self.use_precomputed = use_precomputed
        
        # A. 递归扫描音频子目录 (处理 P8_16khz/xxx.npy 结构)
        print(f"--- [Init] 正在建立音频递归索引: {self.audio_root}")
        self.audio_full_map = {}
        for root, _, files in os.walk(self.audio_root):
            for f in files:
                if f.endswith('.npy'):
                    self.audio_full_map[f] = os.path.join(root, f)

        # B. 加载 1:1 对齐的簇标签与映射
        self.cluster_labels = np.load(label_path)
        self.path_to_label = {}
        with open(order_path, "r") as f:
            for i, line in enumerate(f):
                self.path_to_label[line.strip()] = self.cluster_labels[i]

        # C. 视频级分组，用于平衡采样
        self.video_dict = {}
        for path in self.path_to_label.keys():
            base = os.path.basename(path)
            m = re.match(r"^(.*?)(?:_fx|_f)\d+", base)
            if m:
                key = m.group(1)
                if key not in self.video_dict: self.video_dict[key] = []
                self.video_dict[key].append(path)
        
        self.keys = sorted(list(self.video_dict.keys()))
        self.audio_cache = {}

    def _get_interpolated_audio(self, audio_feat, fx):
        """音频 5/3 插值"""
        pos = fx * 5.0 / 3.0
        idx_low = int(np.floor(pos))
        idx_high = int(np.ceil(pos))
        alpha = pos - idx_low
        T = audio_feat.shape[0]
        idx_low = min(idx_low, T - 1)
        idx_high = min(idx_high, T - 1)
        return (1 - alpha) * audio_feat[idx_low] + alpha * audio_feat[idx_high]

    def __len__(self):
        return len(self.path_to_label)

    def __getitem__(self, idx):
        # 平衡采样
        video_key = self.keys[idx % len(self.keys)]
        data_path = random.choice(self.video_dict[video_key])
        
        # 解析 Fx
        base = os.path.basename(data_path)
        fx_match = re.search(r"_(?:fx|f)(\d+)", base)
        fx = int(fx_match.group(1)) if fx_match else 0
        
        # 1. 图像特征
        image_data = torch.load(data_path).float().squeeze()
        
        # 2. 音频特征 (递归检索)
        target_name = f"{video_key}_c.npy"
        if target_name not in self.audio_full_map:
            target_name = f"{video_key}.npy"
            
        audio_path = self.audio_full_map[target_name]
        if audio_path not in self.audio_cache:
            self.audio_cache[audio_path] = torch.from_numpy(np.load(audio_path).astype(np.float32))
        
        sampled_audio = self._get_interpolated_audio(self.audio_cache[audio_path], fx)
        
        # 3. 簇标签
        label = self.path_to_label[data_path]

        return {
            "image": image_data,
            "audio_feat": sampled_audio,
            "label": int(label)
        }

# ==============================================================================
# 3. 核心评估指标 (同步 train.py)
# ==============================================================================

@torch.no_grad()
def evaluate_alignment_metrics(model, val_loader, device):
    model.eval()
    all_preds, all_targets = [], []
    
    for batch in val_loader:
        aud_feats = batch['audio_feat'].to(device)
        target_feats = batch['image'].to(device)
        
        pred_feats = model(aud_feats)
        all_preds.append(F.normalize(pred_feats, p=2, dim=-1))
        all_targets.append(F.normalize(target_feats, p=2, dim=-1))
    
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    sim_matrix = torch.matmul(all_preds, all_targets.T)
    _, indices = torch.sort(sim_matrix, dim=1, descending=True)
    targets = torch.arange(all_preds.size(0), device=device).view(-1, 1)
    
    r1 = (indices[:, :1] == targets).any(dim=1).float().mean().item()
    r5 = (indices[:, :5] == targets).any(dim=1).float().mean().item()
    r10 = (indices[:, :10] == targets).any(dim=1).float().mean().item()
    
    ranks = (indices == targets).nonzero(as_tuple=True)[1] + 1
    med_r = ranks.median().item()
    
    return {"R1": r1, "R5": r5, "R10": r10, "MedR": med_r}

# ==============================================================================
# 4. 训练流程 (同步 train.py 风格)
# ==============================================================================

def train():
    # --- A. 路径配置 ---
    ROOT_DIR = Path(__file__).resolve().parent.parent.parent
    FEAT_DIR = ROOT_DIR / "data" / "processed" / "Image_features_768"
    AUD_DIR = ROOT_DIR / "data" / "processed" / "features"
    LABEL_PATH = ROOT_DIR / "audio_labels_aligned.npy"
    ORDER_PATH = ROOT_DIR / "image_list_order.txt"
    SAVE_DIR = ROOT_DIR / "checkpoints" / "audio_visual_cluster_alignment"
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- B. 超参数 (同步 train.py) ---
    batch_size = 128
    epochs = 1000
    lr = 1e-4
    val_split = 0.1
    patience = 60
    mse_weight = 0
    
    # --- C. 数据加载 ---
    full_dataset = ClusteredImageAudioDataset(
        str(FEAT_DIR), str(AUD_DIR), str(LABEL_PATH), str(ORDER_PATH)
    )
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    # --- D. 模型与损失函数 ---
    model = AudioProjector(dim=768).to(device)
    criterion_supcon = SupervisedInfoNCE(temperature=0.05).to(device)
    criterion_mse = nn.MSELoss()
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # --- E. 训练循环 ---
    best_r10 = 0.0
    epochs_no_improve = 0

    print(f"--- 监督对比对齐训练启动 | 样本数: {len(full_dataset)} | 模式: 同簇为正 ---")

    for epoch in range(epochs):
        model.train()
        train_loss_accum = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]", leave=False)
        for batch in pbar:
            target_feats = batch['image'].to(device)
            aud_feats = batch['audio_feat'].to(device)
            cluster_labels = batch['label'].to(device)

            pred_feats = model(aud_feats)

            # 计算损失
            loss_nce = criterion_supcon(pred_feats, target_feats, cluster_labels)
            loss_mse = criterion_mse(F.normalize(pred_feats, dim=-1), F.normalize(target_feats, dim=-1))
            loss = loss_nce + mse_weight * loss_mse

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss_accum += loss.item()
            pbar.set_postfix({"NCE": f"{loss_nce.item():.3f}", "MSE": f"{loss_mse.item():.4f}"})

        # --- F. 验证与日志 ---
        metrics = evaluate_alignment_metrics(model, val_loader, device)
        scheduler.step()

        avg_loss = train_loss_accum / len(train_loader)
        print(f"Epoch {epoch+1:03d} | Loss: {avg_loss:.4f} | R@10: {metrics['R10']:.2%} | MedR: {metrics['MedR']:.1f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

        # --- G. 早停与存档 (基于 R@10) ---
        if metrics['R10'] > best_r10:
            best_r10 = metrics['R10']
            epochs_no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'metrics': metrics
            }, SAVE_DIR / "best_model_clustered.pth")
            print(f"--> New Best R@10: {best_r10:.2%} (MedR: {metrics['MedR']})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}. Best R@10: {best_r10:.2%}")
                break

    print(f"Training Complete. Best R@10: {best_r10:.2%}")

if __name__ == "__main__":
    train()