import os
import sys
import re
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==============================================================================
# 0. 环境路径修复 (解决 src 导入问题)
# ==============================================================================
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# ==============================================================================
# 1. 模型定义 (保持与训练时一致)
# ==============================================================================
class LipAE(nn.Module):
    def __init__(self, latent_dim=768):
        super().__init__()
        res = models.resnet18(weights=None)
        res.fc = nn.Linear(512, latent_dim)
        self.encoder = res
    def forward(self, x):
        return self.encoder(x)

class AudioProjector(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 1024), 
            nn.BatchNorm1d(1024), 
            nn.ReLU(), 
            nn.Linear(1024, dim)
        )
    def forward(self, x):
        return self.net(x)

# ==============================================================================
# 2. 配置与路径
# ==============================================================================
class EvalConfig:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 权重路径 (根据你的训练脚本保存位置)
    JOINT_CKPT = Path("/home/ser/Wav2vec2.0/checkpoints/collab_v7_final/checkpoint_e1000.pth") 
    
    # 数据路径
    IMG_ROOT = Path("/home/ser/Wav2vec2.0/data/processed/Image")
    AUD_ROOT = Path("/home/ser/Wav2vec2.0/data/processed/features")
    LABEL_DICT = Path("/home/ser/Wav2vec2.0/contrastive_pair/final_all_labels.npy")
    
    # 可视化参数
    SAMPLE_SIZE = 30000  # t-SNE 跑全量 2.3w 个点太慢，建议先选 1000-2000 个点看分布
    OUTPUT_IMG = "global_collab_alignment_eval.png"

# ==============================================================================
# 3. 核心运行逻辑
# ==============================================================================
def run_evaluation():
    cfg = EvalConfig()
    print(f"--- 正在加载模型: {cfg.JOINT_CKPT.name} ---")

    # 1. 初始化模型并加载权重
    vis_model = LipAE(768).to(cfg.device)
    aud_projector = AudioProjector(768).to(cfg.device)
    
    if not cfg.JOINT_CKPT.exists():
        print(f"[Error] 找不到权重文件: {cfg.JOINT_CKPT}")
        return

    ckpt = torch.load(cfg.JOINT_CKPT, map_location=cfg.device)
    
    # 智能匹配权重键值
    vis_model.load_state_dict(ckpt.get('vis_state_dict', ckpt.get('vis', {})), strict=False)
    aud_projector.load_state_dict(ckpt.get('aud_state_dict', ckpt.get('aud', {})), strict=False)
    
    vis_model.eval()
    aud_projector.eval()

    # 2. 加载字典数据
    data_dict = np.load(cfg.LABEL_DICT, allow_pickle=True).item()
    all_keys = list(data_dict.keys())
    
    # 随机采样一部分数据进行可视化
    if len(all_keys) > cfg.SAMPLE_SIZE:
        import random
        random.seed(42)
        selected_keys = random.sample(all_keys, cfg.SAMPLE_SIZE)
    else:
        selected_keys = all_keys

    # 预扫描音频文件夹
    print("正在扫描音频文件索引...")
    audio_map = {f.name: f for f in cfg.AUD_ROOT.rglob("*.npy")}

    # 3. 提取特征
    z_v_all, z_a_all, colors = [], [], []
    v_transform = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])

    print(f"正在为 {len(selected_keys)} 个样本提取特征...")
    for file_key in tqdm(selected_keys):
        # 解析路径 (保持与训练代码逻辑一致)
        match = re.search(r'(P\d+_\d+)/(crop_f\d+)', file_key)
        if not match: continue
        
        video_id = match.group(1)
        frame_part = match.group(2)
        subject_id = video_id.split('_')[0]
        frame_idx = re.search(r'f(\d+)', frame_part).group(1)
        
        # 匹配图片
        img_folder = f"{subject_id}_roi"
        img_filename = f"{video_id}_f{frame_idx}.jpg"
        img_path = cfg.IMG_ROOT / img_folder / img_filename
        if not img_path.exists():
            img_path = cfg.IMG_ROOT / img_folder / f"{video_id}_fx{frame_idx}.jpg"
        
        # 匹配音频
        aud_found = None
        for aud_name in [f"{video_id}.npy", f"{video_id}_c.npy"]:
            if aud_name in audio_map:
                aud_found = audio_map[aud_name]
                break
        
        if img_path.exists() and aud_found:
            with torch.no_grad():
                # 视觉特征
                img_t = v_transform(Image.open(img_path).convert("RGB")).unsqueeze(0).to(cfg.device)
                zv = F.normalize(vis_model(img_t), dim=-1).cpu().numpy().flatten()
                
                # 音频特征
                aud_feat = np.load(aud_found).astype(np.float32)
                pos = int(int(frame_idx) * 5.0 / 3.0)
                a_vec = aud_feat[min(pos, len(aud_feat)-1)]
                za = aud_projector(torch.from_numpy(a_vec).float().unsqueeze(0).to(cfg.device))
                za = F.normalize(za, dim=-1).cpu().numpy().flatten()
                
                z_v_all.append(zv)
                z_a_all.append(za)
                colors.append(data_dict[file_key])

    # 4. t-SNE 降维
    print("正在运行 t-SNE...")
    combined = np.vstack([z_a_all, z_v_all])
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    res_2d = tsne.fit_transform(combined)
    
    n = len(z_a_all)
    z_a_2d, z_v_2d = res_2d[:n], res_2d[n:]

    # 5. 绘图
    plt.figure(figsize=(12, 10))
    # 绘制对齐线
    for i in range(n):
        plt.plot([z_a_2d[i, 0], z_v_2d[i, 0]], [z_a_2d[i, 1], z_v_2d[i, 1]], 
                 color="gray", alpha=0.1, lw=0.5)

    # 散点图
    plt.scatter(z_v_2d[:, 0], z_v_2d[:, 1], c=colors, cmap='jet', marker="x", s=20, alpha=0.6, label="Visual (x)")
    plt.scatter(z_a_2d[:, 0], z_a_2d[:, 1], c=colors, cmap='jet', marker="o", s=30, alpha=0.4, label="Audio (o)")

    plt.title(f"Collaborative Alignment Eval\nCheckpoint: {cfg.JOINT_CKPT.name}")
    plt.colorbar(label="Cluster ID")
    plt.legend()
    plt.savefig(cfg.OUTPUT_IMG, dpi=300)
    print(f"--- [完成] 结果图已保存至: {cfg.OUTPUT_IMG} ---")

if __name__ == "__main__":
    run_evaluation()