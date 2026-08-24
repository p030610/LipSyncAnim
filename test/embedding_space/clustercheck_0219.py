import os
import sys
import re
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm

# ==============================================================================
# 0. 环境路径修复
# ==============================================================================
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# ==============================================================================
# 1. 模型定义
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
# 2. 配置与路径 (请根据实际情况微调)
# ==============================================================================
class EvalConfig:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 权重路径
    JOINT_CKPT = Path("/home/ser/Wav2vec2.0/checkpoints/collab_v33_final/checkpoint_e700.pth") 
    
    # 数据根目录
    IMG_ROOT = Path("/home/ser/Wav2vec2.0/data/processed/Image")
    AUD_ROOT = Path("/home/ser/Wav2vec2.0/data/processed/features")
    LABEL_DICT = Path("/home/ser/Wav2vec2.0/contrastive_pair/final_all_labels.npy")
    
    # 可视化参数
    SAMPLE_SIZE = 30000  # 初次建议 1000-2000，跑通后再调大
    OUTPUT_IMG = "collab_v33_0.e700.png"

# ==============================================================================
# 3. 核心运行逻辑
# ==============================================================================
def run_evaluation():
    cfg = EvalConfig()
    print(f"\n--- [1/5] 正在加载模型: {cfg.JOINT_CKPT.name} ---")

    # 1. 初始化模型
    vis_model = LipAE(768).to(cfg.device)
    aud_projector = AudioProjector(768).to(cfg.device)
    
    if not cfg.JOINT_CKPT.exists():
        print(f"❌ 错误: 找不到权重文件 {cfg.JOINT_CKPT}")
        return

    ckpt = torch.load(cfg.JOINT_CKPT, map_location=cfg.device)
    vis_model.load_state_dict(ckpt.get('vis_state_dict', ckpt.get('vis', {})), strict=False)
    aud_projector.load_state_dict(ckpt.get('aud_state_dict', ckpt.get('aud', {})), strict=False)
    
    vis_model.eval()
    aud_projector.eval()

    # 2. 加载字典
    if not cfg.LABEL_DICT.exists():
        print(f"❌ 错误: 找不到标签字典 {cfg.LABEL_DICT}")
        return
    
    data_dict = np.load(cfg.LABEL_DICT, allow_pickle=True).item()
    all_keys = list(data_dict.keys())
    print(f"✅ 字典加载成功，共包含 {len(all_keys)} 个 Key。")
    print(f"💡 样例 Key 格式: '{all_keys[0]}'")

    # 采样
    selected_keys = random.sample(all_keys, min(len(all_keys), cfg.SAMPLE_SIZE))

    # 预扫描音频
    print("--- [2/5] 正在建立音频文件索引... ---")
    audio_map = {f.name: f for f in cfg.AUD_ROOT.rglob("*.npy")}

    # 3. 提取特征
    z_v_all, z_a_all, colors = [], [], []
    v_transform = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])

    print(f"--- [3/5] 正在提取特征 (目标: {len(selected_keys)} 个) ---")
    success_count = 0
    
    for file_key in tqdm(selected_keys):
        # 使用更灵活的正则：匹配 ID 和 帧号
        match = re.search(r'(P\d+_\d+).*?f(\d+)', file_key)
        if not match:
            continue
        
        video_id = match.group(1)      # e.g. P10_1
        frame_idx = match.group(2)     # e.g. 150
        subject_id = video_id.split('_')[0] # e.g. P10
        
        # 路径构建
        img_folder = f"{subject_id}_roi"
        img_filename = f"{video_id}_f{frame_idx}.jpg"
        img_path = cfg.IMG_ROOT / img_folder / img_filename
        
        # 如果找不到，尝试加了 x 的备选路径
        if not img_path.exists():
            img_path = cfg.IMG_ROOT / img_folder / f"{video_id}_fx{frame_idx}.jpg"
        
        # 匹配音频 (支持 P10_1.npy 或 P10_1_c.npy)
        aud_found = audio_map.get(f"{video_id}.npy") or audio_map.get(f"{video_id}_c.npy")
        
        if img_path.exists() and aud_found:
            try:
                with torch.no_grad():
                    # 视觉特征
                    img_t = v_transform(Image.open(img_path).convert("RGB")).unsqueeze(0).to(cfg.device)
                    zv = F.normalize(vis_model(img_t), dim=-1).cpu().numpy().flatten()
                    
                    # 音频特征
                    aud_feat = np.load(aud_found).astype(np.float32)
                    # 帧映射逻辑 (fps 30 -> 50)
                    pos = int(int(frame_idx) * 5.0 / 3.0)
                    if pos >= len(aud_feat): pos = len(aud_feat) - 1
                    
                    a_vec = aud_feat[pos]
                    za = aud_projector(torch.from_numpy(a_vec).float().unsqueeze(0).to(cfg.device))
                    za = F.normalize(za, dim=-1).cpu().numpy().flatten()
                    
                    z_v_all.append(zv)
                    z_a_all.append(za)
                    colors.append(data_dict[file_key])
                    success_count += 1
            except Exception as e:
                continue
    
    print(f"✅ 特征提取完成！成功: {success_count} / 尝试: {len(selected_keys)}")

    if success_count < 10:
        print("❌ 错误：提取到的样本太少（少于 10 个），请检查上方打印的路径对不对。")
        if len(selected_keys) > 0:
             # 打印最后一个失败的路径作为参考
             print(f"DEBUG: 最后尝试的图片路径: {img_path}")
             print(f"DEBUG: 图片是否存在: {img_path.exists()}")
             print(f"DEBUG: 最后尝试的音频名: {video_id}.npy, 是否找到: {aud_found is not None}")
        return

    # 4. t-SNE 降维
    print(f"--- [4/5] 正在运行 t-SNE (样本数: {success_count*2})... ---")
    combined = np.vstack([z_a_all, z_v_all])
    
    # 动态调整 perplexity，确保小于样本数
    actual_perp = min(30, success_count - 1)
    
    tsne = TSNE(
        n_components=2, 
        perplexity=actual_perp, 
        random_state=42, 
        init='pca', 
        learning_rate='auto'
    )
    res_2d = tsne.fit_transform(combined)
    
    z_a_2d, z_v_2d = res_2d[:success_count], res_2d[success_count:]

    # 5. 绘图
    print("--- [5/5] 正在生成结果图... ---")
    plt.figure(figsize=(12, 10))
    # 绘制对齐线 (只取前 100 对，否则太乱)
    for i in range(min(success_count, 100)):
        plt.plot([z_a_2d[i, 0], z_v_2d[i, 0]], [z_a_2d[i, 1], z_v_2d[i, 1]], 
                 color="gray", alpha=0.15, lw=0.5)

    plt.scatter(z_v_2d[:, 0], z_v_2d[:, 1], c=colors, cmap='jet', marker="x", s=25, alpha=0.7, label="Visual (x)")
    plt.scatter(z_a_2d[:, 0], z_a_2d[:, 1], c=colors, cmap='jet', marker="o", s=35, alpha=0.4, label="Audio (o)")

    plt.title(f"Collaborative Alignment (Samples: {success_count})\nCheckpoint: {cfg.JOINT_CKPT.name}")
    plt.colorbar(label="Cluster ID")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.savefig(cfg.OUTPUT_IMG, dpi=300)
    print(f"✨ [任务完成] 结果图已保存至: {os.path.abspath(cfg.OUTPUT_IMG)}")

if __name__ == "__main__":
    run_evaluation()