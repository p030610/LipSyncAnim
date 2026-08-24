import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.manifold import TSNE  # 替换为 t-SNE
from PIL import Image
from torchvision import models, transforms
import torch.nn.functional as F
import re

# ==============================================================================
# 1. Model Definitions (保持不变)
# ==============================================================================
class EncoderResNet18_768(nn.Module):
    def __init__(self):
        super().__init__()
        r = models.resnet18(weights=None)
        r.fc = nn.Identity()
        self.backbone = r
        self.proj = nn.Linear(512, 768)
    def forward(self, x):
        return self.proj(self.backbone(x))

class LipAE768_EncoderOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = EncoderResNet18_768()
    def forward(self, x):
        return self.enc(x)

class AdjustedAudioProjector(nn.Module):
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
# 2. Path Configuration
# ==============================================================================
CURRENT_FILE = Path(__file__).resolve()
ROOT_DIR = CURRENT_FILE.parents[2]

AUDIO_PATH = ROOT_DIR / "data" / "processed" / "features" / "P3_16khz" / "P3_4_c.npy"
PROJECTOR_CKPT = ROOT_DIR / "checkpoints" / "audio_visual_cluster_alignment" / "29.93_Xmse.pth"
IMAGE_DIR = ROOT_DIR / "data" / "processed" / "Image" / "P3_roi"
DECODER_CKPT = ROOT_DIR / "checkpoints" / "early_Image" / "1e-4_64bs.pt"

# 新增：标签映射路径
LABEL_NPY = ROOT_DIR / "audio_labels_aligned.npy"
ORDER_TXT = ROOT_DIR / "image_list_order.txt"

# ==============================================================================
# 3. Helper Functions
# ==============================================================================
def get_interpolated_audio(audio_feat, fx):
    pos = fx * 5.0 / 3.0
    idx_low = min(int(np.floor(pos)), audio_feat.shape[0] - 1)
    idx_high = min(int(np.ceil(pos)), audio_feat.shape[0] - 1)
    alpha = pos - idx_low
    return (1 - alpha) * audio_feat[idx_low] + alpha * audio_feat[idx_high]

def load_cluster_map():
    """加载路径到簇 ID 的映射"""
    labels = np.load(str(LABEL_NPY))
    path_to_label = {}
    with open(str(ORDER_TXT), "r") as f:
        for i, line in enumerate(f):
            path_to_label[Path(line.strip()).name] = labels[i]
    return path_to_label

# ==============================================================================
# 4. Main Execution Logic (t-SNE 团子版)
# ==============================================================================
def run_tsne_alignment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path_to_label = load_cluster_map()

    # 1. 加载模型
    a_model = AdjustedAudioProjector(dim=768).to(device)
    ckpt = torch.load(str(PROJECTOR_CKPT), map_location=device)
    a_model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt, strict=False)
    a_model.eval()

    v_model = LipAE768_EncoderOnly().to(device)
    v_ckpt = torch.load(str(DECODER_CKPT), map_location=device)
    v_model.load_state_dict(v_ckpt["state_dict"] if "state_dict" in v_ckpt else v_ckpt, strict=False)
    v_model.eval()

    # 2. 准备数据
    raw_audio = np.load(AUDIO_PATH)
    img_paths = sorted(list(IMAGE_DIR.glob("P3_4_f*.jpg")), key=lambda x: int(re.search(r'_f(\d+)', x.name).group(1)))
    
    v_transform = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])
    z_a_all, z_v_all, color_labels = [], [], []

    print(f"提取特征中...")
    with torch.no_grad():
        for img_p in img_paths:
            fx = int(re.search(r'_f(\d+)', img_p.name).group(1))
            # 音频分支
            a_feat = get_interpolated_audio(raw_audio, fx)
            z_a = a_model(torch.from_numpy(a_feat).float().unsqueeze(0).to(device))
            # 视觉分支
            img = Image.open(img_p).convert("RGB")
            z_v = v_model(v_transform(img).unsqueeze(0).to(device))
            
            # L2 归一化（防止数值弥散，突出角度语义）
            z_a_all.append(F.normalize(z_a, dim=-1).cpu().numpy().flatten())
            z_v_all.append(F.normalize(z_v, dim=-1).cpu().numpy().flatten())
            
            # 获取对应的簇颜色标签
            color_labels.append(path_to_label.get(img_p.name, 0))

    # 3. t-SNE 降维 (非线性挤压，生成团子)
    print("正在运行 t-SNE (这可能需要一分钟)...")
    combined = np.vstack([z_a_all, z_v_all])
    tsne = TSNE(n_components=2, perplexity=min(30, len(img_paths)-1), random_state=42, init='pca', learning_rate='auto')
    res_2d = tsne.fit_transform(combined)
    
    z_a_tsne = res_2d[:len(img_paths)]
    z_v_tsne = res_2d[len(img_paths):]

    # 4. 绘图
    plt.figure(figsize=(14, 10))
    # 绘制对齐线
    for i in range(len(img_paths)):
        plt.plot([z_a_tsne[i, 0], z_v_tsne[i, 0]], [z_a_tsne[i, 1], z_v_tsne[i, 1]], color="gray", alpha=0.1, lw=0.5)

    # 绘制团子：使用颜色映射 cmap='tab20' 或 'viridis'
    scatter_v = plt.scatter(z_v_tsne[:, 0], z_v_tsne[:, 1], c=color_labels, cmap='tab20', 
                            marker="x", s=40, alpha=0.4, label="Visual Targets")
    scatter_a = plt.scatter(z_a_tsne[:, 0], z_a_tsne[:, 1], c=color_labels, cmap='tab20', 
                            marker="o", s=60, alpha=0.8, edgecolors='w', linewidth=0.5, label="Audio Projections")

    plt.title(f"t-SNE Semantic Bunches Alignment\nEach color represents one of the {len(set(color_labels))} Cluster IDs")
    plt.legend(handles=scatter_a.legend_elements()[0], labels=[f"Cluster {i}" for i in sorted(set(color_labels))], 
               title="Mouth Shapes", bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2)
    plt.tight_layout()
    plt.savefig("tsne_semantic_alignment.png", dpi=300)
    print("--- [Done] t-SNE 团子图已保存为: tsne_semantic_alignment.png ---")

if __name__ == "__main__":
    run_tsne_alignment()