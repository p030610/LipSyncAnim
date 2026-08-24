import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.manifold import TSNE
from PIL import Image
from torchvision import models, transforms
import re
from tqdm import tqdm

# ==============================================================================
# 1. 模型定义 (保持与你提供的代码结构完全一致)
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
            nn.Linear(dim, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Linear(1024, dim)
        )
    def forward(self, x):
        return self.net(x)

# ==============================================================================
# 2. 路径与配置
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parents[2]
# 这里指向你想要分析的权重文件（可以是 v3 的 best_model，也可以是旧的）
JOINT_CKPT = ROOT_DIR / "checkpoints" / "collab_v4" / "best_model.pth"

IMAGE_ROOT = ROOT_DIR / "data" / "processed" / "Image"
AUDIO_ROOT = ROOT_DIR / "data" / "processed" / "features"
LABEL_NPY = ROOT_DIR / "audio_labels_aligned.npy"
ORDER_TXT = ROOT_DIR / "image_list_order.txt"

# 采样步长：1 表示全量
SAMPLE_STRIDE = 1 

# ==============================================================================
# 3. 全局可视化逻辑
# ==============================================================================
def run_global_visualization():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- 正在加载权重并进行全量分析: {JOINT_CKPT.name} ---")
    
    # 1. 加载权重与【兼容性修复】
    ckpt = torch.load(str(JOINT_CKPT), map_location=device)
    
    vis_model = LipAE(latent_dim=768).to(device)
    # 智能查找视觉权重的 Key
    v_key = None
    for k in ['vis_state_dict', 'vis', 'vis_state']:
        if k in ckpt:
            v_key = k
            break
    if v_key:
        print(f"  [Log] 视觉权重 Key 匹配成功: {v_key}")
        vis_model.load_state_dict(ckpt[v_key], strict=False)
    else:
        raise KeyError(f"找不到视觉权重。Checkpoint 中的键为: {list(ckpt.keys())}")
    vis_model.eval()
    
    aud_projector = AudioProjector(dim=768).to(device)
    # 智能查找音频权重的 Key
    a_key = None
    for k in ['aud_state_dict', 'aud', 'aud_state']:
        if k in ckpt:
            a_key = k
            break
    if a_key:
        print(f"  [Log] 音频权重 Key 匹配成功: {a_key}")
        aud_projector.load_state_dict(ckpt[a_key])
    else:
        print("  [Warning] 找不到音频权重，将使用随机初始化。")
    aud_projector.eval()

    # 2. 建立索引
    audio_map = {f.name: f for f in AUDIO_ROOT.rglob('*.npy')}
    labels_all = np.load(LABEL_NPY)
    with open(ORDER_TXT, "r") as f:
        all_lines = [line.strip() for line in f.readlines()]
    
    indices = range(0, len(all_lines), SAMPLE_STRIDE)
    print(f"处理样本数: {len(indices)}")

    v_transform = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])
    z_a_all, z_v_all, colors = [], [], []
    audio_cache = {}

    # 3. 提取特征 (保持你原本的提取逻辑)
    for i in tqdm(indices, desc="特征提取中"):
        line = all_lines[i]
        base_name = Path(line).stem
        
        folder = base_name.split('_')[0] + "_roi"
        img_path = IMAGE_ROOT / folder / f"{base_name}.jpg"
        if not img_path.exists(): continue
        
        with torch.no_grad():
            img_tensor = v_transform(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
            z_v = F.normalize(vis_model(img_tensor), dim=-1).cpu().numpy().flatten()
            
            m = re.match(r"^(.*?)(?:_fx|_f)\d+", base_name)
            key = m.group(1)
            fx = int(re.search(r"_(?:fx|f)(\d+)", base_name).group(1))
            aud_name = f"{key}_c.npy" if f"{key}_c.npy" in audio_map else f"{key}.npy"
            
            if aud_name not in audio_cache:
                audio_cache[aud_name] = np.load(audio_map[aud_name]).astype(np.float32)
            
            aud_feat = audio_cache[aud_name]
            pos = fx * 5.0 / 3.0
            a_vec = aud_feat[min(int(pos), len(aud_feat)-1)]
            
            z_a = aud_projector(torch.from_numpy(a_vec).float().unsqueeze(0).to(device))
            z_a = F.normalize(z_a, dim=-1).cpu().numpy().flatten()

            z_a_all.append(z_a)
            z_v_all.append(z_v)
            colors.append(labels_all[i])

    # 4. t-SNE 降维 (保持原参数)
    print("正在运行 t-SNE...")
    combined = np.vstack([z_a_all, z_v_all])
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, learning_rate='auto', init='pca')
    res_2d = tsne.fit_transform(combined)
    
    n = len(z_a_all)
    z_a_2d, z_v_2d = res_2d[:n], res_2d[n:]

    # 5. 绘图 (完全保留你要求的展示逻辑)
    plt.figure(figsize=(16, 12))
    
    # 全量对齐连线 (虚线逻辑)
    for i in range(n):
        plt.plot([z_a_2d[i, 0], z_v_2d[i, 0]], [z_a_2d[i, 1], z_v_2d[i, 1]], 
                 color="gray", alpha=0.05, lw=0.3)

    # 视觉点 (x) 和 音频点 (o)
    plt.scatter(z_v_2d[:, 0], z_v_2d[:, 1], c=colors, cmap='jet', marker="x", s=10, alpha=0.3, label="All Visuals")
    plt.scatter(z_a_2d[:, 0], z_a_2d[:, 1], c=colors, cmap='jet', marker="o", s=15, alpha=0.5, label="All Audios")

    plt.title(f"Global Collaborative Alignment Bunches\nTotal Samples: {len(z_a_all)} | Clusters: {len(set(colors))}")
    plt.colorbar(label="Cluster ID")
    
    output_name = "check_collab/global_collab_alignment_64_best.png"
    plt.savefig(output_name, dpi=300, bbox_inches='tight')
    print(f"--- [完成] 可视化图已更新保存: {output_name} ---")

if __name__ == "__main__":
    run_global_visualization()