import os
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from sklearn.cluster import DBSCAN
from sklearn.manifold import TSNE

# ==============================================================================
# 1. 配置管理 (Config)
# ==============================================================================
class ClusteringConfig:
    def __init__(self):
        # 路径配置
        self.image_root = Path("./data/processed/Image_features_768")
        self.audio_root = Path("./data/processed/features_large_layer15")
        
        # DBSCAN 聚类参数 (根据您的要求设置)
        self.eps = 0.3               # 半径
        self.min_samples = 5         # 核心最小样本数
        self.metric = 'cosine'       # 距离度量方式：余弦相似度
        self.random_seed = 42
        
        # 输出配置
        self.label_output = f"dbscan_largelayer15_eps{self.eps}.npy"
        self.order_output = f"dbscan_largelayer15_eps{self.eps}.txt"
        self.plot_output = f"dbscan_largelayer15_eps{self.eps}.png"
        
        # 可视化特效参数
        self.tsne_params = {
            "n_components": 2,
            "perplexity": 30,
            "init": "pca",
            "learning_rate": "auto",
            "random_state": 42
        }
        self.plot_params = {
            "s": 15,
            "alpha": 0.6
        }

# ==============================================================================
# 2. 核心功能组件
# ==============================================================================
def parse_metadata(img_path: Path):
    base = img_path.stem
    m_key = re.match(r"^(.*?)(?:_fx|_f)\d+", base)
    m_fx = re.search(r"_(?:fx|f)(\d+)", base)
    if not m_key or not m_fx:
        return None, None
    return m_key.group(1), int(m_fx.group(1))

def get_aligned_vec(audio_feat, fx):
    pos = fx * 5.0 / 3.0
    idx_low = int(np.floor(pos))
    idx_high = int(np.ceil(pos))
    alpha = pos - idx_low
    T = audio_feat.shape[0]
    idx_low = min(idx_low, T - 1)
    idx_high = min(idx_high, T - 1)
    return (1 - alpha) * audio_feat[idx_low] + alpha * audio_feat[idx_high]

# ==============================================================================
# 3. 聚类执行器 (Direct Clustering Manager - DBSCAN 版)
# ==============================================================================
class DirectClusteringManager:
    def __init__(self, cfg: ClusteringConfig):
        self.cfg = cfg
        self.features = []
        self.paths = []

    def load_and_align(self):
        audio_map = {f.name: f for f in self.cfg.audio_root.rglob("*.npy")}
        img_exts = {'.pt', '.jpg', '.png', '.jpeg'}
        all_imgs = sorted([p for p in self.cfg.image_root.rglob("*") if p.suffix.lower() in img_exts])
        
        for img_path in tqdm(all_imgs, desc="提取并对齐 1024 维特征"):
            key, fx = parse_metadata(img_path)
            if key is None: continue
            
            aud_file = f"{key}_c.npy" if f"{key}_c.npy" in audio_map else f"{key}.npy"
            if aud_file not in audio_map: continue
            
            raw_aud = np.load(audio_map[aud_file]).astype('float32')
            vec = get_aligned_vec(raw_aud, fx)
            
            # DBSCAN 使用余弦相似度时，L2 归一化依然是良好习惯
            norm = np.linalg.norm(vec)
            if norm > 1e-6:
                self.features.append(vec / norm)
                self.paths.append(str(img_path))
        
        self.features = np.array(self.features)
        print(f"数据对齐完成，特征维度: {self.features.shape}")

    def run(self):
        # 1. DBSCAN 拟合过程
        print(f"--- [Step: Learning] 正在 1024 维空间运行 DBSCAN (eps={self.cfg.eps}, min_samples={self.cfg.min_samples}) ---")
        model = DBSCAN(
            eps=self.cfg.eps, 
            min_samples=self.cfg.min_samples, 
            metric=self.cfg.metric,
            n_jobs=-1  # 使用所有 CPU 核心加速
        )
        labels = model.fit_predict(self.features)
        
        n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise_ = list(labels).count(-1)
        print(f"聚类发现数量: {n_clusters_}, 噪声点数量: {n_noise_}")

        # 2. 保存结果
        np.save(self.cfg.label_output, labels)
        with open(self.cfg.order_output, "w") as f:
            for p in self.paths: f.write(f"{p}\n")
        
        # 3. 可视化
        print("--- [Step: Visualization] 正在运行 t-SNE ---")
        tsne = TSNE(**self.cfg.tsne_params)
        z_2d = tsne.fit_transform(self.features)
        
        plt.figure(figsize=(14, 10))
        
        # 针对 DBSCAN 的颜色分配逻辑：噪声点用灰色，正常簇用彩色
        unique_labels = set(labels)
        colors = plt.cm.get_cmap("viridis", len(unique_labels))
        
        for k in unique_labels:
            class_member_mask = (labels == k)
            xy = z_2d[class_member_mask]
            
            if k == -1:
                # 噪声点处理
                plt.scatter(xy[:, 0], xy[:, 1], c='gray', label='Noise', **self.cfg.plot_params, marker='x', edgecolors='none')
            else:
                plt.scatter(xy[:, 0], xy[:, 1], **self.cfg.plot_params, label=f'Cluster {k}', edgecolors='none')

        plt.title(f"DBSCAN Clustering (Large Layer 15)\neps={self.cfg.eps} | Clusters={n_clusters_} | Noise={n_noise_}")
        # 如果簇太多，legend 会爆炸，所以这里不显示详细 legend
        # plt.legend(loc='best', markerscale=2)
        plt.savefig(self.cfg.plot_output, dpi=300, bbox_inches='tight')
        print(f"聚类完成。结果已保存至 {self.cfg.label_output}")

if __name__ == "__main__":
    config = ClusteringConfig()
    manager = DirectClusteringManager(config)
    manager.load_and_align()
    manager.run()