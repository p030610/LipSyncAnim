import os
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import hdbscan
from pathlib import Path
from tqdm import tqdm
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

# ==============================================================================
# 1. 配置管理
# ==============================================================================
class HDBSCANConfig:
    def __init__(self):
        # 路径配置
        self.image_root = Path("./data/processed/Image_features_768")
        self.audio_root = Path("./data/processed/features_large_layer15")
        
        # 降维参数
        self.pca_dim = 128             # 保持 128 维
        
        # HDBSCAN 调优参数 (关键修改)
        self.min_cluster_size = 10    # 每个口型簇建议至少 20 帧
        self.min_samples = 5          # 减小此值可以减少噪声，增大可使簇更纯净
        self.metric = 'euclidean'
        # 'leaf' 会比默认的 'eom' 产生更多更细碎的簇，适合音素/口型分析
        self.selection_method = 'leaf' 
        
        # 输出配置
        suffix = f"PCA{self.pca_dim}_HDBSCAN_Leaf"
        self.label_output = f"hdbscan_result_{suffix}.npy"
        self.plot_output = f"hdbscan_plot_{suffix}.png"
        
        self.tsne_params = {
            "n_components": 2,
            "perplexity": 60,         # 数据量大，Perplexity 提高有助于聚类可视化
            "init": "pca",
            "random_state": 42,
            "n_jobs": -1
        }

# ==============================================================================
# 2. 核心功能 (解析与对齐)
# ==============================================================================
def parse_metadata(img_path: Path):
    base = img_path.stem
    m_key = re.match(r"^(.*?)(?:_fx|_f)\d+", base)
    m_fx = re.search(r"_(?:fx|f)(\d+)", base)
    return (m_key.group(1), int(m_fx.group(1))) if m_key and m_fx else (None, None)

def get_aligned_vec(audio_feat, fx):
    pos = fx * 5.0 / 3.0
    idx_low, idx_high = int(np.floor(pos)), int(np.ceil(pos))
    alpha = pos - idx_low
    T = audio_feat.shape[0]
    l, h = min(idx_low, T - 1), min(idx_high, T - 1)
    return (1 - alpha) * audio_feat[l] + alpha * audio_feat[h]

# ==============================================================================
# 3. 运行器
# ==============================================================================
class ClusteringManager:
    def __init__(self, cfg: HDBSCANConfig):
        self.cfg = cfg
        self.features = []
        self.paths = []

    def load_data(self):
        audio_map = {f.name: f for f in self.cfg.audio_root.rglob("*.npy")}
        img_exts = {'.pt', '.jpg', '.png', '.jpeg'}
        all_imgs = sorted([p for p in self.cfg.image_root.rglob("*") if p.suffix.lower() in img_exts])
        
        for img_path in tqdm(all_imgs, desc="Aligning Audio Features"):
            key, fx = parse_metadata(img_path)
            if key is None: continue
            aud_file = f"{key}_c.npy" if f"{key}_c.npy" in audio_map else f"{key}.npy"
            if aud_file not in audio_map: continue
            
            raw_aud = np.load(audio_map[aud_file]).astype('float32')
            vec = get_aligned_vec(raw_aud, fx)
            self.features.append(vec)
            self.paths.append(str(img_path))
        
        self.features = np.array(self.features)
        print(f"Original shape: {self.features.shape}")

    def run(self):
        # 1. StandardScaler (确保 PCA 不被量纲主导)
        x = StandardScaler().fit_transform(self.features)
        
        # 2. PCA (降维到 128)
        pca = PCA(n_components=self.cfg.pca_dim, random_state=42)
        x_pca = pca.fit_transform(x)
        print(f"PCA (128D) Variance Retained: {np.sum(pca.explained_variance_ratio_):.2%}")

        # 3. L2 Normalization (重要：使欧式距离表现得像余弦相似度)
        x_final = normalize(x_pca, norm='l2')

        # 4. HDBSCAN
        print(f"Running HDBSCAN (method={self.cfg.selection_method})...")
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.cfg.min_cluster_size,
            min_samples=self.cfg.min_samples,
            metric=self.cfg.metric,
            cluster_selection_method=self.cfg.selection_method,
            gen_min_span_tree=True
        )
        labels = clusterer.fit_predict(x_final)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        print(f"Clusters: {n_clusters}, Noise: {n_noise} ({n_noise/len(labels):.1%})")

        # 5. Visualization with t-SNE
        print("Running t-SNE (this may take a while)...")
        tsne = TSNE(**self.cfg.tsne_params)
        z_2d = tsne.fit_transform(x_final)
        
        # 绘图逻辑优化
        plt.figure(figsize=(15, 10))
        
        # 处理噪声点
        noise_mask = (labels == -1)
        if np.any(noise_mask):
            plt.scatter(z_2d[noise_mask, 0], z_2d[noise_mask, 1], 
                        c='lightgray', marker='x', s=10, alpha=0.4, label='Noise')
        
        # 处理聚类点 (使用 tab20 或 viridis 替代无效的 hls)
        cluster_mask = (labels != -1)
        if np.any(cluster_mask):
            scatter = plt.scatter(z_2d[cluster_mask, 0], z_2d[cluster_mask, 1], 
                                  c=labels[cluster_mask], 
                                  cmap='tab20', # tab20 适合离散的多分类
                                  s=15, alpha=0.8, edgecolors='none')
            plt.colorbar(scatter, label="Cluster ID")

        plt.title(f"HDBSCAN (PCA 128) - {n_clusters} Clusters Found")
        plt.savefig(self.cfg.plot_output, dpi=300)
        print(f"Plot saved to {self.cfg.plot_output}")
        
        # 保存结果
        np.save(self.cfg.label_output, labels)

if __name__ == "__main__":
    config = HDBSCANConfig()
    manager = ClusteringManager(config)
    manager.load_data()
    manager.run()