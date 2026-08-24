import os
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from sklearn.cluster import DBSCAN
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA  # 新增

# ==============================================================================
# 1. 配置管理 (Config)
# ==============================================================================
class ClusteringConfig:
    def __init__(self):
        # 路径配置
        self.image_root = Path("./data/processed/Image_features_768")
        self.audio_root = Path("./data/processed/features_large_layer15")
        
        # PCA 参数
        self.use_pca = True
        self.pca_dim = 8           # 降维到 128 维
        
        # DBSCAN 参数 (经过 PCA 后，eps 的物理意义会变化，建议从 0.1-0.3 重新尝试)
        self.eps = 0.05               # 半径
        self.min_samples = 5         # 核心最小样本数
        self.metric = 'cosine'       # 建议依然使用余弦相似度
        self.random_seed = 42
        
        # 输出配置
        suffix = f"PCA{self.pca_dim}_eps{self.eps}"
        self.label_output = f"dbscan_large15_{suffix}.npy"
        self.order_output = f"dbscan_large15_{suffix}.txt"
        self.plot_output = f"dbscan_large15_{suffix}.png"
        
        self.tsne_params = {
            "n_components": 2,
            "perplexity": 30,
            "init": "pca",
            "learning_rate": "auto",
            "random_state": 42
        }
        self.plot_params = {"s": 15, "alpha": 0.6}

# ==============================================================================
# 2. 核心功能 (解析与对齐保持不变)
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
# 3. 聚类执行器 (加入 PCA 逻辑)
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
        
        for img_path in tqdm(all_imgs, desc="加载 1024 维原始特征"):
            key, fx = parse_metadata(img_path)
            if key is None: continue
            aud_file = f"{key}_c.npy" if f"{key}_c.npy" in audio_map else f"{key}.npy"
            if aud_file not in audio_map: continue
            
            raw_aud = np.load(audio_map[aud_file]).astype('float32')
            vec = get_aligned_vec(raw_aud, fx)
            norm = np.linalg.norm(vec)
            if norm > 1e-6:
                self.features.append(vec / norm)
                self.paths.append(str(img_path))
        
        self.features = np.array(self.features)
        print(f"数据对齐完成，原始维度: {self.features.shape}")

    def run(self):
        # --- [Step 1: PCA 降维] ---
        working_features = self.features
        if self.cfg.use_pca:
            print(f"正在进行 PCA 降维: 1024 -> {self.cfg.pca_dim}...")
            pca = PCA(n_components=self.cfg.pca_dim, random_state=self.cfg.random_seed)
            working_features = pca.fit_transform(self.features)
            explained_var = np.sum(pca.explained_variance_ratio_)
            print(f"PCA 完成。保留方差占比: {explained_var:.2%}")

        # --- [Step 2: DBSCAN 聚类] ---
        print(f"--- [Step: Learning] 正在 {working_features.shape[1]} 维空间运行 DBSCAN ---")
        model = DBSCAN(
            eps=self.cfg.eps, 
            min_samples=self.cfg.min_samples, 
            metric=self.cfg.metric,
            n_jobs=-1
        )
        labels = model.fit_predict(working_features)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        print(f"聚类发现数量: {n_clusters}, 噪声点数量: {n_noise} ({n_noise/len(labels):.1%})")

        # 保存结果
        np.save(self.cfg.label_output, labels)
        with open(self.cfg.order_output, "w") as f:
            for p in self.paths: f.write(f"{p}\n")
        
        # --- [Step 3: 可视化] ---
        print("--- [Step: Visualization] 正在运行 t-SNE ---")
        tsne = TSNE(**self.cfg.tsne_params)
        z_2d = tsne.fit_transform(working_features) # 基于降维后的特征做可视化
        
        plt.figure(figsize=(14, 10))
        unique_labels = set(labels)
        
        for k in unique_labels:
            mask = (labels == k)
            if k == -1:
                plt.scatter(z_2d[mask, 0], z_2d[mask, 1], c='gray', label='Noise', **self.cfg.plot_params, marker='x')
            else:
                plt.scatter(z_2d[mask, 0], z_2d[mask, 1], **self.cfg.plot_params, edgecolors='none')

        plt.title(f"DBSCAN + PCA {self.cfg.pca_dim}\neps={self.cfg.eps} | Clusters={n_clusters} | Noise={n_noise}")
        plt.savefig(self.cfg.plot_output, dpi=300, bbox_inches='tight')
        print(f"结果已保存至 {self.cfg.plot_output}")

if __name__ == "__main__":
    config = ClusteringConfig()
    manager = DirectClusteringManager(config)
    manager.load_and_align()
    manager.run()