import os
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

# ==============================================================================
# 1. 配置管理 (Config)
# ==============================================================================
class ClusteringConfig:
    def __init__(self):
        # 路径配置 (根据您的要求设置)
        self.image_root = Path("./data/processed/Image_features_768")
        self.audio_root = Path("./data/processed/features_large_layer15")
        
        # 聚类参数
        self.n_clusters = 64
        self.random_seed = 42
        
        # 输出配置
        self.label_output = f"npca_largelayer15_{self.n_clusters}.npy"
        self.order_output = f"npca_largelayer15_{self.n_clusters}.txt"
        self.plot_output = f"npca_largelayer15_{self.n_clusters}.png"
        
        # 可视化特效参数 (保持“微胖”一致性)
        self.tsne_params = {
            "n_components": 2,
            "perplexity": 30,
            "init": "pca",
            "learning_rate": "auto",
            "random_state": 42
        }
        self.plot_params = {
            "s": 15,           # 点的大小
            "alpha": 0.6,      # 透明度
            "palette": "viridis"
        }

# ==============================================================================
# 2. 核心功能组件
# ==============================================================================
def parse_metadata(img_path: Path):
    """确保与训练逻辑完全一致的 Key/Fx 解析"""
    base = img_path.stem
    m_key = re.match(r"^(.*?)(?:_fx|_f)\d+", base)
    m_fx = re.search(r"_(?:fx|f)(\d+)", base)
    
    if not m_key or not m_fx:
        return None, None
    return m_key.group(1), int(m_fx.group(1))

def get_aligned_vec(audio_feat, fx):
    """5/3 时间比例插值对齐"""
    pos = fx * 5.0 / 3.0
    idx_low = int(np.floor(pos))
    idx_high = int(np.ceil(pos))
    alpha = pos - idx_low
    
    T = audio_feat.shape[0]
    idx_low = min(idx_low, T - 1)
    idx_high = min(idx_high, T - 1)
    
    # 线性插值
    return (1 - alpha) * audio_feat[idx_low] + alpha * audio_feat[idx_high]

# ==============================================================================
# 3. 聚类执行器 (Clustering Manager)
# ==============================================================================
class DirectClusteringManager:
    def __init__(self, cfg: ClusteringConfig):
        self.cfg = cfg
        self.features = []
        self.paths = []

    def load_and_align(self):
        # 建立音频映射
        audio_map = {f.name: f for f in self.cfg.audio_root.rglob("*.npy")}
        
        # 扫描图像
        img_exts = {'.pt', '.jpg', '.png', '.jpeg'}
        all_imgs = sorted([p for p in self.cfg.image_root.rglob("*") if p.suffix.lower() in img_exts])
        
        for img_path in tqdm(all_imgs, desc="提取原始特征"):
            key, fx = parse_metadata(img_path)
            if key is None: continue
            
            # 匹配音频文件
            aud_file = f"{key}_c.npy" if f"{key}_c.npy" in audio_map else f"{key}.npy"
            if aud_file not in audio_map: continue
            
            # 加载并插值
            raw_aud = np.load(audio_map[aud_file]).astype('float32')
            vec = get_aligned_vec(raw_aud, fx)
            
            # L2 归一化 (核心预处理)
            norm = np.linalg.norm(vec)
            if norm > 1e-6:
                self.features.append(vec / norm)
                self.paths.append(str(img_path))
        
        self.features = np.array(self.features)
        print(f"数据对齐完成，特征维度: {self.features.shape}")

    def run(self):
        # 1. 拟合/学习过程
        print(f"--- [Step: Learning] 正在 1024 维空间拟合 KMeans (K={self.cfg.n_clusters}) ---")
        model = KMeans(n_clusters=self.cfg.n_clusters, n_init=10, max_iter=300, random_state=self.cfg.random_seed)
        labels = model.fit_predict(self.features)
        
        # 2. 保存结果
        np.save(self.cfg.label_output, labels)
        with open(self.cfg.order_output, "w") as f:
            for p in self.paths: f.write(f"{p}\n")
        
        # 3. 可视化
        print("--- [Step: Visualization] 正在运行 t-SNE ---")
        tsne = TSNE(**self.cfg.tsne_params)
        z_2d = tsne.fit_transform(self.features)
        
        plt.figure(figsize=(14, 10))
        sns.scatterplot(
            x=z_2d[:, 0], y=z_2d[:, 1], 
            hue=labels, 
            legend=None, 
            **self.cfg.plot_params,
            edgecolor='none'
        )
        plt.title(f"Direct Clustering Analysis (No PCA)\nK={self.cfg.n_clusters} | Dim=1024 | N={len(self.features)}")
        plt.savefig(self.cfg.plot_output, dpi=300, bbox_inches='tight')
        print(f"聚类完成。结果已保存至 {self.cfg.label_output} 和 {self.cfg.plot_output}")

if __name__ == "__main__":
    config = ClusteringConfig()
    manager = DirectClusteringManager(config)
    manager.load_and_align()
    manager.run()