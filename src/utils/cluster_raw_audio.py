import os
import numpy as np
import torch
import re
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from pathlib import Path

# ==========================================
# 1. Core utility: parse key and frame index from image name
# ==========================================
def parse_key_and_fx(img_path: str):
    """Extract video key and frame index, consistent with the training-time parsing logic."""
    base = os.path.basename(img_path)
    # Match patterns like P1_1_f0 or P1_1_fx0
    m_key = re.match(r"^(.*?)(?:_fx|_f)\d+", base)
    if not m_key: 
        return None, None
    key = m_key.group(1)
    
    m_fx = re.search(r"_(?:fx|f)(\d+)", base)
    if not m_fx: 
        return None, None
    fx = int(m_fx.group(1))
    
    return key, fx

def get_interpolated_audio(audio_feat, fx):
    """
    Perform 5/3 time-ratio audio interpolation.
    This ensures 1:1 alignment between audio features and animation video frames.
    """
    pos = fx * 5.0 / 3.0
    idx_low = int(np.floor(pos))
    idx_high = int(np.ceil(pos))
    alpha = pos - idx_low
    
    T = audio_feat.shape[0]
    idx_low = min(idx_low, T - 1)
    idx_high = min(idx_high, T - 1)
    
    # Linear interpolation
    return (1 - alpha) * audio_feat[idx_low] + alpha * audio_feat[idx_high]

# ==========================================
# 2. Main clustering pipeline
# ==========================================
def run_balanced_clustering(image_root, audio_root, n_clusters=64, pca_dim=256):
    # --- Step 1: scan files ---
    print(f"Recursively scanning audio directory: {audio_root} ...")
    audio_map = {}
    for root, _, files in os.walk(audio_root):
        for f in files:
            if f.endswith('.npy'):
                audio_map[f] = os.path.join(root, f)
    
    print(f"Scanning image directory: {image_root} ...")
    exts = ('.pt', '.jpg', '.png', '.jpeg')
    all_image_paths = sorted([
        os.path.join(r, f) for r, _, fs in os.walk(image_root) 
        for f in fs if f.lower().endswith(exts)
    ])
    
    num_samples = len(all_image_paths)
    print(f"--- Confirmed total aligned samples: {num_samples} ---")

    # --- Step 2: extract and normalize features ---
    all_audio_features = []
    valid_paths = []
    
    for img_path in tqdm(all_image_paths, desc="Extracting audio features"):
        key, fx = parse_key_and_fx(img_path)
        if key is None: 
            continue

        # Prefer files with _c suffix
        target_name = f"{key}_c.npy"
        if target_name not in audio_map:
            target_name = f"{key}.npy"
            
        if target_name not in audio_map: 
            continue

        audio_full_path = audio_map[target_name]
        raw_audio = np.load(audio_full_path).astype('float32')
        
        # Get interpolated 768-dim vector
        vec = get_interpolated_audio(raw_audio, fx)
        
        # --- Critical: L2 normalization ---
        # Remove amplitude differences in voice acting and force semantic focus on visemes.
        norm = np.linalg.norm(vec)
        if norm > 1e-6:
            vec = vec / norm
            all_audio_features.append(vec)
            valid_paths.append(img_path)

    if not all_audio_features:
        print("Error: no valid features were extracted. Please check paths.")
        return

    features = np.array(all_audio_features)
    print(f"Feature matrix constructed: {features.shape}")

    # --- Step 3: PCA dimensionality reduction ---
    print(f"--- [Step 2] Running PCA (Whiten=False) ---")
    pca = PCA(n_components=pca_dim, whiten=False) 
    features_reduced = pca.fit_transform(features)

    # --- Step 4: KMeans clustering ---
    print(f"--- [Step 3] Running KMeans (K={n_clusters}) ---")
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, max_iter=300, random_state=42)
    labels = kmeans.fit_predict(features_reduced)

    # --- Step 5: save results ---
    np.save("Pca256_K64_layer6_nn.npy", labels)
    with open("Pca256_K64_layer6_nn.txt", "w") as f:
        for p in valid_paths: 
            f.write(p + "\n")

    # --- Step 6: visualization ---
    print(f"--- [Step 5] Generating visualization (N={len(features_reduced)}) ---")
    tsne = TSNE(
        n_components=2, 
        perplexity=30, 
        max_iter=1000, 
        init='pca', 
        learning_rate='auto', 
        random_state=42
    )
    vis_2d = tsne.fit_transform(features_reduced)

    plt.figure(figsize=(14, 10))
    sns.scatterplot(
        x=vis_2d[:, 0], y=vis_2d[:, 1], 
        hue=labels, 
        palette='viridis', 
        legend=None, 
        s=15,
        alpha=0.6,
        edgecolor='none'
    )
    plt.title(f"Balanced Audio Viseme Clusters (K={n_clusters}, N={len(features_reduced)})")
    plt.xlabel("t-SNE dimension 1")
    plt.ylabel("t-SNE dimension 2")
    
    plt.savefig("Pca256_K64_layer6_nn.png", dpi=300, bbox_inches='tight')
    print("Visualization saved to: cluster_visualization_balanced.png")

if __name__ == "__main__":
    IMAGE_ROOT = "./data/processed/Image_features_768"
    AUDIO_ROOT = "./data/processed/features_layer6"
    run_balanced_clustering(IMAGE_ROOT, AUDIO_ROOT)
