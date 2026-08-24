import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from scipy.interpolate import interp1d
from fastdtw import fastdtw
from scipy.spatial.distance import cosine

# ==============================================================================
# 1. Data Loading
# ==============================================================================

def load_npy_data(path="."):
    files = sorted([f for f in os.listdir(path) if f.endswith(".npy")])
    # Ensure loaded shape is (Time, 768)
    data = {f: np.load(f).squeeze() for f in files}
    return data


def visualize():
    data_dict = load_npy_data()
    names = list(data_dict.keys())

    # --------------------------------------------------------------------------
    # Visualization A: PCA Scatter Plot
    # Purpose: Verify whether timbre information is disentangled
    # --------------------------------------------------------------------------
    print("Rendering PCA scatter plot...")
    plt.figure(figsize=(10, 6))

    all_feats = []
    labels = []

    for name in names:
        f = data_dict[name]
        # Randomly sample up to 200 frames per audio sequence
        # This avoids bias caused by different sequence lengths
        indices = np.random.choice(len(f), min(200, len(f)), replace=False)
        sample = f[indices]
        all_feats.append(sample)
        labels.extend([name.split(".")[0]] * len(sample))

    X = np.concatenate(all_feats, axis=0)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    sns.scatterplot(
        x=X_pca[:, 0],
        y=X_pca[:, 1],
        hue=labels,
        s=20,
        alpha=0.7,
    )
    plt.title("PCA")
    plt.savefig("visual_1_pca.png")

    # --------------------------------------------------------------------------
    # Visualization B: DTW Similarity Heatmap (Quantitative Analysis)
    # --------------------------------------------------------------------------
    print("Computing DTW similarity matrix...")
    n = len(names)
    sim_matrix = np.eye(n)

    for i in range(n):
        for j in range(i + 1, n):
            dist, _ = fastdtw(
                data_dict[names[i]],
                data_dict[names[j]],
                dist=cosine,
            )
            # Similarity is defined as: 1 - (distance / sequence_length)
            sim = 1 - (
                dist
                / max(
                    len(data_dict[names[i]]),
                    len(data_dict[names[j]]),
                )
            )
            sim_matrix[i, j] = sim_matrix[j, i] = sim

    plt.figure(figsize=(12, 6))
    sns.heatmap(
        sim_matrix,
        annot=True,
        xticklabels=[n.split(".")[0] for n in names],
        yticklabels=[n.split(".")[0] for n in names],
        cmap="YlGnBu",
    )
    plt.title("DTW-Aligned Cosine Similarity Heatmap")
    plt.savefig("visual_2_heatmap.png")

    print("Saved figures:")
    print("1. visual_1_pca.png")
    print("2. visual_2_heatmap.png")


if __name__ == "__main__":
    visualize()
