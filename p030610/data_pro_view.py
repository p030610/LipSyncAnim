import numpy as np
import matplotlib.pyplot as plt
import random
from pathlib import Path

def visualize_landmark_numbers_only(data_root="data_pro"):
    data_root = Path(data_root)
    all_files = list(data_root.rglob("*.npy"))

    if not all_files:
        print(f"❌ 在 {data_root} 中未找到 npy 文件")
        return

    npy_path = random.choice(all_files)
    data = np.load(npy_path)

    print(f"📄 使用文件: {npy_path}")
    print(f"📐 原始 shape: {data.shape}")

    # ---- 解析为 (40, 2) ----
    if data.shape == (40, 2):
        coords = data
    elif data.ndim == 1 and data.shape[0] == 121:
        coords = data[:120].reshape(40, 3)[:, :2]
    elif data.ndim == 1 and data.shape[0] == 80:
        coords = data.reshape(40, 2)
    else:
        print("❌ 无法识别的数据格式")
        return

    plt.figure(figsize=(6, 6))

    # ⭐ 关键：画“透明点”，只为撑开坐标轴
    plt.scatter(
        coords[:, 0], coords[:, 1],
        s=1, alpha=0.0
    )

    # 只画数字
    for i, (x, y) in enumerate(coords):
        plt.text(
            x, y, str(i),
            fontsize=10,
            color='black',
            ha='center',
            va='center'
        )

    plt.title(f"Landmark Indices (Numbers Only)\n{npy_path.name}")
    plt.axis('equal')
    plt.gca().invert_yaxis()
    plt.grid(alpha=0.2)
    plt.show()

if __name__ == "__main__":
    visualize_landmark_numbers_only("data_pro")
