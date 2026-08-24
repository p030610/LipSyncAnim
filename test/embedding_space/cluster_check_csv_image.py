import os
import numpy as np
import shutil
from pathlib import Path
from tqdm import tqdm

def export_cluster_images_corrected(label_path, order_path, image_jpg_root, output_root="cluster_results"):
    """
    label_path: 聚类生成的 .npy 文件
    order_path: 聚类时记录的路径清单（可能是 .pt 路径）
    image_jpg_root: 原始 .jpg 图片的根目录 (./data/processed/Image)
    output_root: 整理后的输出文件夹
    """
    # 1. 初始化路径
    jpg_root = Path(image_jpg_root)
    output_path = Path(output_root)
    
    if output_path.exists():
        print(f"清理旧目录: {output_root}")
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # 2. 加载数据
    labels = np.load(label_path)
    with open(order_path, "r") as f:
        recorded_paths = [line.strip() for line in f.readlines()]

    min_len = min(len(labels), len(recorded_paths))
    
    print(f"开始分类图片，目标根目录: {image_jpg_root}")

    # 3. 执行分类
    for i in tqdm(range(min_len), desc="分类归档中"):
        cluster_id = labels[i]
        # 获取文件名（例如 P1_10_f0）
        base_name = Path(recorded_paths[i]).stem 
        
        # --- 路径转换逻辑 ---
        # 根据你的规则：P1_10_f0.jpg 应该在 Image/P1_roi/ 文件夹下
        sub_folder = f"{base_name.split('_')[0]}_roi"
        target_jpg_path = jpg_root / sub_folder / f"{base_name}.jpg"

        # 建立簇文件夹
        cluster_dir = output_path / f"cluster_{cluster_id:03d}"
        cluster_dir.mkdir(exist_ok=True)

        if target_jpg_path.exists():
            shutil.copy2(target_jpg_path, cluster_dir / f"{base_name}.jpg")
        else:
            # 如果没找到，尝试在根目录下直接找（备选方案）
            backup_path = jpg_root / f"{base_name}.jpg"
            if backup_path.exists():
                shutil.copy2(backup_path, cluster_dir / f"{base_name}.jpg")

    print(f"\n[成功] 图片已按簇分类至: {output_path.absolute()}")

if __name__ == "__main__":
    # 根据你的实际路径配置
    #LABEL_NPY = "./cluster_w/npca_64.npy"     # 聚类标签
    #ORDER_TXT = "./cluster_w/npca_64.txt"          # 记录了 pt 路径的清单
    LABEL_NPY = "./npca_largelast64.npy"     # 聚类标签
    ORDER_TXT = "./npca_largelast64.txt"          # 记录了 pt 路径的清单
    IMAGE_JPG_ROOT = "./data/processed/Image"        # 原始 JPG 根目录
    OUTPUT_DIR = "./cluster_vis_preview"             # 输出结果
    
    export_cluster_images_corrected(LABEL_NPY, ORDER_TXT, IMAGE_JPG_ROOT, OUTPUT_DIR)