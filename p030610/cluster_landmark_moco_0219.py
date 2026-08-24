import torch
import os
from pathlib import Path
# 确保 cluster_landmark_moco_v2.py 在同一目录下
from cluster_landmark_moco_v2 import CFG, MoCoLandmark, run_full_inference, get_device

def load_and_generate_labels(checkpoint_path: str):
    # 1. 配置初始化
    cfg = CFG()
    device = get_device()
    
    # 【重要：手动确保输出目录存在】
    # 默认 cfg.out_root 是 "contrastive_pair"
    out_dir = Path(cfg.out_root)
    if not out_dir.exists():
        print(f"Creating directory: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. 获取所有数据路径
    npy_root = Path(cfg.npy_root)
    all_paths = sorted(list(npy_root.rglob("*.npy")))
    if not all_paths:
        print(f"Error: No .npy files found in {cfg.npy_root} (Check CFG.npy_root)")
        return

    # 3. 初始化模型结构
    model = MoCoLandmark(cfg).to(device)
    
    # 4. 加载保存的权重
    print(f"Loading weights from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint)
    
    # 5. 执行完整推理过程
    # 它会自动完成：提取 -> 降维 -> 聚类 -> 保存 final_all_labels.npy
    run_full_inference(cfg, all_paths, model, device)

if __name__ == "__main__":
    # 指向你现有的权重文件
    PT_PATH = "moco_landmark_final.pt" 
    
    if Path(PT_PATH).exists():
        load_and_generate_labels(PT_PATH)
    else:
        print(f"File not found: {PT_PATH}. Please put the .pt file in the current directory.")