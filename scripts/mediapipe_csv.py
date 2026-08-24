import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import mediapipe as mp

# ================= 1. 配置路径 =================
# 确保指向你保存 3D npy 的新目录
NPY_ROOT = Path("data/processed/mediapipe_3d_single/landmarks")
OUTPUT_CSV = Path("data/processed/global_landmarks_3d.csv")

# 必须与提取脚本中的 LIP_INDICES 顺序完全一致
LIP_INDICES = sorted(list(set([idx for conn in mp.solutions.face_mesh.FACEMESH_LIPS for idx in conn])))

def create_global_csv_3d():
    all_data = []
    
    # 递归查找所有 3D npy 文件
    npy_files = sorted(list(NPY_ROOT.glob("**/*.npy")))
    
    if not npy_files:
        print(f"❌ 未在 {NPY_ROOT} 找到任何 .npy 文件，请检查路径。")
        return

    print(f"正在汇总 {len(npy_files)} 个帧的 3D 数据...")
    
    # 定义轴名称，对应 i % 3 的结果
    axes = ['x', 'y', 'z']

    for npy_path in tqdm(npy_files):
        # 加载单帧数据 (Points, 3)
        coords = np.load(npy_path) 
        
        # 验证维度是否为 3D
        if coords.shape[1] != 3:
            print(f"⚠️ 警告: 文件 {npy_path.name} 的维度是 {coords.shape[1]}D 而非 3D。")
            # 如果是 2D 数据，这里会自动报错或跳过，确保数据纯净
        
        # 将 (N, 3) 拉平为 (3*N,) 的一维向量
        # 顺序为: x0, y0, z0, x1, y1, z1...
        flat_coords = coords.flatten()
        
        # 记录元数据
        row = {
            "sequence": npy_path.parent.name,
            "frame": npy_path.stem
        }
        
        # 填充 3D 坐标列
        for i, val in enumerate(flat_coords):
            # i // 3 得到当前是第几个点
            point_idx = LIP_INDICES[i // 3]
            # i % 3 得到当前是 x, y 还是 z
            axis = axes[i % 3]
            
            row[f"pt{point_idx}_{axis}"] = val
            
        all_data.append(row)

    # 转换为 DataFrame 并保存
    df = pd.DataFrame(all_data)
    
    # 按照 sequence 和 frame 排序，确保时序基本正确
    df = df.sort_values(['sequence', 'frame']).reset_index(drop=True)
    
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"✅ 全局 3D CSV 已生成: {OUTPUT_CSV}")
    print(f"表格形状: {df.shape} (行数=帧数, 列数=元数据 + {len(LIP_INDICES)*3}个坐标)")

if __name__ == "__main__":
    create_global_csv_3d()