import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ==========================================
# 配置参数
# ==========================================
SRC_ROOT = "data_pro"       # 原始 121维
DST_ROOT = "data_2d_clean"  # 处理后的 81维
CSV_NAME = "dataset_mapping_2d.csv"

def strictly_strip_z():
    src_path = Path(SRC_ROOT)
    dst_path = Path(DST_ROOT)
    dst_path.mkdir(parents=True, exist_ok=True)

    all_files = sorted(list(src_path.rglob("*.npy")))
    
    # 准备存储 CSV 数据
    # 结构：文件名, 相对路径, 80个坐标值, 1个分数
    csv_headers = ["file_name", "rel_path"] + [f"val_{i}" for i in range(80)] + ["teeth_score"]
    all_data_rows = []

    print(f"🛠️ 正在进行严谨的数据切片 (121 -> 81)...")

    for p in tqdm(all_files):
        try:
            # 1. 直接读取原始二进制数据
            raw_data = np.load(p).flatten()
            if raw_data.size != 121:
                continue

            # 2. 严谨切片：去掉每个点的 Z 轴
            # 将 120 个坐标转为 (40, 3)，切掉最后一列，再展平回 80 个
            coords_3d = raw_data[:120].reshape(40, 3)
            coords_2d = coords_3d[:, :2].flatten() # 严格保持 x0, y0, x1, y1...
            
            # 3. 提取最后的牙齿分数
            score = raw_data[120]

            # 4. 合并为 81 维向量
            final_vec_81 = np.append(coords_2d, score).astype(np.float32)

            # 5. 保持物理路径存储
            rel_p = p.relative_to(src_path)
            out_p = dst_path / rel_p
            out_p.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_p, final_vec_81)

            # 6. 构造 CSV 行 (完全对应 81维 npy 的内容)
            # 这一行就是 npy 展开后的样子
            data_row = [p.name, str(rel_p)] + final_vec_81.tolist()
            all_data_rows.append(data_row)

        except Exception as e:
            print(f"Error on {p}: {e}")

    # 7. 写入 CSV
    print(f"📝 正在保存全量清单...")
    df = pd.DataFrame(all_data_rows, columns=csv_headers)
    df.to_csv(CSV_NAME, index=False)
    
    print(f"\n✅ 处理完成！")
    print(f"📊 验证：原始维度 121 -> 现维度 {final_vec_81.shape[0]}")
    print(f"💾 CSV 已生成，包含 {len(df)} 条记录，每行对应一个 npy 的完整内容。")

if __name__ == "__main__":
    strictly_strip_z()