import os
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import random

# ============================================================================
# 1. 配置 (请根据你的机器实际路径微调)
# ============================================================================
class Config:
    def __init__(self):
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        # 原图根目录
        self.img_root = self.root_dir / "data/processed/masked_landmark"
        # 坐标根目录
        self.mask_coord_root = self.root_dir / "mask_coordinates"
        # 输出结果文件名
        self.output_path = Path("dynamic_perfect_check.jpg")

def run_verify():
    cfg = Config()
    print(f"🚀 启动验证程序...")
    print(f"📂 正在扫描坐标目录: {cfg.mask_coord_root}")

    # 1. 递归查找所有 meta.csv
    all_meta_paths = list(cfg.mask_coord_root.rglob("meta.csv"))
    print(f"📊 共发现 {len(all_meta_paths)} 个视频的坐标记录 (meta.csv)")

    if not all_meta_paths:
        print("❌ 错误：未找到任何 meta.csv，请检查 self.mask_coord_root 路径是否正确！")
        return

    random.shuffle(all_meta_paths)
    samples = []
    
    # 2. 尝试寻找 9 个有效样本
    for meta_p in all_meta_paths:
        if len(samples) >= 9: break
        
        vid_dir = meta_p.parent
        vid_id = vid_dir.name  # 例如 P2_31
        
        # 定位原图目录 (根据你提供的结构: masked_landmark/{vid}/original/)
        orig_dir = cfg.img_root / vid_id / "original"
        
        print(f"🔎 检查视频 {vid_id}: ", end="")
        if not orig_dir.exists():
            print(f"跳过 (找不到原图目录: {orig_dir})")
            continue
            
        try:
            df = pd.read_csv(meta_p)
            rois = np.load(vid_dir / "lip_rois.npy")
            
            # 随机抽该视频里的一行
            row = df.sample(n=1).iloc[0]
            fname = row['filename'].replace("_mask", "") # 确保找的是原图
            img_p = orig_dir / fname
            
            # 获取该文件在 CSV 中的物理行号，确保 index 对应 npy
            row_idx = df[df['filename'] == row['filename']].index[0]
            
            if img_p.exists() and row_idx < len(rois):
                samples.append({
                    'img_p': img_p,
                    'roi': rois[row_idx],
                    'vid': vid_id,
                    'fname': fname,
                    'row_idx': row_idx
                })
                print(f"成功获取样本: {fname}")
            else:
                print(f"跳过 (图片缺失或索引越界)")
        except Exception as e:
            print(f"跳过 (读取出错: {e})")

    if not samples:
        print("❌ 最终未收集到任何有效样本，请检查路径对应逻辑。")
        return

    # 3. 绘图展示：坐标是多少，我们就当场挖多大的洞
    print(f"🎨 正在生成对比图...")
    plt.figure(figsize=(20, 18))
    
    for i, s in enumerate(samples):
        # 读取原图
        img = cv2.imread(str(s['img_p']))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 实时根据 .npy 坐标挖洞
        x, y, w, h = map(int, s['roi'])
        img_dynamic = img.copy()
        # 将 ROI 区域涂黑 (模拟黑洞)
        img_dynamic[y:y+h, x:x+w, :] = 0
        
        # 画绿框线确认
        cv2.rectangle(img_dynamic, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        plt.subplot(3, 3, i + 1)
        plt.imshow(img_dynamic)
        plt.title(f"ID: {s['vid']} | Row: {s['row_idx']}\nFile: {s['fname']}", fontsize=10)
        plt.axis('off')

    plt.tight_layout()
    plt.savefig(cfg.output_path)
    print(f"✅ 验证图已保存至: {cfg.output_path.resolve()}")
    print("💡 观察重点：如果绿框和实时挖出的黑洞完美对齐，说明坐标数据 100% 可用！")

if __name__ == "__main__":
    run_verify()