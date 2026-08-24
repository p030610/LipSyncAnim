import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

# 导入你提供的模块
from alignment import ProcrustesAligner
from calculate_teeth_score import FaceAligner, TeethDetector

class FaceFeatureExtractor:
    def __init__(self, template_path="standard_face_40.npy"):
        # 初始化 3D 对齐、2D 对齐和牙齿检测器
        self.geo_aligner = ProcrustesAligner(template_path)
        self.img_aligner = FaceAligner()
        self.teeth_detector = TeethDetector()

    def process_batch(self, npy_base, img_base, save_base):
        npy_base = Path(npy_base)
        img_base = Path(img_base)
        save_base = Path(save_base)
        
        # 递归搜索所有 .npy 文件，这将自动覆盖 Px_x 等所有子目录
        all_npy_files = list(npy_base.rglob("*.npy"))
        print(f"找到 {len(all_npy_files)} 个文件，准备开始处理...")

        for npy_path in tqdm(all_npy_files):
            try:
                # 1. 确定相对路径（例如 Px_x/filename.npy），用于维持保存结构
                rel_path = npy_path.relative_to(npy_base)
                
                # 2. 寻找对应的图片文件
                # 逻辑：在 img_base 下寻找相同的子目录和文件名（换成 .jpg 或 .png）
                img_path_candidate = img_base / rel_path.with_suffix(".jpg")
                if not img_path_candidate.exists():
                    img_path_candidate = img_base / rel_path.with_suffix(".png")

                # 3. 加载并处理 3D 坐标
                lm_raw = np.load(npy_path).reshape(40, 3)
                lm_3d_aligned, _, _, _ = self.geo_aligner.align(lm_raw)

                # 4. 计算牙齿露白分数
                score = 0.0
                if img_path_candidate.exists():
                    img = cv2.imread(str(img_path_candidate))
                    if img is not None:
                        # 2D 旋转图像以便检测
                        img_aligned, lm_2d_aligned = self.img_aligner.align(img, lm_raw[:, :2])
                        score = self.teeth_detector.get_robust_teeth_score(img_aligned, lm_2d_aligned)

                # 5. 合并为 121 维特征 (120个坐标 + 1个分数)
                final_vector = np.concatenate([lm_3d_aligned.flatten(), [score]])

                # 6. 保存到新路径，保持 Px_x 目录结构
                target_save_path = save_base / rel_path
                target_save_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(str(target_save_path), final_vector.astype(np.float32))

            except Exception as e:
                print(f"\n跳过错误文件 {npy_path}: {e}")

# =========================================================
# 路径填入处
# =========================================================
if __name__ == "__main__":
    # 定义你的路径
    NPY_INPUT_ROOT = "landmarks_npy"
    IMG_INPUT_ROOT = "landmarks"
    SAVE_OUTPUT_ROOT = "data_pro"

    # 执行
    extractor = FaceFeatureExtractor(template_path="standard_face_40.npy")
    extractor.process_batch(NPY_INPUT_ROOT, IMG_INPUT_ROOT, SAVE_OUTPUT_ROOT)
    
    print("✨ 所有数据已处理并保存至:", SAVE_OUTPUT_ROOT)