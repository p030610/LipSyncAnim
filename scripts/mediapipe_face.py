import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
from tqdm import tqdm
import re

# ================= 1. 路径与初始化 =================
# 建议更换输出目录名，以区分之前的 2D 数据
SRC_ROOT = Path("data/processed/masked_landmark")
BASE_OUT = Path("data/processed/mediapipe_3d_single")
NPY_DIR = BASE_OUT / "landmarks" 
VIS_DIR = BASE_OUT / "visuals"

# 初始化旧版 API (对动漫/二次元角色兼容性更好)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.2
)

# 官方嘴唇全量索引 (40个点左右)
LIP_INDICES = sorted(list(set([idx for conn in mp_face_mesh.FACEMESH_LIPS for idx in conn])))

# ================= 2. 核心处理逻辑 =================
def process_single_frame_3d(sub_dir):
    img_dir = sub_dir / "original"
    if not img_dir.exists(): return
    
    img_paths = list(img_dir.glob("*.jpg"))
    if not img_paths: return

    current_npy_out = NPY_DIR / sub_dir.name
    current_vis_out = VIS_DIR / sub_dir.name
    current_npy_out.mkdir(parents=True, exist_ok=True)
    current_vis_out.mkdir(parents=True, exist_ok=True)

    for img_path in img_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None: continue
        h, w, _ = img_bgr.shape
        
        results = face_mesh.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        
        # --- 维度修改：从 2 改为 3 ---
        frame_coords = np.zeros((len(LIP_INDICES), 3), dtype=np.float32)

        if results.multi_face_landmarks:
            lms = results.multi_face_landmarks[0].landmark
            # 提取 3D 浮点坐标
            # x, y 是像素坐标；z 是以人脸中心为原点的相对深度
            frame_coords = np.array([
                [lms[i].x * w, lms[i].y * h, lms[i].z] for i in LIP_INDICES
            ], dtype=np.float32)
            
            # 可视化校验：绘图依然只使用 x 和 y，完全不影响预览效果
            for pt in frame_coords:
                cv2.circle(img_bgr, (int(pt[0]), int(pt[1])), 1, (0, 255, 255), -1) 
        
        # 以图片名为单位保存为 3D .npy
        save_name = img_path.stem + ".npy"
        np.save(current_npy_out / save_name, frame_coords)
        
        # 保存可视化图
        cv2.imwrite(str(current_vis_out / img_path.name), img_bgr)

# ================= 3. 执行 =================
sub_dirs = [d for d in SRC_ROOT.iterdir() if d.is_dir()]
print(f"开始 3D 逐帧提取... 坐标维度：(N, 3)")

for s_dir in tqdm(sub_dirs):
    process_single_frame_3d(s_dir)

print(f"\n 3D 提取完成！数据位置: {NPY_DIR}")