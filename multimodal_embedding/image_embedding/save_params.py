import os
import numpy as np
from pathlib import Path
from tqdm import tqdm
from alignment import CanonicalAligner  # 아까 만든 alignment.py

def process_and_save_params(npy_root, save_root):
    """
    모든 랜드마크 파일에 대해:
    1. Canonical Alignment를 수행하여 '얼마나 돌아갔는지(Params)' 계산
    2. 그 파라미터(Center, Scale, Angle)를 .npy로 저장
    """
    npy_root = Path(npy_root)
    save_root = Path(save_root)
    
    # 재귀적으로 모든 .npy 파일 찾기
    all_paths = sorted(list(npy_root.rglob("*.npy")))
    print(f"Found {len(all_paths)} landmark files to process.")
    
    # 정렬기 초기화 (입꼬리 인덱스 확인 필수! 예: 0, 6)
    aligner = CanonicalAligner(corner_idx=(0, 6))
    
    for p in tqdm(all_paths):
        try:
            # 1. 원본 랜드마크 로드
            lm = np.load(p)
            
            # 2. 파라미터 추출 (Align 수행하면서 부산물로 얻음)
            # aligned_lm은 여기선 필요 없어서 버림 (_)
            _, params = aligner.align(lm) 
            
            # 3. 파라미터를 1차원 벡터로 변환 [cx, cy, scale, angle]
            # 나중에 복구할 때 이 순서대로 꺼내 쓰면 됨
            param_vec = np.array([
                params.center[0], 
                params.center[1], 
                params.scale, 
                params.angle
            ], dtype=np.float32)
            
            # 4. 저장 경로 만들기 (원본 폴더 구조 유지)
            # 예: data/processed/landmarks/clip1/frame01.npy 
            # -> data/processed/pose_params/clip1/frame01.npy
            rel_path = p.relative_to(npy_root)
            save_path = save_root / rel_path
            
            save_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(save_path, param_vec)
            
        except Exception as e:
            print(f"Error processing {p}: {e}")

if __name__ == "__main__":
    # [설정] 경로를 본인 환경에 맞게 수정하세요
    NPY_ROOT = "data/processed/landmarks"       # 원본 랜드마크 경로
    PARAM_SAVE_ROOT = "data/processed/pose_params" # 파라미터 저장될 경로
    
    process_and_save_params(NPY_ROOT, PARAM_SAVE_ROOT)


# # [가상 코드: Inference 단계]

# # 1. 저장해둔 파라미터 로드
# param_vec = np.load("data/processed/pose_params/clip1/frame01.npy")
# params = AlignmentParams(
#     center=param_vec[:2], 
#     scale=param_vec[2], 
#     angle=param_vec[3]
# )

# # 2. 모델이 생성한 '정면 입모양' (예: MoCo Feature -> Decoder -> Landmark)
# generated_canon_lm = model_output... 

# # 3. 원래 각도로 복구! (이게 핵심)
# final_lm = aligner.restore(generated_canon_lm, params)

# # 4. 이제 final_lm은 고개를 돌린 상태이므로 원본 이미지에 그리면 딱 맞음