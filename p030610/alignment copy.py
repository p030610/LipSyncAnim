import numpy as np
import os
from scipy.linalg import orthogonal_procrustes

class ProcrustesAligner:
    def __init__(self, template_path="standard_face_40.npy"):
        if not os.path.exists(template_path):
            raise FileNotFoundError(f"템플릿 파일을 찾을 수 없습니다: {template_path} (먼저 make_template.py를 실행하세요)")
        
        # 공식 표준 템플릿 로드 [40, 3]
        self.template = np.load(template_path).reshape(40, 3)

        # 템플릿을 원점으로 이동하고 스케일 정규화
        self.t_mean = np.mean(self.template, axis=0)
        self.t_centered = self.template - self.t_mean
        self.t_scale = np.sqrt(np.mean(np.sum(self.t_centered**2, axis=1)))
        self.t_normed = self.t_centered / self.t_scale

    def align(self, pts_3d):
        """
        pts_3d: [40, 3] 형태의 원본 3D 픽셀 좌표
        """
        source = pts_3d.astype(np.float32).copy()
        
        # 1. [이동] 입력 포인트를 원점 (0, 0, 0) 기준으로 정렬
        s_mean = np.mean(source, axis=0)
        s_centered = source - s_mean
        
        # 2. [스케일] RMS 기준으로 크기 정규화
        s_scale = np.sqrt(np.mean(np.sum(s_centered**2, axis=1)))
        s_normed = s_centered / (s_scale + 1e-8)
        
        # 3. [회전] Procrustes 정렬의 핵심 단계 (SVD 기반)
        # 입력 데이터가 표준 템플릿과 최대한 일치하도록 회전 행렬 R 계산
        R, _ = orthogonal_procrustes(s_normed, self.t_normed)
        
        # 4. [매핑] 회전 적용 후 템플릿의 물리적 스케일로 복원
        # aligned_pts는 최종적으로 정렬된 좌표
        aligned_pts = (s_normed @ R) * self.t_scale
        
        return aligned_pts, R, s_mean, s_scale
