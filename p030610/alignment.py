import numpy as np
import torch
from dataclasses import dataclass

@dataclass
class AlignmentParams:
    """
    변환 정보를 저장해두는 객체입니다.
    나중에 입모양을 원래 영상에 합성(Reconstruction)할 때 필요합니다.
    """
    center: np.ndarray  # (2,) Translation
    scale: float        # Scalar Scale
    angle: float        # Radians Rotation
    
    def to_tensor(self):
        # 텐서 변환이 필요한 경우 사용
        return torch.tensor(self.center), torch.tensor(self.scale), torch.tensor(self.angle)

class CanonicalAligner:
    def __init__(self, corner_idx=(7, 25)):
        """
        corner_idx: 입꼬리 왼쪽(7), 오른쪽(25) 인덱스 (데이터셋 랜드마크 구조에 맞춰 수정)
        """
        self.L, self.R = corner_idx

    def align(self, landmarks: np.ndarray) -> (np.ndarray, AlignmentParams):
        """
        [Forward] Raw Landmarks -> Canonical (Aligned) Landmarks
        입력을 정면을 보고, 크기가 정규화된 상태로 변환합니다.
        
        Return:
            aligned_lm: (N, 2) 정렬된 랜드마크
            params: 나중에 복구할 때 쓸 변환 파라미터
        """
        x = landmarks.reshape(-1, 2).astype(np.float32)
        
        # 1. Center (Translation) - 입꼬리 중점 기준
        # 무게중심(mean)보다 입꼬리 중점이 입의 위치를 잡는 데 더 안정적입니다.
        center = 0.5 * (x[self.L] + x[self.R])
        x_centered = x - center

        # 2. Rotation (Alignment) - 입꼬리 각도 계산
        # 입꼬리가 수평이 되도록 회전합니다.
        delta = x[self.R] - x[self.L]
        angle = np.arctan2(delta[1], delta[0]) # 현재 기울기
        
        c, s = np.cos(-angle), np.sin(-angle)  # 반대로 회전 (-angle)
        R_mat = np.array([[c, -s], [s, c]], dtype=np.float32)
        
        x_rotated = x_centered @ R_mat.T

        # 3. Scale (Normalization) - 입 너비 기준
        width = np.linalg.norm(delta)
        scale = width if width > 1e-6 else 1.0
        
        x_aligned = x_rotated / scale

        

        # 파라미터 저장 (복구용)
        params = AlignmentParams(center=center, scale=scale, angle=angle)
        
        return x_aligned, params

    def restore(self, canonical_lm: np.ndarray, params: AlignmentParams) -> np.ndarray:
        """
        [Inverse] Canonical Landmarks -> Original Pose Landmarks
        모델이 생성한 입모양(canonical)을 타겟 영상의 포즈(params)에 맞춰 복구합니다.
        """
        x = canonical_lm.reshape(-1, 2).astype(np.float32)

        # 1. Scale 복구
        x = x * params.scale

        # 2. Rotation 복구 (원래 각도로 +angle 회전)
        c, s = np.cos(params.angle), np.sin(params.angle)
        R_inv = np.array([[c, -s], [s, c]], dtype=np.float32)
        
        x = x @ R_inv.T

        # 3. Translation 복구
        x = x + params.center

        return x