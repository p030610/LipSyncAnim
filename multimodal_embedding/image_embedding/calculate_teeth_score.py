import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

# =========================================================
# 1. Face Aligner (동일함)
# =========================================================
class FaceAligner:
    def __init__(self, output_size=256):
        self.output_size = output_size
        self.left_corner_idx = 7
        self.right_corner_idx = 25

    def align(self, img, landmarks):
        lm = landmarks.reshape(-1, 2)
        left_point = lm[self.left_corner_idx]
        right_point = lm[self.right_corner_idx]

        dY = right_point[1] - left_point[1]
        dX = right_point[0] - left_point[0]
        angle = np.degrees(np.arctan2(dY, dX)) 

        center_x = (left_point[0] + right_point[0]) // 2
        center_y = (left_point[1] + right_point[1]) // 2
        center = (int(center_x), int(center_y))

        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        h, w = img.shape[:2]
        aligned_img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC)

        ones = np.ones(shape=(len(lm), 1))
        lm_homo = np.hstack([lm, ones]) 
        aligned_landmarks = np.dot(lm_homo, M.T)

        return aligned_img, aligned_landmarks

# =========================================================
# 2. TeethDetector (물리적 높이 체크 추가)
# =========================================================
class TeethDetector:
    def __init__(self):
        # 사용자 제공 인덱스 순서 (시계/반시계 연결)
        self.inner_idx = [
            8,  # 왼쪽 코너
            21, 9, 10, 11, 1, 29, 28, 27, 39, # 윗입술 라인
            26, # 오른쪽 코너
            34, 32, 36, 31, 2, 13, 18, 14, 16 # 아랫입술 라인
        ]
        
        # [NEW] 입 벌림 정도를 측정하기 위한 위/아래 대응점 인덱스
        # 이미지상 중앙에 위치한 점들 (위: 1, 11 / 아래: 2, 31)
        self.upper_mid_indices = [1, 11]
        self.lower_mid_indices = [2, 31]

    def get_robust_teeth_score(self, img, landmarks, debug=False):
        if img is None: return (0.0, None) if debug else 0.0
        
        lm = landmarks.reshape(-1, 2)

        # -----------------------------------------------------
        # [Gatekeeper 1] 물리적 높이(Vertical Gap) 체크
        # -----------------------------------------------------
        # 윗입술 중앙점들의 평균 y좌표
        upper_y = np.mean(lm[self.upper_mid_indices, 1])
        # 아랫입술 중앙점들의 평균 y좌표
        lower_y = np.mean(lm[self.lower_mid_indices, 1])
        
        mouth_height = lower_y - upper_y
        
        # 높이가 3픽셀도 안 되면 '닫힌 입'으로 간주 -> 강제 0점
        # (이미지가 256x256일 때 기준, 해상도가 매우 크다면 값 조정 필요)
        if mouth_height < 3.0:
            if debug:
                vis = img.copy()
                cv2.putText(vis, f"Closed(H={mouth_height:.1f})", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                return 0.0, vis
            return 0.0

        # -----------------------------------------------------
        # 2. 마스크 생성
        # -----------------------------------------------------
        valid_idx = [i for i in self.inner_idx if i < len(lm)]
        if len(valid_idx) < 3: return (0.0, None) if debug else 0.0
        inner_pts = lm[valid_idx].astype(np.int32)
        
        mouth_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mouth_mask, [inner_pts], 255)

        # -----------------------------------------------------
        # [Gatekeeper 2] 절대 면적 체크
        # -----------------------------------------------------
        total_mouth_pixels = cv2.countNonZero(mouth_mask)
        # 입 안쪽 면적이 20픽셀 미만이면 너무 작음 (노이즈일 확률 높음) -> 강제 0점
        if total_mouth_pixels < 20:
            return (0.0, None) if debug else 0.0

        # 상단 60% Crop (아랫니 제거)
        y_indices, _ = np.where(mouth_mask > 0)
        y_min, y_max = np.min(y_indices), np.max(y_indices)
        h = y_max - y_min
        cut_y = int(y_min + (h * 0.6))
        mouth_mask[cut_y:, :] = 0
        
        # 다시 픽셀 수 계산 (잘라낸 후)
        upper_mouth_pixels = cv2.countNonZero(mouth_mask)
        if upper_mouth_pixels < 10: 
            return (0.0, None) if debug else 0.0

        # -----------------------------------------------------
        # 3. HSV 필터링
        # -----------------------------------------------------
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv)
        
        # S < 70 (붉은기 없음), V > 70 (어둡지 않음)
        teeth_candidates = (S < 100) & (V > 30)
        final_teeth_mask = np.zeros_like(mouth_mask)
        final_teeth_mask[(teeth_candidates) & (mouth_mask > 0)] = 255
        
        teeth_pixel_count = cv2.countNonZero(final_teeth_mask)

        # -----------------------------------------------------
        # 4. Score 계산 (절대 면적 페널티 추가)
        # -----------------------------------------------------
        
        # A. 비율 점수 (면적 대비 치아 비율)
        ratio_score = teeth_pixel_count / upper_mouth_pixels
        
        # B. 밝기 점수
        if teeth_pixel_count > 0:
            teeth_v = V[final_teeth_mask > 0]
            avg_v = np.mean(teeth_v)
            med_v = np.median(V) + 1e-6
            brightness_score = avg_v / med_v
            # 밝기 비율은 최대 1.5배까지만 유의미하게 봄
            brightness_score = np.clip(brightness_score, 1.0, 1.1) / 1.1
        else:
            brightness_score = 0.0

        # [NEW] C. 크기 가중치 (Size Penalty)
        # 입이 아주 작게 열렸을 때(예: 30픽셀) 1.0점이 나오는 것을 방지
        # 입 내부 픽셀이 최소 200픽셀은 되어야 100% 신뢰 (해상도에 따라 조절)
        size_weight = np.clip(upper_mouth_pixels / 150.0, 0.0, 1.0)
        
        # 최종 점수 조합
        # 비율(Ratio) * 밝기(Brightness) * 크기 가중치(Size Weight)
        raw_score = ratio_score * brightness_score * size_weight
        
        # 스케일링 (0.0 ~ 1.0)
        # ratio_score가 보통 치아 보일때 0.3~0.5 정도 나옴.
        # 따라서 0.3 정도면 1.0에 가깝게 부스팅
        score = np.clip(raw_score * 2.5, 0.0, 1.0)

        # -----------------------------------------------------
        # 디버깅
        # -----------------------------------------------------
        if debug:
            vis_img = img.copy()
            contours, _ = cv2.findContours(mouth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_img, contours, -1, (255, 0, 0), 1)
            
            overlay = vis_img.copy()
            overlay[final_teeth_mask > 0] = (0, 255, 0)
            cv2.addWeighted(overlay, 0.6, vis_img, 0.4, 0, vis_img)
            
            info = f"Sc:{score:.2f} | H:{mouth_height:.1f} | Px:{teeth_pixel_count}"
            cv2.putText(vis_img, info, (10, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
            return score, vis_img

        return score

# =========================================================
# 3. 실행 파트
# =========================================================
def process_final():
    src_npy_root = Path("data/processed/landmarks")
    src_img_root = Path("data/processed/image_landmarks")
    dst_npy_root = Path("data/processed/landmarks_final_fix")
    
    vis_root = Path("data/vis_final_fix")
    vis_root.mkdir(parents=True, exist_ok=True)
    dst_npy_root.mkdir(parents=True, exist_ok=True)

    all_files = list(src_npy_root.rglob("*.npy"))
    aligner = FaceAligner()
    detector = TeethDetector() 
    
    vis_count = 0
    VIS_LIMIT = 500

    print("🚀 Processing with Gatekeepers (Height Check + Size Penalty)...")

    for npy_path in tqdm(all_files):
        try:
            landmarks_orig = np.load(npy_path)
            
            parent_name = npy_path.parent.name
            stem = npy_path.stem
            img_stem = stem.replace("_mask", "")
            
            candidates = [
                src_img_root / parent_name / f"{stem}.jpg",
                src_img_root / parent_name / f"{img_stem}.jpg",
                src_img_root / parent_name / f"{stem}.png",
            ]
            target_img_path = next((p for p in candidates if p.exists()), None)
            
            score = 0.0
            
            if target_img_path:
                img_orig = cv2.imread(str(target_img_path))
                if img_orig is not None:
                    lm_reshaped = landmarks_orig.reshape(-1, 2)
                    img_aligned, lm_aligned = aligner.align(img_orig, lm_reshaped)
                    
                    if vis_count < VIS_LIMIT:
                        score, vis_img = detector.get_robust_teeth_score(img_aligned, lm_aligned, debug=True)
                        if vis_img is not None:
                            cv2.imwrite(str(vis_root / f"{vis_count:03d}_{stem}.jpg"), vis_img)
                            vis_count += 1
                    else:
                        score = detector.get_robust_teeth_score(img_aligned, lm_aligned, debug=False)

            flat_landmarks = landmarks_orig.flatten()
            if flat_landmarks.size >= 81: flat_landmarks = flat_landmarks[:80]
            new_data = np.concatenate([flat_landmarks, [score]])
            
            relative_path = npy_path.relative_to(src_npy_root)
            save_path = dst_npy_root / relative_path
            save_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(save_path), new_data.astype(np.float32))

        except Exception:
            pass
    print("Done.")

if __name__ == "__main__":
    process_final()