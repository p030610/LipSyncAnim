import numpy as np
import matplotlib.pyplot as plt
import random
import os
from pathlib import Path
from alignment import ProcrustesAligner

def check_alignment():
    template_path = "standard_face_40.npy"
    if not os.path.exists(template_path):
        print("오류: make_template.py를 먼저 실행하여 공식 템플릿을 생성하세요.")
        return

    aligner = ProcrustesAligner(template_path)
    
    # 1. 랜덤 선택 복원: 테스트용 npy 파일 탐색
    npy_dir = Path("landmarks_npy")
    all_files = list(npy_dir.rglob("*.npy"))
    if not all_files:
        print(f"오류: {npy_dir} 디렉토리에서 .npy 파일을 찾을 수 없습니다.")
        return
    
    # 랜덤으로 하나의 파일 선택
    target_file = random.choice(all_files)
    lm_raw = np.load(target_file).reshape(40, 3)

    # 2. 정렬 수행 (이동 및 보정 적용)
    aligned_pts, R, origin, scale = aligner.align(lm_raw)

    # 3. 【이동 유효성 검증】 수치 변화 출력
    print(f"--- 이동 유효성 검증 ({target_file.name}) ---")
    print(f"원본 좌표의 첫 번째 포인트: {lm_raw[0]}")  # 일반적으로 수백 단위의 픽셀 값
    print(f"정렬 후 첫 번째 포인트: {aligned_pts[0]} (템플릿 스케일 범위 내에 있어야 함)")
    print(f"평행 이동 중심 (Origin): {origin}")
    print(f"----------------------")

    # 4. 시각화를 통한 비교
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # --- 왼쪽: 원본 좌표 ---
    ax1.scatter(lm_raw[:, 0], lm_raw[:, 1], c='gray', alpha=0.5)
    ax1.set_title(f"BEFORE: Raw Pixels\n{target_file.name}")
    ax1.invert_yaxis()
    ax1.axis('equal')

    # --- 오른쪽: 표준 공간으로 정렬된 결과 ---
    # 파란색 투명 원은 목표 템플릿
    ax2.scatter(
        aligner.template[:, 0], aligner.template[:, 1],
        s=200, edgecolors='blue', facecolors='none',
        alpha=0.3, label='Standard Template'
    )
    
    # 빨간 점은 정렬된 결과
    ax2.scatter(
        aligned_pts[:, 0], aligned_pts[:, 1],
        s=40, c='red', edgecolors='k',
        label='Aligned Result'
    )

    # 각 포인트가 어디로 이동했는지 시각화하기 위한 연결선
    for i in range(40):
        ax2.plot(
            [aligner.template[i, 0], aligned_pts[i, 0]],
            [aligner.template[i, 1], aligned_pts[i, 1]],
            'k-', lw=0.5, alpha=0.2
        )

    ax2.axhline(0, color='black', alpha=0.3)
    ax2.axvline(0, color='black', alpha=0.3)
    ax2.set_title("AFTER: Procrustes Aligned\n(Red dots matched to Blue circles)")
    ax2.axis('equal')
    ax2.invert_yaxis()  # Y축을 아래 방향으로 고정
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    check_alignment()
