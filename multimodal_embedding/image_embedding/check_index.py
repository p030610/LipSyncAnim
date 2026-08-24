import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from alignment import CanonicalAligner
import random
from datetime import datetime

def check_landmark_indices():
    # 1. 랜드마크 파일이 있는 경로 (본인 설정에 맞게 수정)
    npy_root = Path("data/processed/landmarks")

    # (추가) 저장 폴더
    save_dir = Path("outputs/landmark_vis_before_canonical")
    save_dir.mkdir(parents=True, exist_ok=True)

    # 파일 목록 가져오기
    all_files = list(npy_root.rglob("*.npy"))
    if not all_files:
        print(f"❌ {npy_root} 경로에 .npy 파일이 없습니다.")
        return

    # 2. 랜덤으로 파일 하나 선택해서 로드
    target_file = random.choice(all_files)
    print(f"🔍 Checking file: {target_file}")

    lm = np.load(target_file).reshape(-1, 2)

    aligner = CanonicalAligner()
    am, _s = aligner.align(lm)

    print(am)
    print(lm)

    # 3. 시각화 (번호 그리기) - canonical alignment 전
    fig1 = plt.figure(figsize=(12, 12))

    plt.scatter(lm[:, 0], -lm[:, 1], c='red', s=30)

    for i, (x, y) in enumerate(lm):
        plt.text(x, -y, str(i), fontsize=14, color='blue', fontweight='bold')

    plt.title(f"Landmark Indices (Total: {len(lm)})")
    plt.axis('equal')
    plt.grid(True)

    # (추가) 저장: canonical alignment 전 이미지
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = save_dir / f"{target_file.stem}_before_canonical_{ts}.png"
    fig1.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"✅ Saved (before canonical): {out_path}")

    # 3. 시각화 (번호 그리기) - canonical alignment 후
    plt.figure(figsize=(12, 12))

    plt.scatter(am[:, 0], -am[:, 1], c='red', s=30)

    for i, (x, y) in enumerate(am):
        plt.text(x, -y, str(i), fontsize=14, color='blue', fontweight='bold')

    plt.title(f"Landmark Indices (Canonical)(Total: {len(am)})")
    plt.axis('equal')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    check_landmark_indices()