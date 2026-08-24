import numpy as np
from collections import Counter

path = "data/processed/moco_landmark_out_teeth_overfit/final_all_labels.npy"

# { "path/to/file.npy": label, ... }
d = np.load(path, allow_pickle=True).item()

print(f"Loaded: {path}")
print(f"Total entries: {len(d)}")

# 라벨 분포 요약
cnt = Counter(d.values())
print("\n[Label distribution]")
for lbl, c in sorted(cnt.items(), key=lambda x: (x[0] == -1, x[0])):  # -1을 맨 뒤로(원하면 바꿔도 됨)
    print(f"  label {lbl:>3}: {c}")

# 상위 몇 개 샘플 출력
print("\n[First 30 items]")
for i, (k, v) in enumerate(d.items()):
    print(f"{i:04d} | {v:>3} | {k}")
    if i >= 29:
        break