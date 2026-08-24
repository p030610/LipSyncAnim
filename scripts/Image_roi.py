import os
import shutil
import re
from tqdm import tqdm

# =========================
# Config
# =========================
DATA_ROOT = "./data"
OUT_ROOT = "./Image"

os.makedirs(OUT_ROOT, exist_ok=True)

FRAME_PATTERN = re.compile(r"crop_(f\d+)")

# =========================
# Traverse Px_roi folders
# =========================
px_roi_folders = sorted([
    d for d in os.listdir(DATA_ROOT)
    if d.startswith("P")and d.endswith("_roi")
])

print(f"Found {len(px_roi_folders)} Px_roi folders")

for px_roi in px_roi_folders:
    src_px_roi_dir = os.path.join(DATA_ROOT, px_roi)
    dst_px_roi_dir = os.path.join(OUT_ROOT, px_roi)
    os.makedirs(dst_px_roi_dir, exist_ok=True)

    sub_folders = sorted([
        d for d in os.listdir(src_px_roi_dir)
        if os.path.isdir(os.path.join(src_px_roi_dir, d))
    ])

    print(f"\nProcessing {px_roi}: {len(sub_folders)} subfolders")

    for sub in tqdm(sub_folders, desc=px_roi):
        roi_img_dir = os.path.join(src_px_roi_dir, sub, "roi_imgs")

        if not os.path.isdir(roi_img_dir):
            continue

        jpg_files = [
            f for f in os.listdir(roi_img_dir)
            if f.lower().endswith(".jpg")
        ]

        for jpg in jpg_files:
            match = FRAME_PATTERN.search(jpg)
            if match is None:
                continue

            frame_tag = match.group(1)   # e.g. f10, f123
            new_name = f"{sub}_{frame_tag}.jpg"

            src_path = os.path.join(roi_img_dir, jpg)
            dst_path = os.path.join(dst_px_roi_dir, new_name)

            if os.path.exists(dst_path):
                continue

            shutil.copy2(src_path, dst_path)

print("\n All ROI images reorganized successfully.")
