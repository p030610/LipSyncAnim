import os
import sys
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

# ==============================================================================
# PATH CONFIGURATION
# Automatically detect project root based on this script's location.
# ==============================================================================
CURRENT_FILE = Path(__file__).resolve()
# This file is in src/engine/, so project root is 3 levels up
ROOT_DIR = CURRENT_FILE.parent.parent.parent

# Add ROOT_DIR to sys.path to ensure absolute imports work
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

def run_evaluation(gen_root, gt_root, output_csv="eval_report.csv", target_size=(96, 96), debug_limit=5):
    """
    Evaluates generated frames against Ground Truth (GT) from data/processed/Image.
    """
    results = []

    # Get generated folders (e.g., P3_1_c) from inference_results
    gen_folders = [
        f for f in os.listdir(gen_root)
        if os.path.isdir(os.path.join(gen_root, f))
    ]

    print(f"\n--- [Evaluation Start] ---")
    print(f"Target resolution: {target_size}\n")

    for folder in tqdm(gen_folders, desc="Processing videos"):
        # key: e.g., "P3_1" from "P3_1_c"
        key = folder.replace("_c", "") if folder.endswith("_c") else folder
        px = key.split("_")[0]  # e.g., "P3"

        gen_dir = os.path.join(gen_root, folder)
        # GT folder: project_root/data/processed/Image/P3_roi
        gt_dir = os.path.join(gt_root, f"{px}_roi")

        if not os.path.exists(gt_dir):
            # print(f"[WARN] GT dir not found: {gt_dir}")
            continue

        gen_images = sorted([f for f in os.listdir(gen_dir) if f.endswith(".png")])
        if len(gen_images) == 0:
            continue

        total_gen = len(gen_images)
        matched = 0

        for gen_name in gen_images:
            try:
                # Get frame index from "0001.png" -> 1
                frame_idx = int(os.path.splitext(gen_name)[0])
            except ValueError:
                continue

            # Try multiple GT filename patterns to ensure compatibility
            possible_gt_names = [
                f"{key}_f{frame_idx}.jpg",   # P3_1_f1.jpg
                f"{key}_fx{frame_idx}.jpg",  # P3_1_fx1.jpg
                f"{key}_{frame_idx:04d}.jpg" # P3_1_0001.jpg
            ]

            gt_path = None
            for name in possible_gt_names:
                temp_path = os.path.join(gt_dir, name)
                if os.path.exists(temp_path):
                    gt_path = temp_path
                    break

            if gt_path is None:
                continue

            # Load images
            img_gen = cv2.imread(os.path.join(gen_dir, gen_name))
            img_gt = cv2.imread(gt_path)

            if img_gen is None or img_gt is None:
                continue

            # Resize GT to match GEN resolution (96x96)
            img_gt_resized = cv2.resize(img_gt, target_size, interpolation=cv2.INTER_AREA)

            # Calculate PSNR & SSIM
            psnr_val = compute_psnr(img_gt_resized, img_gen, data_range=255)
            ssim_val = compute_ssim(img_gt_resized, img_gen, channel_axis=2, data_range=255)

            results.append({
                "video": key,
                "frame": frame_idx,
                "psnr": psnr_val,
                "ssim": ssim_val
            })
            matched += 1

        if matched > 0:
            print(f"[MATCH] {key}: {matched}/{total_gen} frames evaluated.")

    # Save summary report
    if len(results) == 0:
        print("\n[ERROR] No matching frame pairs found. Check your file naming.")
        return

    df = pd.DataFrame(results)
    final_output = ROOT_DIR / output_csv
    df.to_csv(final_output, index=False)

    print("\n" + "=" * 60)
    print("Evaluation Complete!")
    print(f"Mean PSNR: {df['psnr'].mean():.2f} dB")
    print(f"Mean SSIM: {df['ssim'].mean():.4f}")
    print(f"Report saved to: {final_output}")
    print("=" * 60)

if __name__ == "__main__":
    # Base paths relative to ROOT_DIR
    GEN_PATH = ROOT_DIR / "inference_results"
    GT_PATH = ROOT_DIR / "data" / "processed" / "Image"

    run_evaluation(
        gen_root=str(GEN_PATH),
        gt_root=str(GT_PATH),
        output_csv="evaluation_report.csv"
    )