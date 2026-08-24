import os
import sys
import cv2
import subprocess
import shutil
from tqdm import tqdm
from pathlib import Path

# ==============================================================================
# [PATH CONFIGURATION]
# Automatically locate the project root
# ==============================================================================
CURRENT_FILE = Path(__file__).resolve()
# Assuming script is in src/engine/, project root is 3 levels up
ROOT_DIR = CURRENT_FILE.parent.parent.parent 

if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

def create_video_with_gt_size(gen_folder, gt_root, output_mp4, fps=30):
    """
    Resizes generated images to match Ground Truth dimensions and compiles them into a video.
    """
    # 1. Parse Folder & Key Information
    # Example: gen_folder="P3_4_c" -> key="P3_4", subject_id="P3"
    folder_name = os.path.basename(gen_folder.rstrip('/'))
    
    if folder_name.endswith("_c"):
        key = folder_name[:-2] # Remove "_c" suffix
    else:
        key = folder_name
    
    subject_id = key.split('_')[0] # Extract "P3"
    # Target GT path: data/processed/Image/P3_roi
    gt_dir = os.path.join(gt_root, f"{subject_id}_roi")

    # 2. Collect Generated Frame Sequence
    gen_images = sorted([img for img in os.listdir(gen_folder) if img.endswith(".png")])
    if not gen_images:
        print(f"[Error] No PNG images found in {gen_folder}")
        return

    # 3. Create Temporary Workspace for Resizing
    temp_dir = os.path.join(gen_folder, "temp_render")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir, exist_ok=True)
    
    print(f"--- [Video Creator] Processing Subject: {subject_id} ---")
    print(f"Matching GT dimensions and resizing frames...")
    
    # Progress bar for the resizing task
    for img_name in tqdm(gen_images, desc="Resizing", unit="frame"):
        try:
            # Extract frame index from filename (e.g., '0001.png' -> 1)
            frame_idx = int(os.path.splitext(img_name)[0])
        except ValueError:
            continue

        # Target GT filename: e.g., P3_4_f0.jpg
        gt_name = f"{key}_f{frame_idx}.jpg"
        gt_path = os.path.join(gt_dir, gt_name)
        
        # If _f pattern fails, try _fx pattern
        if not os.path.exists(gt_path):
            gt_path = os.path.join(gt_dir, f"{key}_fx{frame_idx}.jpg")

        gen_path = os.path.join(gen_folder, img_name)
        frame_gen = cv2.imread(gen_path) # Original 96x96 frame

        if frame_gen is None:
            continue

        # Resize logic: Restore to GT original dimensions if available
        if os.path.exists(gt_path):
            frame_gt = cv2.imread(gt_path)
            if frame_gt is not None:
                target_h, target_w = frame_gt.shape[:2]
                # High-quality interpolation for upscaling
                final_frame = cv2.resize(frame_gen, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
            else:
                final_frame = frame_gen
        else:
            final_frame = frame_gen

        # Write resized frame to temporary folder
        cv2.imwrite(os.path.join(temp_dir, img_name), final_frame)

    # 4. FFmpeg Synthesis
    # Using libx264 for high compatibility and CRF 18 for high quality
    ffmpeg_cmd = [
        'ffmpeg', '-y',
        '-r', str(fps),
        '-i', os.path.join(temp_dir, '%04d.png'),
        '-vcodec', 'libx264',
        '-crf', '18',
        '-pix_fmt', 'yuv420p',
        output_mp4
    ]

    try:
        print("\nStarting FFmpeg synthesis...")
        subprocess.run(ffmpeg_cmd, check=True)
        print(f"\n[Success] Video generated: {output_mp4}")
    except Exception as e:
        print(f"\n[Error] FFmpeg synthesis failed: {e}")
    finally:
        # Clean up temporary frames
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

if __name__ == "__main__":
    # --- Standardized Paths ---
    # Input: project_root/inference_results/P3_4_c
    GEN_FOLDER = ROOT_DIR / "inference_results" / "P3_4_c"
    
    # GT Root: project_root/data/processed/Image
    GT_ROOT = ROOT_DIR / "data" / "processed" / "Image"
    
    # Use folder name for output filename
    folder_basename = GEN_FOLDER.name
    OUTPUT_PATH = ROOT_DIR / f"{folder_basename}.mp4"

    # Execute Synthesis
    create_video_with_gt_size(
        gen_folder=str(GEN_FOLDER),
        gt_root=str(GT_ROOT),
        output_mp4=str(OUTPUT_PATH),
        fps=30
    )