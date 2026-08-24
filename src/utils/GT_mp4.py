import os
import sys
import re
import subprocess
import shutil
from tqdm import tqdm
from pathlib import Path

# ==============================================================================
# [PATH CONFIGURATION]
# Automatically detect project root regardless of where the script is executed.
# ==============================================================================
CURRENT_FILE = Path(__file__).resolve()
# Script is in src/engine/, project root is 3 levels up (Wav2vec2.0/)
ROOT_DIR = CURRENT_FILE.parent.parent.parent 

if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

def create_gt_video(gt_root, key, output_mp4, fps=30):
    """
    Synthesizes an MP4 video from original Ground Truth image sequences.
    """
    # 1. Locate the GT Directory
    # Example: key="P3_4" -> subject_id="P3" -> path="data/processed/Image/P3_roi"
    subject_id = key.split('_')[0] 
    gt_dir = os.path.join(gt_root, f"{subject_id}_roi")
    
    if not os.path.exists(gt_dir):
        print(f"[Error] Ground Truth directory not found: {gt_dir}")
        return

    # 2. Collect and Sort GT Images for the specific Key
    # Supports both pattern variants: key_f{index}.jpg and key_fx{index}.jpg
    pattern = re.compile(rf"^{re.escape(key)}_(?:f|fx)(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)
    
    gt_files = []
    for f in os.listdir(gt_dir):
        match = pattern.match(f)
        if match:
            frame_idx = int(match.group(1))
            gt_files.append((frame_idx, f))
            
    # Sort by frame index to ensure correct temporal order
    gt_files.sort(key=lambda x: x[0])
    
    if not gt_files:
        print(f"[Error] No images found matching prefix '{key}_f' or '{key}_fx' in {gt_dir}")
        return

    # 3. Create Temporary Staging Directory
    # Files are renamed to a sequential format (0000.jpg, 0001.jpg...) for FFmpeg
    temp_dir = os.path.join(gt_dir, "temp_gt_render")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir, exist_ok=True)
    
    print(f"--- [GT Video Creator] Processing Key: {key} ---")
    print(f"Preparing sequence (Total: {len(gt_files)} frames)...")
    
    for i, (idx, filename) in enumerate(tqdm(gt_files, desc="Copying Frames")):
        src_path = os.path.join(gt_dir, filename)
        # Sequential naming ensures FFmpeg reads them in the correct order
        dst_path = os.path.join(temp_dir, f"{i:04d}.jpg")
        shutil.copy(src_path, dst_path)

    # 4. Invoke FFmpeg for Synthesis
    # Parameters match the generation script to ensure fair comparison (CRF 18, YUV420p)
    ffmpeg_cmd = [
        'ffmpeg', '-y',
        '-r', str(fps),
        '-i', os.path.join(temp_dir, '%04d.jpg'),
        '-vcodec', 'libx264',
        '-crf', '18',
        '-pix_fmt', 'yuv420p',
        output_mp4
    ]

    try:
        print("\nStarting FFmpeg synthesis...")
        subprocess.run(ffmpeg_cmd, check=True)
        print(f"\n[Success] GT Video generated: {output_mp4}")
    except Exception as e:
        print(f"\n[Error] Synthesis failed: {e}")
    finally:
        # Clean up temporary staging directory
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

if __name__ == "__main__":
    # --- Configuration ---
    # GT Root: project_root/data/processed/Image
    GT_ROOT = ROOT_DIR / "data" / "processed" / "Image"
    
    # Target Video Identity
    VIDEO_KEY = "P3_4" 
    
    # Output: project_root/GT_P3_4.mp4
    OUTPUT_PATH = ROOT_DIR / f"GT_{VIDEO_KEY}.mp4"
    
    # Execute
    create_gt_video(
        gt_root=str(GT_ROOT), 
        key=VIDEO_KEY, 
        output_mp4=str(OUTPUT_PATH), 
        fps=30
    )