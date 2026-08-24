import os
import cv2
import shutil
from tqdm import tqdm

def save_resized_frames(gen_folder, gt_root, output_base):
    """
    Resize generated images to match the original GT resolution
    and save them as image files.
    """
    # 1. Parse key and path information
    folder_name = os.path.basename(gen_folder.rstrip('/'))
    # P3_4_c -> key: P3_4
    key = folder_name[:-2] if folder_name.endswith("_c") else folder_name
    # P3_4 -> px: P3
    px = key.split('_')[0]
    
    # GT image directory, e.g., Image/P3_roi
    gt_dir = os.path.join(gt_root, f"{px}_roi")
    
    # Prepare output directory
    save_dir = os.path.join(output_base, folder_name)
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    # 2. Collect generated image sequence (0000.png, 0001.png, ...)
    gen_images = sorted([img for img in os.listdir(gen_folder) if img.endswith(".png")])
    if not gen_images:
        print(f"Error: No images found in {gen_folder}")
        return

    print(f"Resizing generated frames from {folder_name} to GT resolution...")

    # 3. Process each frame
    for img_name in tqdm(gen_images):
        # Parse frame index
        try:
            frame_idx = int(os.path.splitext(img_name)[0])
        except ValueError:
            continue

        # Corresponding GT filename format: P3_4_f0.jpg
        gt_name = f"{key}_f{frame_idx}.jpg"
        gt_path = os.path.join(gt_dir, gt_name)
        
        gen_path = os.path.join(gen_folder, img_name)
        # Read model output image (e.g., 96x96)
        frame_gen = cv2.imread(gen_path)

        if frame_gen is None:
            continue

        # If corresponding GT exists, restore original resolution
        if os.path.exists(gt_path):
            frame_gt = cv2.imread(gt_path)
            if frame_gt is not None:
                # Get original GT height and width
                target_h, target_w = frame_gt.shape[:2]
                # Resize using cubic interpolation for better quality
                final_frame = cv2.resize(
                    frame_gen,
                    (target_w, target_h),
                    interpolation=cv2.INTER_CUBIC
                )
            else:
                final_frame = frame_gen
        else:
            # If GT is not found, keep original generated frame
            final_frame = frame_gen

        # Save resized image to output directory
        cv2.imwrite(os.path.join(save_dir, img_name), final_frame)

    print(f"Resizing completed. Images saved to: {save_dir}")

if __name__ == "__main__":
    # --- Configuration ---
    # Source folder containing generated 96x96 images
    GEN_FOLDER = "./inference_results/P3_4_c"
    # GT root directory
    GT_ROOT = "./data/processed/Image"
    # Output root directory for resized images
    OUTPUT_BASE = "./resized_images"

    # Execute
    save_resized_frames(GEN_FOLDER, GT_ROOT, OUTPUT_BASE)
