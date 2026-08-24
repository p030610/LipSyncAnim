import torch
import numpy as np
import pandas as pd
import os
import sys
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from pathlib import Path

# ==============================================================================
# PATH CONFIGURATION
# Using pathlib to ensure the script is portable across different environments.
# ==============================================================================

# 1. Get the absolute path of the current script
CURRENT_FILE = Path(__file__).resolve()

# 2. Derive the project root directory
# Assuming the script is located in: project_root/scripts/your_script.py
# .parent is 'scripts/', .parent.parent is 'project_root/'
ROOT_DIR = CURRENT_FILE.parent.parent

# 3. Add ROOT_DIR to sys.path to allow importing from the 'src' directory
sys.path.append(str(ROOT_DIR))

# Import the encoder model from the structured source folder
from src.models import LipAE768_EncoderOnly

def export_original_features_to_csv(input_dir, original_ckpt, output_csv):
    """
    Extracts 768-dim latent vectors from images using pre-trained weights.
    The results are saved into a CSV file for downstream analysis.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- 1. Model Setup ---
    model = LipAE768_EncoderOnly().to(device)
    
    if not os.path.exists(original_ckpt):
        print(f"--- [Error] Checkpoint file not found: {original_ckpt} ---")
        return

    # Load weights (handles both full checkpoints and raw state_dicts)
    checkpoint = torch.load(original_ckpt, map_location=device)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    print(f"--- [Status] Weights loaded successfully from: {original_ckpt} ---")

    # --- 2. Data Preparation ---
    # Scan directory for JPG files and sort them to maintain frame order
    img_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith('.jpg')])
    if not img_files:
        print(f"--- [Error] No JPG images found in: {input_dir} ---")
        return

    # Standard preprocessing pipeline for LipAE (Resize to 96x96)
    transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
    ])

    # --- 3. Feature Extraction Loop ---
    records = []
    print(f"Starting extraction for {len(img_files)} images...")

    with torch.no_grad():
        for filename in tqdm(img_files, desc="Extracting"):
            img_path = os.path.join(input_dir, filename)
            try:
                # Load, preprocess, and move to GPU/CPU
                img = transform(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
                
                # Forward pass: get the latent representation
                latent = model(img).squeeze(0).cpu().numpy()
                
                # Append filename and the 768 values
                records.append([filename] + latent.tolist())
            except Exception as e:
                print(f"\n[Warning] Failed to process {filename}: {e}")

    # --- 4. Export Results ---
    # Create a DataFrame with descriptive column headers
    columns = ['file_name'] + [f'enc_{i}' for i in range(768)]
    df = pd.DataFrame(records, columns=columns)
    df.to_csv(output_csv, index=False)
    
    print("\n" + "="*60)
    print(f"EXPORT SUCCESSFUL: {output_csv}")
    print(f"Total images processed: {len(df)}")
    print("="*60 + "\n")

if __name__ == "__main__":
    # Define relative paths based on the automatically detected ROOT_DIR
    
    # Expected Input: project_root/data/processed/Image/P3_roi
    IMAGE_DIR = ROOT_DIR / "data" / "processed" / "Image" / "P3_roi"
    
    # Expected Weights: project_root/checkpoints/lip_ae768_P3_P4.pt
    CHECKPOINT_PATH = ROOT_DIR / "checkpoints" / "Image_checkpoints" / "lip_ae768_P3_P4.pt"
    
    # Output: project_root/Image_features.csv
    RESULT_CSV = ROOT_DIR / "Image_features.csv"

    # Convert Path objects to strings for compatibility and execute
    export_original_features_to_csv(
        str(IMAGE_DIR), 
        str(CHECKPOINT_PATH), 
        str(RESULT_CSV)
    )