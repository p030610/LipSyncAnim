import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import re

# ----------------- Configuration Paths -----------------
# Moving back one directory (..) then into data/processed/
BASE_DATA_DIR = os.path.join("data", "processed")

AUDIO_FEATURE_DIR = os.path.join(BASE_DATA_DIR, "features", "P3_16khz")
IMAGE_DIR = os.path.join(BASE_DATA_DIR, "Image", "P3_roi")

KEY = "P3_4"

AUDIO_NPY_NAME = f"{KEY}_c.npy"
AUDIO_PATH = os.path.join(AUDIO_FEATURE_DIR, AUDIO_NPY_NAME)

# Output files (saved in the current working directory)
FULL_AUDIO_CSV = f"full_audio_features_{KEY}.csv"
BINDING_CSV = f"image_to_audio_binding_{KEY}.csv"

# Regex to match image filenames (e.g., P3_1_f123.jpg or P3_1_fx123.jpg)
FX_PATTERN = re.compile(rf"^{re.escape(KEY)}_f(x)?(\d+).jpg$", re.IGNORECASE)

# ----------------- Load Full Audio Features -----------------
if not os.path.exists(AUDIO_PATH):
    raise FileNotFoundError(f"Audio feature file not found: {AUDIO_PATH}")

audio_feat = np.load(AUDIO_PATH).astype(np.float32)
T, D = audio_feat.shape
print(f"Successfully loaded audio features: {AUDIO_PATH}")
print(f"Shape: ({T}, {D}) -> Detected {T} audio frames x {D} dimensions")

# Save as CSV (One frame per row, one dimension per column)
audio_df = pd.DataFrame(audio_feat, columns=[f"dim_{i}" for i in range(D)])
audio_df.insert(0, "audio_frame_idx", range(T))
audio_df.to_csv(FULL_AUDIO_CSV, index=False)
print(f"Full audio features saved to CSV: {FULL_AUDIO_CSV} ({T} rows x {D+1} columns)")

# ----------------- Scan Image Directory -----------------
image_files = []
if not os.path.exists(IMAGE_DIR):
    raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

for f in os.listdir(IMAGE_DIR):
    if f.lower().endswith('.jpg') and f.startswith(f"{KEY}_"):
        match = FX_PATTERN.match(f)
        if match:
            fx = int(match.group(2))
            image_files.append((f, fx))

if not image_files:
    raise ValueError(f"No matching images found starting with {KEY}_ in {IMAGE_DIR}")

# Sort images by frame index (fx)
image_files.sort(key=lambda x: x[1])
print(f"Found {len(image_files)} images, Max fx = {image_files[-1][1]}")

# ----------------- Calculate Binding Features (Interpolation) -----------------
binding_records = []

for img_name, fx in tqdm(image_files, desc="Calculating image-to-audio binding"):
    # Alignment Logic: Image 50fps -> Audio 30fps (ratio 5/3)
    # pos = image_index * (target_fps / source_fps)
    pos = fx * 5.0 / 3.0
    idx_low = int(np.floor(pos))
    idx_high = int(np.ceil(pos))
    alpha = pos - idx_low

    # Boundary protection
    idx_low = min(idx_low, T - 1)
    idx_high = min(idx_high, T - 1)

    # Linear interpolation for the full 768-dim feature vector
    feat_low = audio_feat[idx_low]
    feat_high = audio_feat[idx_high]
    interpolated_feat = (1 - alpha) * feat_low + alpha * feat_high

    # Prepare feature dictionary for CSV (Flatten 768 dims)
    feat_dict = {f"dim_{i}": interpolated_feat[i] for i in range(D)}

    binding_records.append({
        "image_file": img_name,
        "fx": fx,
        "pos": round(pos, 4),
        "idx_low": idx_low,
        "idx_high": idx_high,
        "alpha": round(alpha, 4),
        "valid_no_overflow": idx_low < T and idx_high < T and pos < T,
        **feat_dict  # Unpack the 768 dimensions
    })

# ----------------- Save Results -----------------
binding_df = pd.DataFrame(binding_records)
binding_df.to_csv(BINDING_CSV, index=False)
print(f"\nImage-Audio binding complete!")
print(f"Binding table saved to: {BINDING_CSV}")
print(f"Total images processed: {len(binding_df)}")
print(f"Total columns: {len(binding_df.columns)} (Metadata + {D} Audio Dims)")