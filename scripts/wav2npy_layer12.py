import os
import re
import torch
import soundfile as sf
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from tqdm import tqdm
from pathlib import Path

# ==========================================
# 1. Paths and model configuration
# ==========================================
# Modified data root
DATA_ROOT = "data/raw/audio"
# Feature output directory (layer12 suffix recommended)
FEAT_ROOT = "data/processed/features_layer12"
MODEL_ID = "facebook/wav2vec2-base"
TARGET_SR = 16000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================
# 2. Model initialization
# ==========================================
print(f"Using device: {DEVICE}")
processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
model = Wav2Vec2Model.from_pretrained(MODEL_ID)
model.to(DEVICE)
model.eval()

os.makedirs(FEAT_ROOT, exist_ok=True)

def normalize_filename(filename):
    """Filename normalization: remove redundant zeros (e.g., P1_001 -> P1_1)."""
    return re.sub(r'\d+', lambda m: str(int(m.group(0))), filename)

# ==========================================
# 3. Run extraction pipeline
# ==========================================
# Scan folders matching P*_16khz pattern
px_folders = sorted([
    d for d in os.listdir(DATA_ROOT)
    if d.startswith("P") and d.endswith("_16khz")
])

if not px_folders:
    print(f"Warning: no folders matching P*_16khz found in {DATA_ROOT}!")

for px in px_folders:
    px_dir = os.path.join(DATA_ROOT, px)
    # Keep output structure consistent with input
    out_dir = os.path.join(FEAT_ROOT, px)
    os.makedirs(out_dir, exist_ok=True)

    wav_files = sorted([
        f for f in os.listdir(px_dir)
        if f.lower().endswith(".wav")
    ])

    print(f"\n>>> Processing folder {px}: {len(wav_files)} audio files")

    for wav_name in tqdm(wav_files, desc=f"Progress {px}"):
        wav_path = os.path.join(px_dir, wav_name)

        # Get raw filename for normalization
        raw_stem = Path(wav_name).stem
        clean_name = normalize_filename(raw_stem)

        # -------------------------
        # Load audio (sf.read is faster than librosa)
        # -------------------------
        try:
            speech, sr = sf.read(wav_path)
            if sr != TARGET_SR:
                raise ValueError(f"Sample rate mismatch: {wav_path} should be {TARGET_SR}Hz, but got {sr}Hz")
        except Exception as e:
            print(f"Skipping corrupted file {wav_name}: {e}")
            continue

        # -------------------------
        # Forward pass to extract hidden states
        # -------------------------
        inputs = processor(
            speech,
            sampling_rate=sr,
            return_tensors="pt"
        )

        with torch.no_grad():
            # output_hidden_states must be enabled to access intermediate layers
            outputs = model(
                inputs.input_values.to(DEVICE),
                output_hidden_states=True,
                return_dict=True
            )

        # -------------------------
        # Extract and save layer 12 features
        # -------------------------
        # hidden_states layout:
        # [0]: CNN feature extractor output (Layer 0)
        # [1–12]: Transformer layer outputs
        # We follow the paper recommendation and use layer 12
        layer_12_feat = outputs.hidden_states[12]

        # Save as numpy array with shape [Time, 668]
        save_path = os.path.join(out_dir, f"{clean_name}_c.npy")
        
        np.save(
            save_path,
            layer_12_feat.squeeze(0).cpu().numpy()
        )

        # Clear GPU memory to prevent accumulation
        del speech, inputs, outputs, layer_12_feat
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

print(f"\n[Done] Layer-12 features have been saved to: {FEAT_ROOT}")
