import os
import re
import torch
import soundfile as sf
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from tqdm import tqdm
from pathlib import Path

# =========================
# Config
# =========================
DATA_ROOT = "./data"
FEAT_ROOT = "./features"
MODEL_ID = "facebook/wav2vec2-base"
TARGET_SR = 16000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# Load model
# =========================
print(f"Using device: {DEVICE}")
processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
model = Wav2Vec2Model.from_pretrained(MODEL_ID)
model.to(DEVICE)
model.eval()

os.makedirs(FEAT_ROOT, exist_ok=True)

def normalize_filename(filename):

    return re.sub(r'\d+', lambda m: str(int(m.group(0))), filename)

# =========================
# Traverse Px_16khz folders
# =========================
px_folders = sorted([
    d for d in os.listdir(DATA_ROOT)
    if d.startswith("P") and d.endswith("_16khz")
])

for px in px_folders:
    px_dir = os.path.join(DATA_ROOT, px)
    out_dir = os.path.join(FEAT_ROOT, px)
    os.makedirs(out_dir, exist_ok=True)

    wav_files = sorted([
        f for f in os.listdir(px_dir)
        if f.lower().endswith(".wav")
    ])

    print(f"\nProcessing {px}: {len(wav_files)} files")

    for wav_name in tqdm(wav_files, desc=px):
        wav_path = os.path.join(px_dir, wav_name)

        raw_stem = Path(wav_name).stem  
        clean_name = normalize_filename(raw_stem) 

        # -------------------------
        # Load audio
        # -------------------------
        speech, sr = sf.read(wav_path)
        if sr != TARGET_SR:
            raise ValueError(f"Sample rate mismatch: {wav_path} ({sr} != {TARGET_SR})")

        # -------------------------
        # Feature extraction
        # -------------------------
        inputs = processor(
            speech,
            sampling_rate=sr,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = model(
                inputs.input_values.to(DEVICE),
                output_hidden_states=True,
                return_dict=True
            )

        c_t = outputs.last_hidden_state

        # -------------------------
        # Save
        # -------------------------
        save_path = os.path.join(out_dir, f"{clean_name}_c.npy")
        
        np.save(
            save_path,
            c_t.squeeze(0).cpu().numpy()
        )

        del speech, inputs, outputs, c_t
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

print("\nProcessing complete. All filenames normalized (e.g., P1_001 -> P1_1).")