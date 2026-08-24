import os
import torch
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# =========================
# Configuration
# =========================
MODEL_ID = "facebook/wav2vec2-base"
TARGET_SR = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def extract_features():
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
    model = Wav2Vec2Model.from_pretrained(MODEL_ID).to(DEVICE)
    model.eval()

    # Scan wav files in the current directory
    wav_files = sorted(
        f for f in os.listdir(".") if f.lower().endswith(".wav")
    )

    if not wav_files:
        return

    for wav_name in tqdm(wav_files, desc="Extracting"):
        # 1. Load audio
        speech, sr = sf.read(wav_name)
        if sr != TARGET_SR:
            continue

        # 2. Model inference
        inputs = processor(
            speech,
            return_tensors="pt",
            sampling_rate=TARGET_SR
        ).input_values.to(DEVICE)

        with torch.no_grad():
            # Last hidden state: (Seq, 768)
            outputs = model(inputs)
            feat = outputs.last_hidden_state.squeeze(0).cpu().numpy()

        # 3. Per-dimension CMVN normalization
        # This reduces recording-level amplitude variation
        feat = (feat - feat.mean(axis=0)) / (feat.std(axis=0) + 1e-6)

        # 4. Save features
        base_name = os.path.splitext(wav_name)[0]

        # Save as .npy for downstream processing
        np.save(f"{base_name}.npy", feat)

        # Save as .csv for inspection
        df_feat = pd.DataFrame(feat)
        df_feat.columns = [f"dim_{i}" for i in range(feat.shape[1])]
        df_feat.index.name = "time_step"
        df_feat.to_csv(f"{base_name}_features.csv")

if __name__ == "__main__":
    extract_features()
