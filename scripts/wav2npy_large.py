import os
import re
import torch
import soundfile as sf
import numpy as np
# 关键：纯预训练模型必须用 FeatureExtractor
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
from tqdm import tqdm
from pathlib import Path

# ==========================================
# 1. Paths and model configuration
# ==========================================
DATA_ROOT = "data/raw/audio"
# 文件夹名建议改为 features_large 以作区分
FEAT_ROOT = "data/processed/features_large_layer15"
MODEL_ID = "facebook/wav2vec2-large" 
TARGET_SR = 16000

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# 对于 Large 模型，强烈建议在 GPU 上使用 float16 节省显存
TORCH_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# ==========================================
# 2. Model initialization
# ==========================================
print(f"Using device: {DEVICE} ({TORCH_DTYPE})")

# 使用 FeatureExtractor 避免 vocab.json 缺失报错
processor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)
model = Wav2Vec2Model.from_pretrained(MODEL_ID, torch_dtype=TORCH_DTYPE)

model.to(DEVICE)
model.eval()

os.makedirs(FEAT_ROOT, exist_ok=True)

def normalize_filename(filename):
    """文件名归一化：去除冗余零 (e.g., P1_001 -> P1_1)."""
    return re.sub(r'\d+', lambda m: str(int(m.group(0))), filename)

# ==========================================
# 3. Run extraction pipeline
# ==========================================
px_folders = sorted([
    d for d in os.listdir(DATA_ROOT)
    if d.startswith("P") and d.endswith("_16khz")
])

if not px_folders:
    print(f"Warning: no folders matching P*_16khz found in {DATA_ROOT}!")

for px in px_folders:
    px_dir = os.path.join(DATA_ROOT, px)
    out_dir = os.path.join(FEAT_ROOT, px)
    os.makedirs(out_dir, exist_ok=True)

    wav_files = sorted([
        f for f in os.listdir(px_dir)
        if f.lower().endswith(".wav")
    ])

    print(f"\n>>> Processing folder {px}: {len(wav_files)} audio files (Large Model)")

    for wav_name in tqdm(wav_files, desc=f"Progress {px}"):
        wav_path = os.path.join(px_dir, wav_name)

        raw_stem = Path(wav_name).stem
        clean_name = normalize_filename(raw_stem)

        try:
            speech, sr = sf.read(wav_path)
            if sr != TARGET_SR:
                print(f"Skipping {wav_name}: SR {sr} != {TARGET_SR}")
                continue
        except Exception as e:
            print(f"Skipping corrupted file {wav_name}: {e}")
            continue

        # -------------------------
        # Forward pass
        # -------------------------
        inputs = processor(
            speech,
            sampling_rate=sr,
            return_tensors="pt"
        )

        with torch.no_grad():
            # 将输入转为对应的精度 (float16 或 float32)
            input_values = inputs.input_values.to(DEVICE).to(TORCH_DTYPE)
            
            outputs = model(
                input_values,
                output_hidden_states=True,
                return_dict=True
            )

        # -------------------------
        # Extract Layer 15 (The last layer of Large)
        # -------------------------
        # Base模型最后一层是12，Large模型最后一层是15
        # hidden_states[0] 是 CNN 输出，[1-15] 是 Transformer 输出
        last_layer_feat = outputs.hidden_states[15]

        save_path = os.path.join(out_dir, f"{clean_name}_c.npy")
        
        # 保存为 float32 的 numpy 数组，确保下游兼容性，维度为 [Time, 1024]
        np.save(
            save_path,
            last_layer_feat.squeeze(0).cpu().float().numpy()
        )

        # 清理显存
        del input_values, outputs, last_layer_feat
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

print(f"\n[Done] Large-scale features (Dim: 1024) have been saved to: {FEAT_ROOT}")