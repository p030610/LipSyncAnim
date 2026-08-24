import os
import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import models, transforms

# ==============================================================================
# 1. Environment and path configuration
# ==============================================================================
CURRENT_FILE = Path(__file__).resolve()
ROOT_DIR = CURRENT_FILE.parents[2]

if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# Import the core inference function from the project
try:
    from src.engine.inference_image import run_inference_images
except ImportError:
    print("Warning: Failed to import run_inference_images from src.engine. "
          "Please ensure the file exists.")

# ==============================================================================
# 2. Model definition adapted to checkpoint structure
# ==============================================================================
class AdjustedAudioProjector(nn.Module):
    def __init__(self, dim=768):
        super(AdjustedAudioProjector, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 1024),      # net.0
            nn.BatchNorm1d(1024),      # net.1
            nn.ReLU(),                 # net.2
            nn.Linear(1024, dim)       # net.3
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(1)
        return self.net(x)

# ==============================================================================
# 3. Batch image inference
# ==============================================================================
def batch_inference_to_images(audio_root, projector_ckpt, decoder_ckpt, output_root):
    """
    Iterate over audio features and generate lip images using
    the projector and decoder models.
    """
    audio_path_obj = Path(audio_root)
    processed_count = 0

    print("--- [Image Inference Start] ---")
    print(f"Projector checkpoint: {Path(projector_ckpt).name}")
    print(f"Decoder checkpoint: {Path(decoder_ckpt).name}")

    # Recursively search for all .npy audio feature files
    for npy_path in audio_path_obj.rglob('*.npy'):
        if "_mapped" in npy_path.name:
            continue  # Skip intermediate files

        print(f"\n[Task {processed_count + 1}] Generating images for: {npy_path.name}")

        try:
            # Call the core inference module
            # This function handles:
            # audio loading -> projector mapping -> decoder generation -> image saving
            run_inference_images(
                npy_path=str(npy_path),
                projector_ckpt=str(projector_ckpt),
                decoder_ckpt=str(decoder_ckpt),
                output_root=str(output_root),
                target_fps=30
            )
            processed_count += 1
        except Exception as e:
            print(f"Failed to generate images for {npy_path.name}: {e}")

    print("-" * 60)
    print(f"Batch complete. Successfully generated images for {processed_count} files.")

if __name__ == "__main__":
    # Path configuration
    AUDIO_INPUT = ROOT_DIR / "data" / "processed" / "features"
    PROJECTOR_PATH = ROOT_DIR / "checkpoints" / "audio_visual_cluster_alignment" / "30.33.pth"
    DECODER_PATH = ROOT_DIR / "checkpoints" / "early_Image" / "1e-4_64bs.pt"
    IMAGE_OUT = ROOT_DIR / "inference_results"

    # Execute batch inference
    batch_inference_to_images(
        audio_root=str(AUDIO_INPUT),
        projector_ckpt=str(PROJECTOR_PATH),
        decoder_ckpt=str(DECODER_PATH),
        output_root=str(IMAGE_OUT)
    )
