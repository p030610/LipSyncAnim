import os
import sys
from pathlib import Path

# Automatically locate project root
CURRENT_FILE = Path(__file__).resolve()
ROOT_DIR = CURRENT_FILE.parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from src.models.Mapping_network import AudioProjector
from src.data.dataloader_train import ImageAudioDataset

# ==============================================================================
# Core Evaluation Logic (OOM-safe)
# ==============================================================================

@torch.no_grad()
def run_diagnostic_evaluation(model, dataloader, device):
    model.eval()
    all_preds, all_targets = [], []

    print("[*] Extracting features (GPU accelerated)...")
    for batch in tqdm(dataloader, desc="Extracting"):
        target_feats = batch["image"].to(device)
        aud_feats = batch["audio_feat"].to(device)

        pred_feats = model(aud_feats)

        # Move tensors to CPU immediately to release GPU memory
        all_preds.append(F.normalize(pred_feats, p=2, dim=-1).cpu())
        all_targets.append(F.normalize(target_feats, p=2, dim=-1).cpu())

    # Concatenate in CPU memory
    all_preds = torch.cat(all_preds, dim=0)     # (N, 768)
    all_targets = torch.cat(all_targets, dim=0) # (N, 768)

    print("[*] Computing retrieval metrics (CPU memory)...")

    # Similarity matrix (N, N), computed on CPU to avoid CUDA OOM
    sim_matrix = torch.matmul(all_preds, all_targets.T)

    # Ground-truth indices are the diagonal
    targets = torch.arange(all_preds.size(0)).view(-1, 1)

    # Ranking
    _, indices = torch.sort(sim_matrix, dim=1, descending=True)

    ranks = (indices == targets).nonzero(as_tuple=True)[1] + 1
    r1 = (indices[:, :1] == targets).any(dim=1).float().mean().item()
    r5 = (indices[:, :5] == targets).any(dim=1).float().mean().item()
    r10 = (indices[:, :10] == targets).any(dim=1).float().mean().item()
    med_r = ranks.median().item()

    # Stability metric: feature variance (collapse detection)
    std = all_preds.std(dim=0).mean().item()

    return {
        "R@1": r1,
        "R@5": r5,
        "R@10": r10,
        "MedR": med_r,
        "Std": std,
        "N": all_preds.size(0),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Path configuration
    CKPT_PATH = ROOT_DIR / "checkpoints" / "audio_visual_alignment_r10" / "best_model_r10.pth"
    FEAT_DIR = ROOT_DIR / "data" / "processed" / "Image_features_768"
    AUD_DIR = ROOT_DIR / "data" / "processed" / "features"

    model = AudioProjector(dim=768).to(device)
    if CKPT_PATH.exists():
        ckpt = torch.load(str(CKPT_PATH), map_location=device)
        state_dict = (
            ckpt["model_state_dict"]
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt
            else ckpt
        )
        model.load_state_dict(state_dict)
    else:
        print(f"Model checkpoint not found: {CKPT_PATH}")
        return

    dataset = ImageAudioDataset(str(FEAT_DIR), str(AUD_DIR), use_precomputed=True)
    loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=4)

    res = run_diagnostic_evaluation(model, loader, device)

    print("\n" + "=" * 40)
    print("   Audio-Visual Alignment Evaluation Report")
    print("=" * 40)
    print(f"Total samples (N):      {res['N']}")
    print(f"1. Exact retrieval R@1:  {res['R@1']:.2%}  (target: >10%)")
    print(f"2. Broad retrieval R@10:{res['R@10']:.2%} (target: >40%)")
    print(f"3. Median Rank (MedR):  {res['MedR']:.1f}   (1 = perfect, random ≈ N/2)")
    print(f"4. Feature Std (mean):  {res['Std']:.6f}  (<0.001 indicates collapse)")

    # Integrated diagnosis
    if res["Std"] < 0.005:
        print(
            "\nDiagnosis: Severe representation collapse detected. "
            "The model likely learned to output nearly identical vectors."
        )
    elif res["R@10"] < 0.01:
        print(
            "\nDiagnosis: No effective alignment detected. "
            "Please verify interpolation ratio (5/3) and filename parsing."
        )
    elif res["MedR"] < 100:
        print(
            "\nDiagnosis: Training is highly successful. "
            "Audio and visual embeddings are strongly aligned."
        )
    else:
        print(
            "\nDiagnosis: Partial alignment achieved. "
            "Further training may improve retrieval quality."
        )

    print("=" * 40)


if __name__ == "__main__":
    main()
