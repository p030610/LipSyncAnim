import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os
import numpy as np
from pathlib import Path

from src.models.Mapping_network import AudioProjector
from src.data.dataloader_train import ImageAudioDataset 
from src.loss.Contrastive_Loss import InfoNCELoss

# ==============================================================================
# 1. Core evaluation function: R@1, R@5, R@10, and Median Rank
# ==============================================================================

@torch.no_grad()
def evaluate_alignment_metrics(model, val_loader, device):
    """
    Perform retrieval-based evaluation on the full validation set.
    """
    model.eval()
    all_preds = []
    all_targets = []
    
    for batch in val_loader:
        target_feats = batch['image'].to(device)
        aud_feats = batch['audio_feat'].to(device)
        
        # Project audio features
        pred_feats = model(aud_feats)
        
        # Normalize features for cosine similarity
        all_preds.append(F.normalize(pred_feats, p=2, dim=-1))
        all_targets.append(F.normalize(target_feats, p=2, dim=-1))
    
    # Concatenate all features (N_samples, 768)
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # Compute similarity matrix (N, N)
    sim_matrix = torch.matmul(all_preds, all_targets.T)
    
    # Sort similarities in descending order
    _, indices = torch.sort(sim_matrix, dim=1, descending=True)
    
    # Ground-truth indices correspond to diagonal positions
    targets = torch.arange(all_preds.size(0), device=device).view(-1, 1)
    
    # Recall@K
    r1 = (indices[:, :1] == targets).any(dim=1).float().mean().item()
    r5 = (indices[:, :5] == targets).any(dim=1).float().mean().item()
    r10 = (indices[:, :10] == targets).any(dim=1).float().mean().item()
    
    # Median Rank (lower is better)
    ranks = (indices == targets).nonzero(as_tuple=True)[1] + 1
    med_r = ranks.median().item()
    
    return {"R1": r1, "R5": r5, "R10": r10, "MedR": med_r}

# ==============================================================================
# 2. Training pipeline
# ==============================================================================

def train():
    # --- A. Path configuration ---
    ROOT_DIR = Path(__file__).resolve().parent.parent.parent
    FEAT_DIR = ROOT_DIR / "data" / "processed" / "Image_features_768"
    AUD_DIR = ROOT_DIR / "data" / "processed" / "features"
    SAVE_DIR = ROOT_DIR / "checkpoints" / "audio_visual_alignment_r10"
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- B. Hyperparameters ---
    batch_size = 128
    epochs = 1000
    lr = 1e-4
    val_split = 0.1
    patience = 60
    mse_weight = 1.0
    
    # --- C. Data loading ---
    full_dataset = ImageAudioDataset(str(FEAT_DIR), str(AUD_DIR), use_precomputed=True)
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )

    # --- D. Model, loss, optimizer ---
    model = AudioProjector(dim=768).to(device)
    criterion_nce = InfoNCELoss(temperature=0.05, symmetric=True).to(device)
    criterion_mse = nn.MSELoss()
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # --- E. Training loop ---
    best_r10 = 0.0
    epochs_no_improve = 0

    print("Training started | Metrics: R@1, R@5, R@10 | Checkpoint criterion: R@10")

    for epoch in range(epochs):
        model.train()
        train_loss_accum = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]", leave=False)
        for batch in pbar:
            target_feats = batch['image'].to(device)     # (B, 768)
            aud_feats = batch['audio_feat'].to(device)   # (B, Dim)

            pred_feats = model(aud_feats)

            # Normalization for loss computation
            target_norm = F.normalize(target_feats, p=2, dim=-1)
            pred_norm = F.normalize(pred_feats, p=2, dim=-1)

            loss_nce = criterion_nce(pred_norm, target_norm)
            loss_mse = criterion_mse(pred_norm, target_norm)
            loss = loss_nce + mse_weight * loss_mse

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss_accum += loss.item()
            pbar.set_postfix({
                "NCE": f"{loss_nce.item():.3f}",
                "MSE": f"{loss_mse.item():.4f}"
            })

        # --- F. Validation ---
        metrics = evaluate_alignment_metrics(model, val_loader, device)
        scheduler.step()

        avg_loss = train_loss_accum / len(train_loader)
        
        log_msg = (
            f"Epoch {epoch+1:03d} | Loss: {avg_loss:.4f} | "
            f"R@1: {metrics['R1']:.2%} | R@5: {metrics['R5']:.2%} | "
            f"R@10: {metrics['R10']:.2%} | MedR: {metrics['MedR']:.1f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.2e}"
        )
        print(log_msg)

        # --- G. Checkpointing based on R@10 ---
        current_r10 = metrics['R10']
        if current_r10 > best_r10:
            best_r10 = current_r10
            epochs_no_improve = 0
            save_data = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics
            }
            torch.save(save_data, SAVE_DIR / "best_model_r10.pth")
            print(
                f"New best R@10 achieved: {best_r10:.2%} "
                f"(R@1: {metrics['R1']:.2%}, MedR: {metrics['MedR']})"
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered. Best R@10: {best_r10:.2%}")
                break

    print(f"Training completed. Best R@10 achieved: {best_r10:.2%}")

if __name__ == "__main__":
    train()
 