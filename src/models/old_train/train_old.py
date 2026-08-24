import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os
import sys
from pathlib import Path

# ==============================================================================
# [PATH CONFIGURATION]
# Automatically locate the project root based on file position
# ==============================================================================
CURRENT_FILE = Path(__file__).resolve()
# Assuming script is in src/engine/, project root is 3 levels up
ROOT_DIR = CURRENT_FILE.parent.parent.parent 

# Ensure ROOT_DIR is in sys.path for absolute imports
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# ==============================================================================
# [MODULE IMPORTS]
# Professional Absolute Imports from the src package
# ==============================================================================
from src.models.Image_encoder import LipAE768_EncoderOnly
from src.models.Mapping_network import AudioProjector
from src.data.dataloader_old import ImageAudioDataset
from src.loss.Contrastive_Loss import InfoNCELoss

def train():
    # --- 1. Configuration & Paths ---
    AE_WEIGHTS = ROOT_DIR / "checkpoints" / "early_Image" / "1e-4_64bs.pt"
    IMG_DIR = ROOT_DIR / "data" / "processed" / "Image"
    AUD_DIR = ROOT_DIR / "data" / "processed" / "features"
    SAVE_DIR = ROOT_DIR / "checkpoints" / "early_embedding"
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Hyperparameters
    batch_size = 64
    epochs = 2000
    save_interval = 100
    patience = 30
    lr = 1e-4
    val_split = 0.1

    # --- 2. Data Preparation ---
    full_dataset = ImageAudioDataset(str(IMG_DIR), str(AUD_DIR))
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=4, pin_memory=True
    )

    # --- 3. Model Initialization ---
    image_encoder = LipAE768_EncoderOnly().to(device)
    if AE_WEIGHTS.exists():
        ckpt = torch.load(AE_WEIGHTS, map_location=device)
        state_dict = ckpt.get("state_dict", ckpt)
        image_encoder.load_state_dict(state_dict, strict=False)
        print(f"--- [Status] Loaded Image Encoder weights: {AE_WEIGHTS.name} ---")
    else:
        raise FileNotFoundError(f"Checkpoint not found: {AE_WEIGHTS}")

    # Freeze weights of the Image Encoder
    image_encoder.eval() 
    for param in image_encoder.parameters():
        param.requires_grad = False 

    audio_projector = AudioProjector(dim=768).to(device)

    # Loss, Optimizer, and LR Scheduler
    criterion_nce = InfoNCELoss(temperature=0.07, symmetric=True).to(device)
    criterion_mse = nn.MSELoss() 
    optimizer = optim.AdamW(audio_projector.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # --- 4. Training Loop ---
    best_val_loss = float('inf')
    epochs_no_improve = 0

    print(f"Training started. Target: {epochs} epochs | Patience: {patience}")

    for epoch in range(epochs):
        # --- Training Phase ---
        audio_projector.train()
        train_loss = 0.0
        # Cute progress bar for training
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}] Train", unit="batch", leave=False)
        
        for batch in pbar:
            imgs = batch['image'].to(device)
            aud_feats = batch['audio_feat'].to(device)

            with torch.no_grad():
                target_img_feats = image_encoder(imgs)

            pred_img_feats = audio_projector(aud_feats)

            # Combined Loss: InfoNCE + 10 * MSE
            loss_nce = criterion_nce(target_img_feats, pred_img_feats)
            loss_mse = criterion_mse(pred_img_feats, target_img_feats)
            loss = loss_nce + 1.0 * loss_mse 

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({"NCE": f"{loss_nce.item():.3f}", "MSE": f"{loss_mse.item():.3f}"})

        # --- Validation Phase ---
        audio_projector.eval()
        val_loss_mse = 0.0
        # Added cute progress bar for validation here!
        val_pbar = tqdm(val_loader, desc=f"Epoch [{epoch+1}/{epochs}] Val", unit="batch", leave=False)
        
        with torch.no_grad():
            for batch in val_pbar:
                imgs = batch['image'].to(device)
                aud_feats = batch['audio_feat'].to(device)
                
                target_img_feats = image_encoder(imgs)
                pred_img_feats = audio_projector(aud_feats)
                
                v_loss = criterion_mse(pred_img_feats, target_img_feats)
                val_loss_mse += v_loss.item()
                # Optional: update val pbar with current MSE
                val_pbar.set_postfix({"MSE": f"{v_loss.item():.4f}"})
        
        avg_val_loss = val_loss_mse / len(val_loader)
        scheduler.step()

        # Print summary for the epoch
        print(f"Epoch [{epoch+1}/{epochs}] | Val MSE: {avg_val_loss:.4f} | Best: {best_val_loss:.4f}")

        # --- Early Stopping & Checkpoints ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            torch.save(audio_projector.state_dict(), SAVE_DIR / "best_model.pth")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}. Best MSE: {best_val_loss:.4f}")
                break

        # Periodic checkpoint saving
        if (epoch + 1) % save_interval == 0:
            torch.save(audio_projector.state_dict(), SAVE_DIR / f"epoch{epoch+1}_v{avg_val_loss:.4f}.pth")

if __name__ == "__main__":
    train()