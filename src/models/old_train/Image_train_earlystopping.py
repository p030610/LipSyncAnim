import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import os
import sys
import glob
from pathlib import Path

# ==============================================================================
# [PATH CONFIGURATION]
# ==============================================================================
CURRENT_FILE = Path(__file__).resolve()
# This file is in src/models/, project root is 2 levels up
ROOT_DIR = CURRENT_FILE.parent.parent.parent 

if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# ==============================================================================
# [MODEL DEFINITIONS] - Fixing the TypeError here
# ==============================================================================

class EncoderResNet18_768(nn.Module):
    # Added 'pretrained=True' to the __init__ arguments to fix the TypeError
    def __init__(self, pretrained=True):
        super().__init__()
        # Use newer PyTorch Weights API
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = models.resnet18(weights=weights)
        r.fc = nn.Identity()
        self.backbone = r
        self.proj = nn.Linear(512, 768)

    def forward(self, x):
        return self.proj(self.backbone(x))

class Decoder768ToImg(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(768, 256 * 6 * 6)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, z):
        x = self.fc(z).view(z.size(0), 256, 6, 6)
        return self.deconv(x)

class LipAE768(nn.Module):
    def __init__(self, pretrained_enc=True):
        super().__init__()
        # Now this will work correctly without TypeError
        self.enc = EncoderResNet18_768(pretrained=pretrained_enc)
        self.dec = Decoder768ToImg()

    def forward(self, x):
        z = self.enc(x)
        x_hat = self.dec(z)
        return x_hat, z

# ==============================================================================
# [DATASET & ENGINE]
# ==============================================================================

class SimpleDataset(Dataset):
    def __init__(self, paths, tfm): 
        self.paths = paths; self.tfm = tfm
    def __len__(self): 
        return len(self.paths)
    def __getitem__(self, idx): 
        return self.tfm(Image.open(self.paths[idx]).convert("RGB"))

def train_image_ae():
    # --- 1. Path Setup ---
    # Input: project_root/data/processed/Image
    DATA_DIR = ROOT_DIR / "data" / "processed" / "Image"
    # Output: project_root/checkpoints/early_Image
    SAVE_DIR = ROOT_DIR / "checkpoints" / "early_Image"
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- 2. Hyperparameters ---
    BATCH_SIZE = 128
    EPOCHS = 2000
    LR = 1e-4
    PATIENCE = 30
    SAVE_INTERVAL = 100
    
    # --- 3. Data Preparation ---
    search_pattern = os.path.join(str(DATA_DIR), "**/*.jpg")
    paths = sorted(glob.glob(search_pattern, recursive=True))
    if not paths:
        raise FileNotFoundError(f"No JPG images found in {DATA_DIR}")
        
    tfm = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor()])
    ds = SimpleDataset(paths, tfm)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    # --- 4. Initialization ---
    model = LipAE768(pretrained_enc=True).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    def criterion(recon, target):
        return F.l1_loss(recon, target) + 0.1 * F.mse_loss(recon, target)

    # --- 5. Training Loop ---
    best_loss = float('inf')
    counter = 0

    print(f"--- [Training AE with Early Stopping] ---")
    print(f"Total samples: {len(paths)} | Target Epochs: {EPOCHS}")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)
        
        for x in pbar:
            x = x.to(DEVICE)
            x_hat, _ = model(x)
            loss = criterion(x_hat, x)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.6f}"})
            
        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] Average Loss: {avg_loss:.6f}")

        # Periodic Saving
        if (epoch + 1) % SAVE_INTERVAL == 0:
            save_path = SAVE_DIR / f"lip_ae768_ep{epoch+1}.pt"
            torch.save({"state_dict": model.state_dict(), "loss": avg_loss}, str(save_path))
            print(f">>> Checkpoint saved: {save_path.name}")

        # Early Stopping Logic
        if avg_loss < best_loss:
            best_loss = avg_loss
            counter = 0
            torch.save({"state_dict": model.state_dict()}, str(SAVE_DIR / "lip_ae768_best.pt"))
        else:
            counter += 1
            if counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}. Best Loss: {best_loss:.6f}")
                torch.save({"state_dict": model.state_dict()}, str(SAVE_DIR / "lip_ae768_final_stopped.pt"))
                break

if __name__ == "__main__":
    train_image_ae()