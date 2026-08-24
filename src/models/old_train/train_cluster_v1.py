import os
import re
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ============================================================================
# Models
# ============================================================================
from src.models.Mapping_network import LipAE, AudioProjector


# ============================================================================
# 1. Loss: Symmetric Supervised Contrastive Loss
# ============================================================================
class SymmetricSupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_a, z_v, labels):
        # Normalize embeddings
        z_a = F.normalize(z_a, dim=-1)
        z_v = F.normalize(z_v, dim=-1)

        # Cross-modal similarity
        logits_a2v = torch.matmul(z_a, z_v.T) / self.temperature
        logits_v2a = torch.matmul(z_v, z_a.T) / self.temperature

        # Positive mask (same cluster label)
        mask = torch.eq(
            labels.view(-1, 1),
            labels.view(1, -1)
        ).float().to(z_a.device)

        loss_a2v = self._compute_loss(logits_a2v, mask)
        loss_v2a = self._compute_loss(logits_v2a, mask)

        return 0.5 * (loss_a2v + loss_v2a)

    def _compute_loss(self, logits, mask):
        # Log-sum-exp stabilization
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

        # Average over positives
        pos_count = torch.clamp(mask.sum(1), min=1.0)
        loss = -(mask * log_prob).sum(1) / pos_count

        return loss.mean()


# ============================================================================
# 2. Dataset: Joint Image–Audio Dataset (Pixel-level supervision)
# ============================================================================
class JointCollabDataset(Dataset):
    def __init__(self, image_raw_root, audio_root, label_path, order_path):
        self.image_root = Path(image_raw_root)
        self.audio_root = Path(audio_root)

        # Audio feature lookup
        self.audio_map = {
            f.name: f for f in self.audio_root.rglob("*.npy")
        }

        # Cluster labels
        self.cluster_labels = np.load(label_path)

        # Sample ordering
        self.data_keys = []
        self.key_to_label = {}

        with open(order_path, "r") as f:
            for i, line in enumerate(f):
                key = Path(line.strip()).stem
                self.data_keys.append(key)
                self.key_to_label[key] = int(self.cluster_labels[i])

        # Image transform (must match decoder resolution)
        self.transform = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data_keys)

    def __getitem__(self, idx):
        base_name = self.data_keys[idx]

        # --------------------
        # Load image
        # --------------------
        folder = f"{base_name.split('_')[0]}_roi"
        img_path = self.image_root / folder / f"{base_name}.jpg"
        image = self.transform(Image.open(img_path).convert("RGB"))

        # --------------------
        # Load audio (5/3 alignment)
        # --------------------
        m = re.match(r"^(.*?)(?:_fx|_f)\d+", base_name)
        key = m.group(1)

        fx = int(re.search(r"_(?:fx|f)(\d+)", base_name).group(1))
        audio_file = (
            f"{key}_c.npy"
            if f"{key}_c.npy" in self.audio_map
            else f"{key}.npy"
        )

        audio_feat = np.load(self.audio_map[audio_file]).astype(np.float32)
        pos = fx * 5.0 / 3.0
        audio_vec = audio_feat[min(int(pos), len(audio_feat) - 1)]

        return {
            "image": image,
            "audio_feat": audio_vec,
            "label": self.key_to_label[base_name],
        }


# ============================================================================
# 3. One-Stage Collaborative Training
# ============================================================================
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root_dir = Path(__file__).resolve().parent.parent.parent

    # --------------------
    # Models
    # --------------------
    vis_model = LipAE(latent_dim=768).to(device)
    aud_projector = AudioProjector(dim=768).to(device)

    # --------------------
    # Optimizer (different LRs)
    # --------------------
    optimizer = optim.AdamW(
        [
            {"params": vis_model.parameters(), "lr": 1e-4},
            {"params": aud_projector.parameters(), "lr": 1e-5},
        ],
        weight_decay=1e-2,
    )

    # --------------------
    # Losses
    # --------------------
    criterion_align = SymmetricSupConLoss(temperature=0.1).to(device)
    criterion_recon = nn.MSELoss()

    # --------------------
    # Dataset & Loader
    # --------------------
    dataset = JointCollabDataset(
        image_raw_root=str(root_dir / "data/processed/Image"),
        audio_root=str(root_dir / "data/processed/features"),
        label_path="audio_labels_aligned.npy",
        order_path="image_list_order.txt",
    )

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
    )

    print(
        "--- [One-Stage Collaborative Training] "
        "Pixel Reconstruction + Alignment Regularization ---"
    )

    # --------------------
    # Training Loop
    # --------------------
    for epoch in range(1000):
        vis_model.train()
        aud_projector.train()

        pbar = tqdm(loader, desc=f"Epoch [{epoch + 1:03d}]")
        for batch in pbar:
            imgs = batch["image"].to(device)
            auds = batch["audio_feat"].to(device)
            labels = batch["label"].to(device)

            # Forward
            z_v, recon_img = vis_model(imgs)
            z_a = aud_projector(auds)

            # Losses
            loss_align = criterion_align(z_a, z_v, labels)
            loss_recon = criterion_recon(recon_img, imgs)

            # Total loss (reconstruction-dominant)
            loss = loss_align + 10.0 * loss_recon

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_postfix(
                Align=f"{loss_align.item():.3f}",
                Recon=f"{loss_recon.item():.4f}",
            )

        # --------------------
        # Checkpoint
        # --------------------
        if (epoch + 1) % 20 == 0:
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(
                {
                    "vis": vis_model.state_dict(),
                    "aud": aud_projector.state_dict(),
                },
                f"checkpoints/collab_v2/joint_collab_fixed_e{epoch + 1}.pth",
            )


if __name__ == "__main__":
    train()
