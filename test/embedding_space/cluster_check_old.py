import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from PIL import Image
from torchvision import models, transforms

# ==============================================================================
# 1. Model Definitions (compatible with v1.pth weight indexing)
# ==============================================================================

class EncoderResNet18_768(nn.Module):
    def __init__(self):
        super().__init__()
        r = models.resnet18(weights=None)
        r.fc = nn.Identity()
        self.backbone = r
        self.proj = nn.Linear(512, 768)

    def forward(self, x):
        return self.proj(self.backbone(x))


class LipAE768_EncoderOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = EncoderResNet18_768()

    def forward(self, x):
        return self.enc(x)


class AdjustedAudioProjector(nn.Module):
    """
    Revised structure:
    Identity layers are removed.
    Ensures linear layer indexing matches net.3 in v1.pth.
    """
    def __init__(self, dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 1024),      # net.0
            nn.BatchNorm1d(1024),      # net.1
            nn.ReLU(),                 # net.2
            nn.Linear(1024, dim)       # net.3
        )

    def forward(self, x):
        return self.net(x)

# ==============================================================================
# 2. Path Configuration
# ==============================================================================
CURRENT_FILE = Path(__file__).resolve()
ROOT_DIR = CURRENT_FILE.parents[2]

AUDIO_PATH = ROOT_DIR / "data" / "processed" / "features" / "P3_16khz" / "P3_4_c.npy"
# PROJECTOR_CKPT = ROOT_DIR / "checkpoints" / "early_embedding" / "best.pth"
PROJECTOR_CKPT = ROOT_DIR / "checkpoints" / "early_embedding" / "best.pth"
IMAGE_DIR = ROOT_DIR / "data" / "processed" / "Image" / "P3_roi"
DECODER_CKPT = ROOT_DIR / "checkpoints" / "early_Image" / "1e-4_64bs.pt"

# ==============================================================================
# 3. Helper Functions
# ==============================================================================
def get_interpolated_audio(audio_feat, fx):
    pos = fx * 5.0 / 3.0
    idx_low = min(int(np.floor(pos)), audio_feat.shape[0] - 1)
    idx_high = min(int(np.ceil(pos)), audio_feat.shape[0] - 1)
    alpha = pos - idx_low
    return (1 - alpha) * audio_feat[idx_low] + alpha * audio_feat[idx_high]

# ==============================================================================
# 4. Main Execution Logic
# ==============================================================================
def run_true_dual_alignment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("--- [Full Model Inference] ---")

    # 1. Load audio projection model
    a_model = AdjustedAudioProjector(dim=768).to(device)
    a_model.load_state_dict(torch.load(str(PROJECTOR_CKPT), map_location=device))
    a_model.eval()
    print(f"Audio model loaded: {PROJECTOR_CKPT.name}")

    # 2. Load visual encoder
    v_model = LipAE768_EncoderOnly().to(device)
    v_ckpt = torch.load(str(DECODER_CKPT), map_location=device)
    v_model.load_state_dict(v_ckpt["state_dict"], strict=False)
    v_model.eval()
    print(f"Visual model loaded: {DECODER_CKPT.name}")

    # 3. Prepare data
    raw_audio = np.load(AUDIO_PATH)
    img_paths = sorted(
        list(IMAGE_DIR.glob("P3_4_f*.jpg")),
        key=lambda x: int(x.stem.split('_f')[-1])
    )
    num_frames = len(img_paths)

    v_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor()
    ])

    z_a_all, z_v_all = [], []
    print(f"Processing {num_frames} frames...")

    with torch.no_grad():
        for i in range(num_frames):
            a_feat = get_interpolated_audio(raw_audio, i)
            a_tensor = torch.from_numpy(a_feat).float().unsqueeze(0).to(device)
            z_a = a_model(a_tensor).cpu().numpy().flatten()

            img = Image.open(img_paths[i]).convert("RGB")
            z_v = v_model(
                v_transform(img).unsqueeze(0).to(device)
            ).cpu().numpy().flatten()

            z_a_all.append(z_a)
            z_v_all.append(z_v)

    # 4. Dimensionality reduction and visualization
    pca = PCA(n_components=2)
    pca_res = pca.fit_transform(np.vstack([z_a_all, z_v_all]))
    z_a_pca = pca_res[:num_frames]
    z_v_pca = pca_res[num_frames:]

    plt.figure(figsize=(12, 10))

    # Draw alignment lines
    for i in range(num_frames):
        plt.plot(
            [z_a_pca[i, 0], z_v_pca[i, 0]],
            [z_a_pca[i, 1], z_v_pca[i, 1]],
            color="gray",
            alpha=0.1,
            linewidth=0.6
        )

    # Audio embeddings (dark purple)
    plt.scatter(
        z_a_pca[:, 0],
        z_a_pca[:, 1],
        c="#440154",
        label="Audio (Weighted)",
        s=40
    )

    # Visual embeddings (red crosses)
    plt.scatter(
        z_v_pca[:, 0],
        z_v_pca[:, 1],
        c="red",
        marker="x",
        label="Visual (Weighted)",
        s=20,
        alpha=0.5
    )

    plt.title("Audio-Visual Embedding Alignment (PCA)")
    plt.legend()
    plt.savefig("final_true_alignment.png", dpi=250)
    print("Final alignment saved as: final_true_alignment.png")

if __name__ == "__main__":
    run_true_dual_alignment()
