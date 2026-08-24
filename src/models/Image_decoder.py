import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import os

# --- Model Definition (모델 정의) ---
class Decoder768ToImg(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(768, 256 * 6 * 6)
        self.deconv = nn.Sequential(
            # (B, 256, 6, 6) -> (B, 128, 12, 12)
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(True),
            # (B, 128, 12, 12) -> (B, 64, 24, 24)
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(True),
            # (B, 64, 24, 24) -> (B, 32, 48, 48)
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True),
            # (B, 32, 48, 48) -> (B, 3, 96, 96)
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, z):
        x = self.fc(z).view(z.size(0), 256, 6, 6)
        return self.deconv(x)

class LipAE768_DecoderOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.dec = Decoder768ToImg()

    def forward(self, z):
        return self.dec(z)

def main():
    # --- Configuration (설정) ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    ckpt_path = os.path.join(current_dir, "models/v3.pt")
    input_npy = os.path.join(current_dir, "feature.npy")
    output_image = os.path.join(current_dir, "reconstructed_lip.png")

    # 1. Load Model (모델 로드)
    model = LipAE768_DecoderOnly().to(device)
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device)
        # Load state_dict; strict=False ignores the missing encoder part
        # strict=False를 사용하여 인코더 가중치가 없더라도 무시하고 로드함
        model.load_state_dict(checkpoint["state_dict"], strict=False)
        model.eval()
        print(f"[Success] Loaded weights from {ckpt_path}")
    else:
        print(f"[Error] Checkpoint not found: {ckpt_path}")
        return

    # 2. Load Feature Vector (특징 벡터 로드)
    if os.path.exists(input_npy):
        feat_np = np.load(input_npy)
        z = torch.from_numpy(feat_np).float().to(device)
        if z.ndim == 1: z = z.unsqueeze(0) # Ensure batch dimension (Batch 차원 보장)

        # 3. Inference / Reconstruction (추론 및 이미지 복원)
        with torch.no_grad():
            recon_tensor = model(z) # Generate image from vector (벡터에서 이미지 생성)
        
        # 4. Save Image (이미지 저장)
        recon_tensor = recon_tensor.squeeze(0).cpu() # Remove batch dim (Batch 차원 제거)
        recon_img = transforms.ToPILImage()(recon_tensor)
        recon_img.save(output_image)
        print(f"[Done] Reconstructed image saved to: {output_image}")
    else:
        print(f"[Error] Feature file not found: {input_npy}")

if __name__ == "__main__":
    main()