import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os

# --- Model Definition (모델 정의) ---
class EncoderResNet18_768(nn.Module):
    def __init__(self):
        super().__init__()
        # Use weights=None to avoid downloading during inference on Ubuntu
        # Ubuntu 서버에서 추론 시 자동 다운로드를 방지하기 위해 weights=None 설정
        r = models.resnet18(weights=None)
        r.fc = nn.Identity() # Remove the last classification layer (마지막 분류 레이어 제거)
        self.backbone = r
        self.proj = nn.Linear(512, 768) # Project to 768 dimensions (768차원으로 투영)

    def forward(self, x):
        return self.proj(self.backbone(x))

class LipAE768_EncoderOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = EncoderResNet18_768()

    def forward(self, x):
        return self.enc(x)

def main():
    # --- Configuration (설정) ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Path settings (경로 설정)
    ckpt_path = os.path.join(current_dir, "models/lip_ae768_v3.pt")
    input_image = os.path.join(current_dir, "test_lip.jpg")
    output_npy = os.path.join(current_dir, "feature.npy")

    # 1. Load Model (모델 로드)
    model = LipAE768_EncoderOnly().to(device)
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device)
        # Load state_dict; strict=False allows loading only the encoder part
        # strict=False를 사용하여 인코더 부분만 가중치를 로드함
        model.load_state_dict(checkpoint["state_dict"], strict=False)
        model.eval()
        print(f"[Success] Loaded weights from {ckpt_path}")
    else:
        print(f"[Error] Checkpoint not found at {ckpt_path}")
        return

    # 2. Preprocessing (전처리)
    # Must be identical to the training phase (훈련 단계와 동일해야 함)
    transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
    ])

    # 3. Inference (추론)
    if os.path.exists(input_image):
        img = Image.open(input_image).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device) # Add batch dimension (Batch 차원 추가)

        with torch.no_grad(): # No gradient calculation needed (그래디언트 계산 비활성화)
            feature = model(img_tensor) # Extract 768-dim vector (768차원 벡터 추출)
        
        # 4. Save Result (결과 저장)
        feat_np = feature.cpu().numpy()
        np.save(output_npy, feat_np)
        print(f"[Done] Feature saved to: {output_npy}, Shape: {feat_np.shape}")
    else:
        print(f"[Error] Input image not found: {input_image}")

if __name__ == "__main__":
    main()