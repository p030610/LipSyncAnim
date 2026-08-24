import torch
import os
from tqdm import tqdm
from pathlib import Path
from torchvision import transforms
from PIL import Image
from src.models.Image_encoder import LipAE768_EncoderOnly

def precompute_and_mirror_structure():
    # --- Configuration ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ROOT_DIR = Path(__file__).resolve().parent.parent
    AE_WEIGHTS = ROOT_DIR / "checkpoints" / "early_Image" / "1e-4_64bs.pt"
    
    IMG_ROOT = ROOT_DIR / "data" / "processed" / "Image"
    SAVE_ROOT = ROOT_DIR / "data" / "processed" / "Image_features_768"
    
    # Image preprocessing (must be consistent with training)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # assumed input resolution
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # --- Load model ---
    model = LipAE768_EncoderOnly().to(device)
    ckpt = torch.load(AE_WEIGHTS, map_location=device)
    model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    model.eval()

    # --- Feature extraction ---
    # Recursively match all jpg and png files
    image_paths = list(IMG_ROOT.rglob("*.jpg")) + list(IMG_ROOT.rglob("*.png"))
    print(f"Found {len(image_paths)} images. Starting feature extraction...")

    with torch.no_grad():
        for img_path in tqdm(image_paths):
            # 1. Compute relative path (e.g., P1_roi/P1_1_f0.jpg)
            rel_path = img_path.relative_to(IMG_ROOT)
            
            # 2. Construct save path (e.g., Image_features_768/P1_roi/P1_1_f0.pt)
            save_path = SAVE_ROOT / rel_path.with_suffix(".pt")
            
            # Skip if feature already exists (resume support)
            if save_path.exists():
                continue
                
            # 3. Create corresponding subdirectory
            save_path.parent.mkdir(parents=True, exist_ok=True)

            # 4. Inference
            img = Image.open(img_path).convert("RGB")
            img_tensor = transform(img).unsqueeze(0).to(device)
            feature = model(img_tensor).squeeze(0).cpu()  # (768,)

            # 5. Save feature
            torch.save(feature, save_path)

    print(f"Feature extraction completed. Saved to: {SAVE_ROOT}")

if __name__ == "__main__":
    precompute_and_mirror_structure()
