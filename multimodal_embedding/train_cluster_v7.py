import os
import re
import sys
from pathlib import Path
# ✅ 추가
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # C:\LipSyncAnim
sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from PIL import Image
from src.models.Mapping_network import LipAE, AudioProjector


# =========================
# ✅ Image parsing redesign
# =========================
# ...\image_landmarks_final_fix\P12_3\crop_f4_p12_mask.jpg (digits are variable)
import re

PAT_IMG = re.compile(
    r"""[\\/]
        (?P<video>P(?P<sub>\d+)_(?P<clip>\d+))      # folder: P{sub}_{clip}
        [\\/]
        crop_f(?P<frame>\d+)_p(?P<p>\d+)_mask\.jpg$ # file:  crop_f{frame}_p{sub}_mask.jpg
    """,
    re.VERBOSE | re.IGNORECASE
)

def build_image_map(img_root: Path):
    """
    Scan disk once and build mapping:
      (video_id, frame_idx) -> img_path
    Only accept samples where folder subject == filename p(subject).
    """
    img_map = {}
    all_imgs = list(img_root.rglob("*.jpg"))
    print("globbed img cnt : " + str(len(all_imgs)))

    for p in all_imgs:
        
        s = str(p)
        m = PAT_IMG.search(s)
        if not m:
            continue

        video_id = m.group("video")       # e.g., P1_1
        sub = int(m.group("sub"))         # folder subject
        frame_idx = int(m.group("frame")) # frame number
        p_sub = int(m.group("p"))         # filename p number
        
        
        # ✅ safety check: folder subject and filename p must match
        # if sub != p_sub:
        #     print(p)
        #     print(video_id, sub,  frame_idx, p_sub)
        #     print("error")
            
        #     continue
        print(p)
        print(video_id, sub,  frame_idx, p_sub)
        # error
        # P3_42 3 32 1
        # C:\LipSyncAnim\data\processed\image_landmarks\P3_42\crop_f33_p1_mask.jpg
        
        img_map[(video_id, frame_idx)] = p

    return img_map


class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = 42

        self.root_dir = Path("C:/LipSyncAnim/")
        self.img_root = self.root_dir / "data/processed/image_landmarks"
        self.aud_root = self.root_dir / "data/processed/features_layer6"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"

        self.ckpt_dir = Path("checkpoints/collab_v22_final")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.batch_size = 128
        self.num_epochs = 300
        self.lr_vis = 1e-4
        self.lr_aud = 1e-4
        self.weight_decay = 0.05
        self.temp = 0.1
        self.lambda_recon = 1.0
        self.save_every_n_epochs = 50

class JointCollabDataset(Dataset):
    def __init__(self, cfg: Config):
        self.image_root = cfg.img_root
        self.audio_root = cfg.aud_root

        print("🖼️  Building image map (scan once)...")
        self.img_map = build_image_map(self.image_root)
        
        print(f"✅ Image map size: {len(self.img_map)}")

        print("🔍 Scanning audio features...")
        self.audio_map = {f.stem: f for f in self.audio_root.rglob("*.npy")}

        print("img cnt : "+str(len(self.img_map)))
        print("audio cnt : "+str(len(self.audio_map)))

        if not cfg.label_dict_path.exists():
            print(f"❌ Label file not found: {cfg.label_dict_path}")
            self.data_items = []
            return

        data_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
        self.data_items = []

        # ✅ key parsing for video_id & frame_idx (still from dict)
        # safer frame parsing: look for _f123 or /f123 or \f123 boundaries
        pat_vid = re.compile(r'(?<![A-Za-z0-9])P(\d+_\d+)(?![A-Za-z0-9])')
        pat_frm = re.compile(r'(?:^|[\\/ _-])f(\d+)(?!\d)')

        print("🔗 Matching dictionary keys to file system...")
        for file_key, label in tqdm(data_dict.items()):
            mv = pat_vid.search(file_key)
            mf = pat_frm.search(file_key)
            if not mv or not mf:
                continue

            video_id = f"P{mv.group(1)}"      # P{n}_{n}
            frame_idx = int(mf.group(1))      # f{n}

            # ✅ New image lookup (no padding games)
            img_path = self.img_map.get((video_id, frame_idx))

            # audio as-is
            aud_found = self.audio_map.get(video_id) or self.audio_map.get(f"{video_id}_c")

            if img_path and aud_found:
                self.data_items.append({
                    "img_path": img_path,
                    "audio_path": aud_found,
                    "frame_idx": frame_idx,
                    "label": int(label)
                })

        print(f"✅ Successfully matched {len(self.data_items)} samples.")

        self.transform = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data_items)

    def __getitem__(self, idx):
        item = self.data_items[idx]
        image = self.transform(Image.open(item["img_path"]).convert("RGB"))

        audio_feat = np.load(item["audio_path"]).astype(np.float32)
        pos = int(item["frame_idx"] * 5.0 / 3.0)
        pos = min(pos, len(audio_feat) - 1)
        audio_vec = audio_feat[pos]

        return {
            "image": image,
            "audio_feat": torch.from_numpy(audio_vec),
            "label": torch.tensor(item["label"], dtype=torch.long)
        }


class SymmetricSupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_a, z_v, labels):
        z_a = F.normalize(z_a, dim=-1)
        z_v = F.normalize(z_v, dim=-1)
        logits_a2v = torch.matmul(z_a, z_v.T) / self.temperature
        logits_v2a = torch.matmul(z_v, z_a.T) / self.temperature
        mask = torch.eq(labels.view(-1, 1), labels.view(1, -1)).float().to(z_a.device)
        return 0.5 * (self._compute_loss(logits_a2v, mask) + self._compute_loss(logits_v2a, mask))

    def _compute_loss(self, logits, mask):
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()
        exp_logits = torch.exp(logits)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        pos_count = torch.clamp(mask.sum(1), min=1.0)
        return (-(mask * log_prob).sum(1) / pos_count).mean()


class Trainer:
    def __init__(self, cfg: Config, vis_model, aud_projector):
        self.cfg = cfg
        self.vis_model = vis_model.to(cfg.device)
        self.aud_projector = aud_projector.to(cfg.device)
        self.optimizer = optim.AdamW([
            {"params": self.vis_model.parameters(), "lr": cfg.lr_vis},
            {"params": self.aud_projector.parameters(), "lr": cfg.lr_aud},
        ], weight_decay=cfg.weight_decay)
        self.criterion_align = SymmetricSupConLoss(temperature=cfg.temp).to(cfg.device)
        self.criterion_recon = nn.MSELoss()

    def train_epoch(self, loader, epoch):
        self.vis_model.train(); self.aud_projector.train()
        total_loss = 0
        pbar = tqdm(loader, desc=f"Epoch [{epoch+1}]", leave=False)
        for batch in pbar:
            imgs = batch["image"].to(self.cfg.device)
            auds = batch["audio_feat"].to(self.cfg.device)
            labels = batch["label"].to(self.cfg.device)

            z_v, recon_img = self.vis_model(imgs)
            z_a = self.aud_projector(auds)

            loss = self.criterion_align(z_a, z_v, labels) + self.cfg.lambda_recon * self.criterion_recon(recon_img, imgs)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(Loss=f"{loss.item():.4f}")
        return total_loss / len(loader)


def main():
    cfg = Config()
    dataset = JointCollabDataset(cfg)

    if len(dataset) == 0:
        print("\n❌ 매칭된 데이터가 없습니다. 아래 사항을 확인하세요:")
        print(f"1) 이미지 루트: {cfg.img_root}")
        print(f"2) 오디오 루트: {cfg.aud_root}")
        print(f"3) 라벨 파일: {cfg.label_dict_path}")
        return

    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    trainer = Trainer(cfg, LipAE(768), AudioProjector(768))

    for epoch in range(cfg.num_epochs):
        avg_loss = trainer.train_epoch(loader, epoch)
        print(f"Epoch {epoch+1:03d} | Total Loss: {avg_loss:.4f}")

        if (epoch + 1) % cfg.save_every_n_epochs == 0:
            torch.save({
                "vis": trainer.vis_model.state_dict(),
                "aud": trainer.aud_projector.state_dict(),
            }, cfg.ckpt_dir / f"checkpoint_e{epoch+1}.pth")


if __name__ == "__main__":
    main()