import os
import re
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from PIL import Image

# ============================================================================
# 1. 설정 관리
# ============================================================================
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = 42

        # 기본 경로
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        self.img_root = self.root_dir / "data/processed/Image"
        self.aud_root = self.root_dir / "data/processed/features"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"

        # 모델 저장 경로
        self.ckpt_dir = Path("checkpoints/collab_v10_final")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        # 학습 파라미터
        self.batch_size = 128
        self.num_epochs = 10000
        self.lr_vis = 3e-4
        self.lr_aud = 1e-4
        self.weight_decay = 0.05
        self.temp = 0.1
        self.lambda_recon = 1.0
        self.save_every_n_epochs = 50


# ============================================================================
# 2. 데이터셋 파싱 (핵심 수정 구간)
# ============================================================================
class JointCollabDataset(Dataset):
    def __init__(self, cfg: Config):
        self.image_root = cfg.img_root
        self.audio_root = cfg.aud_root

        # 속도 향상을 위해 오디오를 미리 스캔
        print("Scanning audio features...")
        self.audio_map = {f.name: f for f in self.audio_root.rglob("*.npy")}

        # .npy 딕셔너리 로드
        data_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
        self.data_items = []

        print("Matching dictionary keys to file system...")
        for file_key, label in tqdm(data_dict.items()):

            # --- 단계 1: 핵심 정보 추출 (P4_13/crop_f107) ---
            # 이 정규식은 P숫자_숫자 와 crop_f숫자 를 매칭
            match = re.search(r'(P\d+_\d+)/(crop_f\d+)', file_key)
            if not match:
                continue

            video_id = match.group(1)      # P4_13
            frame_part = match.group(2)    # crop_f107

            # --- 단계 2: 세부 요소 파싱 ---
            subject_id = video_id.split('_')[0]  # P4
            frame_idx = re.search(r'f(\d+)', frame_part).group(1)  # 107

            # --- 단계 3: 이미지 경로 생성 ---
            # 목표 형식: P4_roi/P4_13_f107.jpg
            img_folder = f"{subject_id}_roi"
            img_filename = f"{video_id}_f{frame_idx}.jpg"
            img_path = self.image_root / img_folder / img_filename

            # 예외 처리: fx 네이밍 시도
            if not img_path.exists():
                img_path = self.image_root / img_folder / f"{video_id}_fx{frame_idx}.jpg"

            # --- 단계 4: 오디오 매칭 ---
            aud_found = None
            for aud_name in [f"{video_id}.npy", f"{video_id}_c.npy"]:
                if aud_name in self.audio_map:
                    aud_found = self.audio_map[aud_name]
                    break

            # --- 단계 5: 검증 후 리스트에 추가 ---
            if img_path.exists() and aud_found:
                self.data_items.append({
                    "img_path": img_path,
                    "audio_path": aud_found,
                    "frame_idx": int(frame_idx),
                    "label": int(label)
                })

        print(f"Final Count: {len(self.data_items)} valid samples matched.")

        self.transform = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data_items)

    def __getitem__(self, idx):
        item = self.data_items[idx]

        image = self.transform(Image.open(item["img_path"]).convert("RGB"))

        # 오디오 5/3 정렬
        audio_feat = np.load(item["audio_path"]).astype(np.float32)
        pos = int(item["frame_idx"] * 5.0 / 3.0)
        audio_vec = audio_feat[min(pos, len(audio_feat) - 1)]

        return {
            "image": image,
            "audio_feat": audio_vec,
            "label": item["label"]
        }


# ============================================================================
# 3. 손실 함수 및 트레이너
# ============================================================================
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

        return 0.5 * (
            self._compute_loss(logits_a2v, mask) +
            self._compute_loss(logits_v2a, mask)
        )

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
        self.vis_model.train()
        self.aud_projector.train()

        total_loss = 0
        pbar = tqdm(loader, desc=f"Epoch [{epoch+1}]", leave=False)

        for batch in pbar:
            imgs = batch["image"].to(self.cfg.device)
            auds = batch["audio_feat"].to(self.cfg.device)
            labels = batch["label"].to(self.cfg.device)

            z_v, recon_img = self.vis_model(imgs)
            z_a = self.aud_projector(auds)

            loss = self.criterion_align(z_a, z_v, labels) + \
                   self.cfg.lambda_recon * self.criterion_recon(recon_img, imgs)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(Loss=f"{loss.item():.4f}")

        return total_loss / len(loader)


# ============================================================================
# 4. 실행
# ============================================================================
def main():
    cfg = Config()
    dataset = JointCollabDataset(cfg)

    if len(dataset) == 0:
        print("[Error] 매칭된 파일이 없습니다. 정규식 파싱 로직 또는 파일 확장자를 확인하세요.")
        return

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True
    )

    from src.models.Mapping_network import LipAE, AudioProjector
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
