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
        
        self.root_dir = Path("/home/ser/Wav2vec2.0")
        self.img_root = self.root_dir / "data/processed/Image"
        self.aud_root = self.root_dir / "data/processed/features"
        self.label_dict_path = self.root_dir / "contrastive_pair/final_all_labels.npy"
        
        self.ckpt_dir = Path("checkpoints/collab_v31_final")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        
        self.batch_size = 1024
        self.num_epochs = 700
        self.lr_vis = 1e-4
        self.lr_aud = 3e-4
        self.weight_decay = 0.05
        self.temp = 0.1
        self.lambda_recon = 1.0  
        self.save_every_n_epochs = 50

# ============================================================================
# 2. 데이터셋 파싱 (보내주신 실제 데이터 형식 반영)
# ============================================================================
class JointCollabDataset(Dataset):
    def __init__(self, cfg: Config):
        self.image_root = cfg.img_root
        self.audio_root = cfg.aud_root
        
        print("🔍 Scanning audio features...")
        # 오디오는 파일명(stem) 기반으로 매핑 (예: P1_38)
        self.audio_map = {f.stem: f for f in self.audio_root.rglob("*.npy")}
        
        if not cfg.label_dict_path.exists():
            print(f"❌ Label file not found: {cfg.label_dict_path}")
            self.data_items = []
            return

        # .npy 딕셔너리 로드
        data_dict = np.load(cfg.label_dict_path, allow_pickle=True).item()
        self.data_items = []
        
        print("🔗 Matching dictionary keys to file system...")
        for file_key, label in tqdm(data_dict.items()):
            # --- 개선된 파싱 (역슬래시 및 복잡한 파일명 대응) ---
            # 1. Video ID (P1_38) 추출
            video_match = re.search(r'P(\d+_\d+)', file_key)
            # 2. Frame Index (f58) 추출
            frame_match = re.search(r'f(\d+)', file_key)
            
            if not video_match or not frame_match:
                continue
            
            video_id = f"P{video_match.group(1)}" # P1_38
            subject_id = video_id.split('_')[0]   # P1
            frame_idx = frame_match.group(1)       # 58
            
            # --- 이미지 경로 탐색 ---
            # 목표: P1_roi / P1_38_f58.jpg (혹은 fx58)
            img_folder = self.image_root / f"{subject_id}_roi"
            
            possible_img_names = [
                f"{video_id}_f{frame_idx}.jpg",
                f"{video_id}_fx{frame_idx}.jpg"
            ]
            
            img_path = None
            for name in possible_img_names:
                temp_path = img_folder / name
                if temp_path.exists():
                    img_path = temp_path
                    break
            
            # --- 오디오 매칭 ---
            # P1_38.npy 또는 P1_38_c.npy 대응
            aud_found = self.audio_map.get(video_id) or self.audio_map.get(f"{video_id}_c")
            
            if img_path and aud_found:
                self.data_items.append({
                    "img_path": img_path,
                    "audio_path": aud_found,
                    "frame_idx": int(frame_idx),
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
        # Wav2Vec2 (50fps)와 Video (30fps) 싱크 조정
        pos = int(item["frame_idx"] * 5.0 / 3.0)
        pos = min(pos, len(audio_feat) - 1)
        audio_vec = audio_feat[pos]
        
        return {
            "image": image, 
            "audio_feat": torch.from_numpy(audio_vec), 
            "label": torch.tensor(item["label"], dtype=torch.long)
        }

# ============================================================================
# 3. 손실 함수 및 트레이너 (변경 없음)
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
        self.vis_model.train()
        self.aud_projector.train()
        
        # 统计项
        sum_loss = 0.0
        sum_align = 0.0
        sum_recon = 0.0
        sum_sim = 0.0  # 新增：用于统计正样本对的相似度
        
        pbar = tqdm(loader, desc=f"Epoch [{epoch+1}]", leave=False)
        for batch in pbar:
            imgs = batch["image"].to(self.cfg.device)
            auds = batch["audio_feat"].to(self.cfg.device)
            labels = batch["label"].to(self.cfg.device)
            
            # Forward
            z_v, recon_img = self.vis_model(imgs)
            z_a = self.aud_projector(auds)
            
            # --- 计算相似度指标 (度量 Vis 和 Aud 靠得有多近) ---
            with torch.no_grad():
                # 归一化后做点积，得到余弦相似度
                v_norm = F.normalize(z_v, dim=-1)
                a_norm = F.normalize(z_a, dim=-1)
                # 只取正对（Diagonal），即对应的音视频对
                cosine_sim = (v_norm * a_norm).sum(dim=-1).mean()
                sum_sim += cosine_sim.item()

            # Loss 计算
            loss_align = self.criterion_align(z_a, z_v, labels)
            loss_recon_weighted = self.cfg.lambda_recon * self.criterion_recon(recon_img, imgs)
            loss = loss_align + loss_recon_weighted
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            sum_loss += loss.item()
            sum_align += loss_align.item()
            sum_recon += loss_recon_weighted.item()
            
            pbar.set_postfix(Sim=f"{cosine_sim.item():.3f}", Algn=f"{loss_align.item():.3f}")
            
        num_batches = len(loader)
        return {
            "total": sum_loss / num_batches,
            "align": sum_align / num_batches,
            "recon": sum_recon / num_batches,
            "similarity": sum_sim / num_batches  # 这一项直接告诉你靠拢程度
        }

# ============================================================================
# 4. 执行函数
# ============================================================================
def main():
    cfg = Config()
    dataset = JointCollabDataset(cfg)
    
    if len(dataset) == 0:
        print("\n❌ 数据匹配失败")
        return

    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=4)

    from src.models.Mapping_network import LipAE, AudioProjector
    trainer = Trainer(cfg, LipAE(768), AudioProjector(768))

    print(f"🚀 开始训练 | 目标: 最小化 Align/Recon Loss，最大化 Similarity")
    # 打印表头
    print(f"{'Epoch':<8} | {'Total Loss':<12} | {'Align (↓)':<12} | {'Recon*λ':<12} | {'Sim (↑)':<10}")
    print("-" * 75)

    for epoch in range(cfg.num_epochs):
        m = trainer.train_epoch(loader, epoch)
        
        # 打印每一轮的结果
        # Sim (↑) 越接近 1.0，说明 Vis 和 Aud 特征提取越一致
        print(f"E{epoch+1:04d}   "
              f"| {m['total']:<12.6f} "
              f"| {m['align']:<12.6f} "
              f"| {m['recon']:<12.6f} "
              f"| {m['similarity']:<10.4f}")
        
        if (epoch + 1) % cfg.save_every_n_epochs == 0:
            torch.save({"vis": trainer.vis_model.state_dict(), "aud": trainer.aud_projector.state_dict()}, 
                       cfg.ckpt_dir / f"checkpoint_e{epoch+1}.pth")

if __name__ == "__main__":
    main()