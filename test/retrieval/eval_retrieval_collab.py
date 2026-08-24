import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import re

# ==============================================================================
# 1. 模型定义 (必须包含完整的 17 层 Decoder 以便加载，但评估只用 Encoder)
# ==============================================================================
class LipAE(nn.Module):
    def __init__(self, latent_dim=768):
        super().__init__()
        res = models.resnet18(weights=None)
        res.fc = nn.Linear(512, latent_dim)
        self.encoder = res
        
        # 即使评估不用 Decoder，结构也必须对应才能成功 load_state_dict
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512), nn.ReLU(),
            nn.ConvTranspose2d(512, 256, 4, 1, 0), nn.BatchNorm2d(256), nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 3, 1),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.encoder(x)

class AudioProjector(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
            nn.Linear(1024, dim)
        )
    def forward(self, x):
        return self.net(x)

# ==============================================================================
# 2. 评估专用 Dataset (直接读取原始 .jpg 和 .npy)
# ==============================================================================
class EvalDataset(Dataset):
    def __init__(self, image_root, audio_root):
        self.image_root = Path(image_root)
        self.audio_root = Path(audio_root)
        
        # 递归扫描所有原始图片
        self.image_paths = sorted(list(self.image_root.rglob('*.jpg')))
        # 建立音频索引
        self.audio_map = {p.name: p for p in self.audio_root.rglob('*.npy')}
        
        self.transform = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor()
        ])
        self.audio_cache = {}

    def __len__(self): return len(self.image_paths)

    def __getitem__(self, idx):
        img_p = self.image_paths[idx]
        img = self.transform(Image.open(img_p).convert("RGB"))
        
        # 解析文件名：P3_4_f1.jpg -> P3_4, 1
        base = img_p.name
        key_match = re.match(r"^(.*?)(?:_fx|_f)\d+", base)
        key = key_match.group(1) if key_match else ""
        fx_match = re.search(r"_(?:fx|f)(\d+)", base)
        fx = int(fx_match.group(1)) if fx_match else 1
        
        # 匹配音频特征
        aud_name = f"{key}_c.npy" if f"{key}_c.npy" in self.audio_map else f"{key}.npy"
        aud_p = self.audio_map[aud_name]
        if aud_p not in self.audio_cache:
            self.audio_cache[aud_p] = np.load(aud_p)
            
        raw_aud = self.audio_cache[aud_p]
        pos = (fx - 1) * (50.0 / 30.0) # 0-indexed 对齐
        aud_vec = raw_aud[min(int(pos), len(raw_aud)-1)]
        
        return {"img": img, "aud_vec": aud_vec}

# ==============================================================================
# 3. 评估程序
# ==============================================================================
@torch.no_grad()
def run_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ROOT = Path.cwd()
    
    # 路径配置
    JOINT_CKPT = ROOT / "checkpoints" / "collab_v2" / "joint_collab_fixed_e1000.pth"
    IMG_DIR = ROOT / "data" / "processed" / "Image"
    AUD_DIR = ROOT / "data" / "processed" / "features"

    # 1. 加载模型与权重 (显式拆解 vis 和 aud)
    vis_model = LipAE(latent_dim=768).to(device)
    aud_projector = AudioProjector(dim=768).to(device)
    
    print(f"--- 正在加载协作权重提取特征: {JOINT_CKPT.name} ---")
    ckpt = torch.load(str(JOINT_CKPT), map_location=device)
    vis_model.load_state_dict(ckpt['vis'])
    aud_projector.load_state_dict(ckpt['aud'])
    
    vis_model.eval()
    aud_projector.eval()

    # 2. 提取特征
    dataset = EvalDataset(IMG_DIR, AUD_DIR)
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=8)
    
    all_z_v, all_z_a = [], []
    for batch in tqdm(loader, desc="[Step 1/2] 正在使用自研模型提取特征"):
        imgs = batch['img'].to(device)
        auds = batch['aud_vec'].to(device).float()
        
        z_v = vis_model(imgs) # 使用你自己的 Encoder 提取特征
        z_a = aud_projector(auds) # 使用你自己的 Projector 提取特征
        
        all_z_v.append(F.normalize(z_v, p=2, dim=-1))
        all_z_a.append(F.normalize(z_a, p=2, dim=-1))
        
    all_z_v = torch.cat(all_z_v, dim=0)
    all_z_a = torch.cat(all_z_a, dim=0)

    # 3. 计算检索排名 (Recall@K)
    num_samples = all_z_v.size(0)
    ranks = torch.zeros(num_samples, device=device)
    chunk_size = 2000 # 显存优化

    for i in range(0, num_samples, chunk_size):
        end = min(i + chunk_size, num_samples)
        # 计算音频特征对全量图像特征的相似度
        sim_matrix = torch.matmul(all_z_a[i:end], all_z_v.T) 
        
        for j in range(end - i):
            idx = i + j
            true_sim = sim_matrix[j, idx]
            ranks[idx] = (sim_matrix[j] > true_sim).sum() + 1

    # 4. 输出结果
    r1 = (ranks <= 1).float().mean().item()
    r10 = (ranks <= 10).float().mean().item()
    med_r = ranks.median().item()
    
    print("\n" + "="*50)
    print(f"协作训练模型检索性能 (N={num_samples})")
    print(f"Recall@1:  {r1:.2%}")
    print(f"Recall@10: {r10:.2%}")
    print(f"Median Rank: {med_r:.1f}")
    print("="*50)

if __name__ == "__main__":
    run_evaluation()