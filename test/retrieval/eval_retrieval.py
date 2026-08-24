import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==============================================================================
# 1. 模型定义 (保持结构匹配权重)
# ==============================================================================
class AudioProjector(nn.Module):
    def __init__(self, dim=768):
        super(AudioProjector, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, dim)
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(1)
        return self.net(x)

# ==============================================================================
# 2. 独立 Dataloader 逻辑 (支持递归扫描)
# ==============================================================================
def parse_key_and_fx(file_path):
    base = os.path.basename(file_path)
    m_key = re.match(r"^(.*?)(?:_fx|_f)\d+", base)
    if not m_key: return None, None
    key = m_key.group(1)
    m_fx = re.search(r"_(?:fx|f)(\d+)", base)
    if not m_fx: return None, None
    fx = int(m_fx.group(1))
    return key, fx

class StandaloneDataset(Dataset):
    def __init__(self, image_root, audio_root, use_precomputed=True):
        self.image_root = os.path.abspath(image_root)
        self.audio_root = os.path.abspath(audio_root)
        self.use_precomputed = use_precomputed
        
        self.samples = []
        valid_ext = '.pt' if use_precomputed else '.jpg'
        for root, _, files in os.walk(self.image_root):
            for f in files:
                if f.lower().endswith(valid_ext):
                    self.samples.append(os.path.join(root, f))
        
        self.samples = sorted(self.samples)
        
        self.audio_map = {}
        for root, _, files in os.walk(self.audio_root):
            for f in files:
                if f.endswith('.npy'):
                    self.audio_map[f] = os.path.join(root, f)
        
        print(f"--- [Dataset] 模式: {'特征(.pt)' if use_precomputed else '图片'} ---")
        print(f"样本总数: {len(self.samples)} | 音频文件数: {len(self.audio_map)}")
        self.audio_cache = {}

    def _get_interpolated_audio(self, audio_feat, fx):
        pos = fx * 5.0 / 3.0
        T = audio_feat.shape[0]
        idx_low = min(int(np.floor(pos)), T - 1)
        idx_high = min(int(np.ceil(pos)), T - 1)
        alpha = pos - idx_low
        return (1 - alpha) * audio_feat[idx_low] + alpha * audio_feat[idx_high]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path = self.samples[idx]
        key, fx = parse_key_and_fx(file_path)
        img_tensor = torch.load(file_path, map_location='cpu')
        if isinstance(img_tensor, dict):
            img_tensor = img_tensor.get("feature", img_tensor)

        target_audio_name = f"{key}_c.npy"
        audio_full_path = self.audio_map.get(target_audio_name)
        if audio_full_path not in self.audio_cache:
            self.audio_cache[audio_full_path] = torch.from_numpy(np.load(audio_full_path).astype(np.float32))
        
        sampled_audio_vec = self._get_interpolated_audio(self.audio_cache[audio_full_path], fx)
        return {"image": img_tensor, "audio_feat": sampled_audio_vec}

# ==============================================================================
# 3. 核心评估函数 (显存优化版)
# ==============================================================================
@torch.no_grad()
def run_full_retrieval_test(model_path, data_root_img, data_root_aud, device):
    if not model_path.exists():
        print(f"跳过：找不到模型 {model_path}")
        return

    model = AudioProjector(dim=768).to(device)
    ckpt = torch.load(str(model_path), map_location=device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    dataset = StandaloneDataset(data_root_img, data_root_aud, use_precomputed=True)
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)
    
    all_preds, all_targets = [], []
    print(f"\n--- [开始评估] 模型: {model_path.name} ---")
    
    for batch in tqdm(loader, desc="[1/2] 提取全量特征"):
        target_feats = batch['image'].to(device)
        aud_feats = batch['audio_feat'].to(device)
        pred_feats = model(aud_feats)
        all_preds.append(F.normalize(pred_feats, p=2, dim=-1))
        all_targets.append(F.normalize(target_feats, p=2, dim=-1))
    
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # --- 显存优化：分块计算相似度并排名 ---
    num_samples = all_preds.size(0)
    ranks = torch.zeros(num_samples, device=device)
    
    # 每次计算 1000 个音频对应的所有图像匹配度
    chunk_size = 1000 
    for i in tqdm(range(0, num_samples, chunk_size), desc="[2/2] 计算检索指标"):
        end = min(i + chunk_size, num_samples)
        # (chunk_size, 768) @ (768, num_samples) -> (chunk_size, num_samples)
        sim_chunk = torch.matmul(all_preds[i:end], all_targets.T)
        
        # 获取真值在每一行的排名
        # 真值索引就是对应的行号 [i, i+1, ..., end-1]
        target_indices = torch.arange(i, end, device=device)
        
        # 计算每一行的排名
        # 通过计算有多少个相似度大于正确位置的相似度来获取排名
        true_sims = sim_chunk[torch.arange(end - i), target_indices].view(-1, 1)
        # ranks[i:end] = (相似度 > 正确位置相似度) 的数量 + 1
        ranks[i:end] = (sim_chunk > true_sims).sum(dim=1) + 1

    # 计算最终 Recall@K 指标
    r1 = (ranks <= 1).float().mean().item()
    r5 = (ranks <= 5).float().mean().item()
    r10 = (ranks <= 10).float().mean().item()
    med_r = ranks.median().item()
    
    print(f"结果汇总：")
    print(f"Recall@1:  {r1:.2%}")
    print(f"Recall@5:  {r5:.2%}")
    print(f"Recall@10: {r10:.2%}")
    print(f"Median Rank: {med_r}")
    print("-" * 50)

# ==============================================================================
# 4. 路径配置与执行
# ==============================================================================
if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 清理显存碎片
    torch.cuda.empty_cache()
    
    # 获取根目录
    CURRENT_FILE = Path(__file__).resolve()
    ROOT = CURRENT_FILE.parents[2]
    
    IMG_FEAT_DIR = ROOT / "data" / "processed" / "Image_features_768"
    AUD_FEAT_DIR = ROOT / "data" / "processed" / "features"
    
    MODELS = [
        ROOT / "checkpoints" / "early_embedding" / "1e-4_64bs_10mse.pth",
        ROOT / "checkpoints" / "audio_visual_cluster_alignment" / "30.33.pth"
    ]
    
    for m_path in MODELS:
        run_full_retrieval_test(m_path, IMG_FEAT_DIR, AUD_FEAT_DIR, DEVICE)