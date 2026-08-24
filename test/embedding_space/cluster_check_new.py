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
# 1. Model Definitions (保持结构以匹配权重索引)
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
    调整后的音频投影层：
    net.0: Linear(768 -> 1024)
    net.1: BatchNorm1d(1024)
    net.2: ReLU
    net.3: Linear(1024 -> 768)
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
# 自动选择最新的或指定的 Checkpoint
#PROJECTOR_CKPT = ROOT_DIR / "checkpoints" / "audio_visual_alignment_r10" / "3.5878.pth"
PROJECTOR_CKPT = ROOT_DIR / "checkpoints" / "audio_visual_cluster_alignment" / "29.93_Xmse.pth"
IMAGE_DIR = ROOT_DIR / "data" / "processed" / "Image" / "P3_roi"
DECODER_CKPT = ROOT_DIR / "checkpoints" / "early_Image" / "1e-4_64bs.pt"

# ==============================================================================
# 3. Helper Functions
# ==============================================================================
def load_robust_state_dict(model, ckpt_path, device):
    """
    强健的权重加载函数：自动处理完整 Checkpoint 字典和模型结构微调
    """
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint 没找到: {ckpt_path}")
    
    ckpt = torch.load(str(ckpt_path), map_location=device)
    
    # 核心修复：如果发现是训练大礼包，提取其中的 model_state_dict
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        print(f"--- [Info] 从检查点提取了 model_state_dict (Epoch: {ckpt.get('epoch', 'unknown')}) ---")
    else:
        state_dict = ckpt

    # 使用 strict=False 允许少量的结构差异（例如 BatchNorm 的统计值）
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    
    if len(missing) > 0:
        print(f"--- [Warning] 缺失的 Key: {missing} ---")
    if len(unexpected) > 0:
        print(f"--- [Warning] 多余的 Key: {unexpected} ---")
    
    return model

def get_interpolated_audio(audio_feat, fx):
    # Wav2Vec 2.0 (50Hz) 与 视频 (30fps) 的比例是 5:3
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
    print(f"--- [Full Model Inference] Running on: {device} ---")

    # 1. 加载音频投影模型
    a_model = AdjustedAudioProjector(dim=768).to(device)
    load_robust_state_dict(a_model, PROJECTOR_CKPT, device)
    a_model.eval()
    print(f"Audio model loaded: {PROJECTOR_CKPT.name}")

    # 2. 加载视觉编码器
    v_model = LipAE768_EncoderOnly().to(device)
    # 视觉模型通常是单纯的 state_dict，或者是包含 "state_dict" key 的字典
    v_ckpt = torch.load(str(DECODER_CKPT), map_location=device)
    v_state = v_ckpt["state_dict"] if "state_dict" in v_ckpt else v_ckpt
    v_model.load_state_dict(v_state, strict=False)
    v_model.eval()
    print(f"Visual model loaded: {DECODER_CKPT.name}")

    # 3. 准备数据
    if not AUDIO_PATH.exists():
        print(f"错误: 找不到音频特征文件 {AUDIO_PATH}")
        return

    raw_audio = np.load(AUDIO_PATH)
    img_paths = sorted(
        list(IMAGE_DIR.glob("P3_4_f*.jpg")),
        key=lambda x: int(x.stem.split('_f')[-1])
    )
    num_frames = len(img_paths)
    
    if num_frames == 0:
        print(f"错误: 在 {IMAGE_DIR} 没找到匹配的图片文件")
        return

    v_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor()
    ])

    z_a_all, z_v_all = [], []
    print(f"Processing {num_frames} frames...")

    with torch.no_grad():
        for i in range(num_frames):
            # 获取当前帧对应的插值音频特征
            a_feat = get_interpolated_audio(raw_audio, i)
            a_tensor = torch.from_numpy(a_feat).float().unsqueeze(0).to(device)
            z_a = a_model(a_tensor).cpu().numpy().flatten()

            # 加载并处理对应图像
            img = Image.open(img_paths[i]).convert("RGB")
            z_v = v_model(
                v_transform(img).unsqueeze(0).to(device)
            ).cpu().numpy().flatten()

            z_a_all.append(z_a)
            z_v_all.append(z_v)

    # 4. 降维可视化
    pca = PCA(n_components=2)
    features_concat = np.vstack([z_a_all, z_v_all])
    pca_res = pca.fit_transform(features_concat)
    
    z_a_pca = pca_res[:num_frames]
    z_v_pca = pca_res[num_frames:]

    plt.figure(figsize=(12, 10))

    # 绘制对齐连线 (灰色细线)
    for i in range(num_frames):
        plt.plot(
            [z_a_pca[i, 0], z_v_pca[i, 0]],
            [z_a_pca[i, 1], z_v_pca[i, 1]],
            color="gray",
            alpha=0.15,
            linewidth=0.8
        )

    # 音频嵌入点 (深紫色点)
    plt.scatter(
        z_a_pca[:, 0], z_a_pca[:, 1],
        c="#440154", label="Audio Projection", s=50, edgecolors='white', linewidth=0.5
    )

    # 视觉嵌入点 (红色叉号)
    plt.scatter(
        z_v_pca[:, 0], z_v_pca[:, 1],
        c="red", marker="x", label="Visual Embedding", s=30, alpha=0.7
    )

    plt.title(f"Audio-Visual Alignment Visualization (PCA)\nSource: {PROJECTOR_CKPT.name}")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    
    save_path = "final_true_alignment.png"
    plt.savefig(save_path, dpi=250, bbox_inches='tight')
    print(f"--- [Success] Alignment plot saved as: {save_path} ---")

if __name__ == "__main__":
    run_true_dual_alignment()