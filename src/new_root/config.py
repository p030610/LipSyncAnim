import torch
from pathlib import Path

class Config:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42
    
    # 路径配置
    root_dir = Path("/home/ser/Wav2vec2.0")
    aud_root = root_dir / "data/processed/features"
    masked_root = root_dir / "data/processed/masked_landmark"
    mask_coord_root = root_dir / "mask_coordinates"
    raw_aud_root = root_dir / "data/raw/audio"
    label_dict_path = root_dir / "contrastive_pair/final_all_labels.npy"
    stage1_ckpt = root_dir / "checkpoints/collab_v12_new/new_encoder_e350.pth"
    
    # 保存路径
    save_dir = Path("checkpoints/stage2_fusion_v7")
    preview_dir = Path("previews_stage2_v7")
    video_preview_dir = Path("previews_videos_v7")
    
    # 训练超参数
    batch_size = 128
    lr = 1e-4
    num_epochs = 500
    val_split = 0.05
    
    # 周期控制
    save_every_n = 50
    video_every_n = 10
    image_every_n = 10
    
    # Loss 权重
    w_l1_mouth = 5.0      
    w_l2_bg = 1.0         
    w_l3_full = 1.0       
    w_l4_fusion_roi = 50.0 

    @classmethod
    def make_dirs(cls):
        for p in [cls.save_dir, cls.preview_dir, cls.video_preview_dir]:
            p.mkdir(parents=True, exist_ok=True)