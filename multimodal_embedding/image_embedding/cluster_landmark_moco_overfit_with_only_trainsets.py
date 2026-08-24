import multiprocessing as mp
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import multimodal_embedding.image_embedding.cluster_landmark_moco_overfit as base

    cfg = base.CFG()
    cfg.npy_root = "data/processed/landmarks_final_fix_with_only_trainsets"
    cfg.img_root = "data/processed/image_landmarks_with_only_trainsets"
    cfg.out_root = "data/processed/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets"
    cfg.k = 64
    cfg.epochs = 500
    cfg.batch_size = 2048
    cfg.num_workers = 8
    cfg.input_dim = 81 if cfg.use_teeth else 80

    base.train_moco_landmark(cfg)
    base.save_cluster_images(cfg)


if __name__ == "__main__":
    mp.freeze_support()
    main()
