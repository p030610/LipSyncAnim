from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch


DEFAULT_CKPT_NAME = "landmark_ref_to_rgb_roi_v2_temporal_frontalized_v19_params_holdoutP556_rand100_v1"


def parse_args() -> argparse.Namespace:
    home = Path.home()
    repo_root = Path(os.environ.get("LIPSYNC_REPO_DIR", home / "LipSyncAnim"))
    data_root = Path(os.environ.get("LIPSYNC_DATA_ROOT", home / "data/lipsync/processed"))
    ckpt = Path(
        os.environ.get(
            "LIPSYNC_ROI_CHECKPOINT",
            repo_root / "checkpoints" / DEFAULT_CKPT_NAME / "checkpoint_best.pth",
        )
    )
    parser = argparse.ArgumentParser(description="Check ROI generator dependencies on EC2.")
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--data-root", type=Path, default=data_root)
    parser.add_argument("--roi-root", type=Path, default=Path(os.environ.get("LIPSYNC_ROI_ROOT", data_root / "Image")))
    parser.add_argument("--checkpoint", type=Path, default=ckpt)
    parser.add_argument("--video-id", type=str, default="P8_101")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if str(args.repo_root) not in sys.path:
        sys.path.insert(0, str(args.repo_root))

    paths = {
        "repo_root": args.repo_root,
        "multimodal_embedding": args.repo_root / "multimodal_embedding",
        "mapping_network": args.repo_root / "src/models/Mapping_network.py",
        "roi_root": args.roi_root,
        "checkpoint": args.checkpoint,
        "checkpoint_config": args.checkpoint.parent / "config.json",
    }
    for name, path in paths.items():
        print(f"{name}={path} exists={path.exists()}")

    from multimodal_embedding.infer_audio_to_rgb_roi import list_gt_roi_frames
    from multimodal_embedding.infer_audio_landmark_ref_to_rgb_roi import load_roi_model

    frames = list_gt_roi_frames(args.roi_root, args.video_id)
    print(f"reference_frames[{args.video_id}]={len(frames)}")
    if frames:
        print(f"reference_example={frames[len(frames)//2][1]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} device={device}")
    if args.checkpoint.exists():
        vis_model, fuser, geometry_mean, geometry_std, pose_mean, pose_std, pose_dim = load_roi_model(args.checkpoint, device)
        print(f"roi_model_loaded=True geometry_dim={len(geometry_mean)} pose_dim={pose_dim}")
        del vis_model, fuser


if __name__ == "__main__":
    main()
