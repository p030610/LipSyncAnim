from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check EC2 Stage1 training prerequisites.")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("LIPSYNC_DATA_ROOT", "/data/lipsync/processed")))
    parser.add_argument("--audio-root", type=Path, default=None)
    parser.add_argument("--landmark-root", type=Path, default=None)
    parser.add_argument("--label-path", type=Path, default=None)
    return parser.parse_args()


def count_npy(root: Path, limit: int = 100_000) -> int:
    count = 0
    for _ in root.rglob("*.npy"):
        count += 1
        if count >= limit:
            break
    return count


def main() -> None:
    args = parse_args()
    audio_root = args.audio_root or args.data_root / "features_layer6"
    landmark_root = args.landmark_root or args.data_root / "frontalized_facial81_with_only_trainsets"
    label_path = args.label_path or args.data_root / "moco_landmark_out_teeth_overfit_k_64_with_only_trainsets" / "final_all_labels.npy"

    print(f"python_torch={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda_device_count={torch.cuda.device_count()}")
        print(f"cuda_device_name={torch.cuda.get_device_name(0)}")

    checks = {
        "audio_root": audio_root,
        "landmark_root": landmark_root,
        "label_path": label_path,
    }
    for name, path in checks.items():
        print(f"{name}={path} exists={path.exists()}")

    if audio_root.exists():
        print(f"audio_npy_count_at_least={count_npy(audio_root)}")
    if landmark_root.exists():
        print(f"landmark_npy_count_at_least={count_npy(landmark_root)}")
    if label_path.exists():
        labels = np.load(label_path, allow_pickle=True).item()
        print(f"label_count={len(labels)}")


if __name__ == "__main__":
    main()
