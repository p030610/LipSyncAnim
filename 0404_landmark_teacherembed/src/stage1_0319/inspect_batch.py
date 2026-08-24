from __future__ import annotations

import argparse

from torch.utils.data import DataLoader

from .config import load_config
from .dataset import Stage1Dataset, stage1_collate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a batch for clean stage1 reimplementation.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--batch-size", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    dataset = Stage1Dataset(cfg, split_name=args.split)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=stage1_collate,
    )
    batch = next(iter(loader))

    print("Stage1 batch inspection")
    print(f"split={args.split}")
    print(f"dataset_size={len(dataset)}")
    print(f"audio_root={dataset.audio_root}")
    print(f"landmark_root={dataset.landmark_root}")
    print(f"sequence_length={cfg.data.sequence_length}")
    print(f"context_frames={cfg.data.context_frames}")
    print(f"window_size={dataset.window_size}")
    print(f"audio_window_seq.shape={tuple(batch.audio_window_seq.shape)}")
    print(f"coords.shape={tuple(batch.coords.shape)}")
    print(f"teeth.shape={tuple(batch.teeth.shape)}")
    print(f"valid_mask.shape={tuple(batch.valid_mask.shape)}")
    print(f"audio_dtype={batch.audio_window_seq.dtype}")
    print(f"coords_dtype={batch.coords.dtype}")
    print(f"teeth_dtype={batch.teeth.dtype}")
    print(f"valid_counts={batch.valid_mask.sum(dim=1).tolist()}")
    print(f"teeth_min={float(batch.teeth.min()):.6f}")
    print(f"teeth_max={float(batch.teeth.max()):.6f}")


if __name__ == "__main__":
    main()
