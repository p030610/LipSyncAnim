from __future__ import annotations

# How to run:
# PYTHONPATH=0325/src python 0325/scripts/train_lower_face_audio_authority_scorer_v1.py --help

import argparse
from pathlib import Path

from lower_face_generator_v2.audio_authority_training_v1 import (
    AuthorityTrainingConfig,
    train_and_qualify,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and fixed-val qualify lower_face_audio_authority_scorer_v1."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-pairs-per-domain", type=int, default=4096)
    parser.add_argument("--val-pairs-per-domain", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = train_and_qualify(AuthorityTrainingConfig(
        manifest=args.manifest, catalog=args.catalog, output_dir=args.output_dir,
        device=args.device, seed=args.seed,
        train_pairs_per_domain=args.train_pairs_per_domain,
        val_pairs_per_domain=args.val_pairs_per_domain, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
    ))
    print(checkpoint.resolve())


if __name__ == "__main__":
    main()
