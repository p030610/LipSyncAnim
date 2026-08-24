from __future__ import annotations

# How to run:
# PYTHONPATH=0325/src python 0325/scripts/qualify_lower_face_audio_authority_scorer_v2.py --help

import argparse
from pathlib import Path

from lower_face_generator_v2.audio_authority_qualification_v2 import (
    AuthorityCoordinatorConfigV2,
    qualify_authority_v2,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and transactionally qualify sequence authority v2."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--cohort-seed", type=int, required=True)
    parser.add_argument("--model-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--train-pairs-per-domain", type=int, default=4096)
    parser.add_argument("--val-pairs-per-domain", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument(
        "--inject-failure",
        choices=(
            "after_seed_1701", "during_seed_2701",
            "after_seed_2701_subgate", "before_final_rename",
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = qualify_authority_v2(AuthorityCoordinatorConfigV2(
        manifest=args.manifest,
        catalog=args.catalog,
        output_dir=args.output_dir,
        device=args.device,
        cohort_seed=args.cohort_seed,
        model_seeds=tuple(args.model_seeds),
        train_pairs_per_domain=args.train_pairs_per_domain,
        val_pairs_per_domain=args.val_pairs_per_domain,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        inject_failure=args.inject_failure,
    ))
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
