#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

# --- How to run ---
# 1. Install uv: https://docs.astral.sh/uv/getting-started/installation/
# 2. Run with the project environment and source path:
#      PYTHONPATH=0325/src python 0325/scripts/qualify_lower_face_audio_authority_scorer_v3.py --help
# 3. Production CUDA qualification uses the selected Task 8j runtime profile.
# ------------------

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lower_face_generator_v2.audio_authority_qualification_v3 import (
    AuthorityCoordinatorConfigV3,
    qualify_authority_v3,
)

FAILURE_POINTS = (
    "after_pilot", "during_seed_1701", "after_seed_1701_gate",
    "during_seed_2701", "after_seed_2701_gate", "after_fixed_repeat",
    "after_stage_seed_1701", "after_stage_seed_2701",
    "after_stage_runtime_profile", "after_stage_checkpoint",
    "after_stage_sidecar", "after_stage_qualification", "after_stage_bundle",
    "before_final_rename",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and transactionally qualify token-local authority v3."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--runtime-profile", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--cohort-seed", type=int, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot-seed", type=int)
    mode.add_argument("--model-seeds", type=int, nargs="+")
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--train-pairs-per-domain", type=int, default=4096)
    parser.add_argument("--val-pairs-per-domain", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--inject-failure", choices=FAILURE_POINTS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if (args.pilot_seed is None) == args.diagnostic_only:
        raise SystemExit("--diagnostic-only is required exactly with --pilot-seed")
    result = qualify_authority_v3(AuthorityCoordinatorConfigV3(
        manifest=args.manifest, catalog=args.catalog, output_dir=args.output_dir,
        runtime_profile=args.runtime_profile, device=args.device,
        cohort_seed=args.cohort_seed,
        model_seeds=tuple(args.model_seeds or ()), pilot_seed=args.pilot_seed,
        diagnostic_only=args.diagnostic_only,
        train_pairs_per_domain=args.train_pairs_per_domain,
        val_pairs_per_domain=args.val_pairs_per_domain, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        inject_failure=args.inject_failure,
    ))
    payload = result if isinstance(result, dict) else {"bundle": str(result.resolve())}
    print(json.dumps(payload, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
