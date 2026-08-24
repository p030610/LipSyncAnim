from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2.indexing import build_training_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact Lower-Face Generator V2 indexes.")
    parser.add_argument(
        "--manifest", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\manifest_mixed.jsonl")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2")
    )
    parser.add_argument("--pca-components", type=int, default=8)
    parser.add_argument("--pca-samples", type=int, default=12000)
    parser.add_argument("--center-samples-per-clip", type=int, default=256)
    parser.add_argument("--candidates-per-clip", type=int, default=64)
    parser.add_argument("--reference-bank-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--temporal-exclusion", type=int, default=16)
    parser.add_argument("--seed", type=int, default=325)
    args = parser.parse_args()
    summary = build_training_index(
        args.manifest,
        args.output_dir,
        pca_components=args.pca_components,
        pca_samples=args.pca_samples,
        center_samples_per_clip=args.center_samples_per_clip,
        candidates_per_clip=args.candidates_per_clip,
        reference_bank_size=args.reference_bank_size,
        sequence_length=args.sequence_length,
        temporal_exclusion=args.temporal_exclusion,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
