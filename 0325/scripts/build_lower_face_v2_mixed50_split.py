from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2.pilot import build_mixed_50_split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic mixed-domain Lower-Face V2 pilot split.")
    parser.add_argument(
        "--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz")
    )
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "0325" / "runs" / "lower_face_generator_v2_mixed50" / "split.json",
    )
    parser.add_argument("--hdtf-train", type=int, default=30)
    parser.add_argument("--voxceleb2-train", type=int, default=20)
    parser.add_argument("--validation-per-domain", type=int, default=5)
    parser.add_argument("--minimum-frames", type=int, default=300)
    parser.add_argument("--seed", type=int, default=325)
    args = parser.parse_args()
    payload = build_mixed_50_split(
        args.index, args.output,
        hdtf_train=args.hdtf_train,
        voxceleb2_train=args.voxceleb2_train,
        validation_per_domain=args.validation_per_domain,
        minimum_frames=args.minimum_frames,
        seed=args.seed,
    )
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
