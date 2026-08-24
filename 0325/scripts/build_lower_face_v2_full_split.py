from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import build_full_dataset_split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the complete identity-disjoint M8 split.")
    parser.add_argument(
        "--index",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/split.json",
    )
    args = parser.parse_args()
    print(json.dumps(build_full_dataset_split(args.index, args.output), indent=2))


if __name__ == "__main__":
    main()
