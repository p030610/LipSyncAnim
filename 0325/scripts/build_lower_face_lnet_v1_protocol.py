# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: uv run 0325/scripts/build_lower_face_lnet_v1_protocol.py --help

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "0325" / "src"))

from lower_face_generator_v2.protocol_lnet_v1 import (  # noqa: E402
    ProtocolContractError,
    VARIANT_NAMES,
    build_protocol,
)
from lower_face_generator_v2.checkpoint_lnet_v1 import file_sha256  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a frozen lower_face_lnet_v1 evaluation protocol.")
    parser.add_argument("--pairs-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    for name in VARIANT_NAMES:
        parser.add_argument(f"--{name.lower()}", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
        if not isinstance(pairs, list):
            raise ProtocolContractError("pairs JSON must be a list")
        variants = {name: getattr(args, name.lower().replace("-", "_")) for name in VARIANT_NAMES}
        payload = build_protocol(
            args.output,
            pairs=pairs,
            variants=variants,
            source_manifest_sha256=file_sha256(args.source_manifest),
            index_file_sha256=file_sha256(args.index),
        )
    except (OSError, json.JSONDecodeError, ProtocolContractError) as error:
        print(json.dumps({"status": "error", "error": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps({
        "status": "ok",
        "protocol": str(args.output.resolve()),
        "protocol_sha256": payload["protocol_sha256"],
        "pairs": len(payload["pairs"]),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
