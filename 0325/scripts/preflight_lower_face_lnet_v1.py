# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pillow", "pydantic"]
# ///
# How to run: PYTHONPATH=0325/src python 0325/scripts/preflight_lower_face_lnet_v1.py --help

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lower_face_generator_v2.preflight_lnet_v1 import ExpectedCounts, PreflightConfig, run_preflight


PRODUCTION_COUNTS = ExpectedCounts(clips=5_044, frames=2_172_075, train=4_548, val=254, test=242)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fail-closed L-Net V1 full-corpus preflight.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-syncnet-mels", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_preflight(PreflightConfig(
        manifest=args.manifest, catalog=args.catalog, output_dir=args.output_dir,
        expected=PRODUCTION_COUNTS, prepare_mels=args.prepare_syncnet_mels,
        mel_cache_dir=args.output_dir / "syncnet_mels" if args.prepare_syncnet_mels else None,
        resume=args.resume,
    ))
    print(json.dumps({
        "report": str(report.report_path.resolve()),
        "production_ready": report.production_ready,
        "failures": len(report.failures),
        "mels_reused": report.mels_reused,
        "mels_rebuilt": report.mels_rebuilt,
    }, sort_keys=True))
    return 0 if report.production_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
