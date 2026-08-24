# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "torch", "opencv-python"]
# ///
# How to run: uv run 0325/scripts/infer_lower_face_lnet_v1.py --help

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "0325" / "src"))

from lower_face_generator_v2.inference_lnet_v1 import (  # noqa: E402
    InferenceContractError,
    InferenceRequest,
    run_inference,
)
from lower_face_generator_v2.losses_lnet_v1 import STAGE_TERMS  # noqa: E402
from lower_face_generator_v2.protocol_lnet_v1 import load_protocol  # noqa: E402
from lower_face_generator_v2.checkpoint_lnet_v1 import file_sha256  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict foreground inference for lower_face_lnet_v1.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--checkpoint-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-index", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--source-clip", required=True)
    parser.add_argument("--driver-clip", required=True)
    parser.add_argument("--mode", choices=("reconstruction", "cross_drive"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--driver-start", type=int, default=0)
    parser.add_argument("--driver-end", type=int)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--source-audio", type=Path)
    parser.add_argument("--driver-audio", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--pair-id")
    parser.add_argument("--variant", default="B-L96")
    parser.add_argument("--expected-stage", choices=tuple(sorted(STAGE_TERMS)))
    parser.add_argument("--no-review", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        protocol = load_protocol(args.protocol) if args.protocol else None
        protocol_hash = protocol["protocol_sha256"] if protocol else None
        if protocol and file_sha256(args.index) != protocol["index_file_sha256"]:
            raise InferenceContractError("active index file SHA-256 does not match protocol")
        if protocol and file_sha256(args.manifest) != protocol["source_manifest_sha256"]:
            raise InferenceContractError("active source manifest SHA-256 does not match protocol")
        report = run_inference(
            InferenceRequest(
                checkpoint=args.checkpoint,
                expected_checkpoint_sha256=args.checkpoint_sha256,
                checkpoint_manifest=args.checkpoint_manifest,
                checkpoint_index=args.checkpoint_index,
                manifest=args.manifest,
                index=args.index,
                split=args.split,
                source_clip=args.source_clip,
                driver_clip=args.driver_clip,
                mode=args.mode,
                output_dir=args.output_dir,
                driver_start=args.driver_start,
                driver_end=args.driver_end,
                fps=args.fps,
                batch_size=args.batch_size,
                device=args.device,
                amp=args.amp,
                source_audio=args.source_audio,
                driver_audio=args.driver_audio,
                review_5view=not args.no_review,
                pair_id=args.pair_id,
                protocol_sha256=protocol_hash,
                variant=args.variant,
                expected_stage=args.expected_stage,
            )
        )
    except (InferenceContractError, ValueError, OSError) as error:
        print(json.dumps({"status": "error", "error": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps({
        "status": "ok",
        "manifest": str((args.output_dir / "manifest.json").resolve()),
        "manifest_sha256": report["manifest_sha256"],
        "checkpoint_status": report["checkpoint_status"],
        "frame_count": report["frame_count"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
