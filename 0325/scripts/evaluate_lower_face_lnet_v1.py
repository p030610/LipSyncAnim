# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "torch", "lpips==0.1.4"]
# ///
# How to run: uv run 0325/scripts/evaluate_lower_face_lnet_v1.py --help

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import lpips
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "0325" / "src"))

from lower_face_generator_v2.evaluation_lnet_v1 import (  # noqa: E402
    EvaluationContractError,
    evaluate_protocol,
    verify_artifact,
)
from lower_face_generator_v2.geometry_probe import LowerFaceGeometryProbeV2  # noqa: E402
from lower_face_generator_v2.protocol_lnet_v1 import ProtocolContractError  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Protocol-bound evaluation for lower_face_lnet_v1.")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run-manifest", action="append", type=Path, default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metric", action="append", default=[])
    parser.add_argument("--geometry-probe", type=Path)
    parser.add_argument("--geometry-probe-sha256")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        perceptual = None
        weights_sha256 = None
        geometry_probe = None
        geometry_probe_sha256 = None
        if "lpips" in args.metric:
            perceptual = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)
            digest = hashlib.sha256()
            for name, tensor in sorted(perceptual.state_dict().items()):
                digest.update(name.encode("utf-8"))
                digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
            weights_sha256 = digest.hexdigest()
        if args.geometry_probe is not None:
            if not args.geometry_probe_sha256:
                raise EvaluationContractError("geometry probe SHA-256 is required")
            geometry_probe_sha256 = verify_artifact(args.geometry_probe, args.geometry_probe_sha256)
            payload = torch.load(args.geometry_probe, map_location="cpu", weights_only=True)
            if payload.get("architecture_id") != LowerFaceGeometryProbeV2.architecture_version:
                raise EvaluationContractError("geometry probe architecture is incompatible")
            geometry_probe = LowerFaceGeometryProbeV2(int(payload.get("base_channels", 24)))
            geometry_probe.load_state_dict(payload["model"], strict=True)
            geometry_probe.eval().requires_grad_(False)
        report = evaluate_protocol(
            args.protocol,
            args.run_manifest,
            args.output_dir,
            metrics=tuple(args.metric),
            perceptual=perceptual,
            lpips_weights_sha256=weights_sha256,
            geometry_probe=geometry_probe,
            geometry_probe_sha256=geometry_probe_sha256,
        )
    except (EvaluationContractError, ProtocolContractError, OSError, ValueError) as error:
        print(json.dumps({"status": "error", "error": str(error)}), file=sys.stderr)
        return 2
    print(json.dumps({
        "status": "ok",
        "protocol_sha256": report["protocol_sha256"],
        "rows": len(report["rows"]),
        "summary": str((args.output_dir / "evaluation_summary.json").resolve()),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
