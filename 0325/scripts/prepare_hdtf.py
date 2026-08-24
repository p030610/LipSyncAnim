from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hdtf_pipeline.metadata import (  # noqa: E402
    load_manifest,
    parse_official_metadata,
    write_manifest,
)
from hdtf_pipeline.prepare import (  # noqa: E402
    build_identity_split,
    download_sources,
    normalize_clips,
    preprocess_clips,
    select_clips,
)


DEFAULT_DATA_ROOT = Path(r"D:\LipSyncAnim_HDTF")
DEFAULT_METADATA_ROOT = PROJECT_ROOT / "0325" / "vendor" / "HDTF" / "HDTF_dataset"
DEFAULT_LEGACY_TEMPLATE = Path(
    r"C:\LipSyncAnim\data\processed\landmarks\P1_1\crop_f0_p2_mask.npy"
)


def add_selection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--categories", default="RD,WDA,WRA")
    parser.add_argument(
        "--identities",
        default="",
        help="Comma-separated identity or clip IDs.",
    )
    parser.add_argument("--max-clips", type=int, default=0)


def selected_from_args(args: argparse.Namespace):
    clips = load_manifest(args.manifest)
    categories = {
        token.strip().upper()
        for token in args.categories.split(",")
        if token.strip()
    }
    identities = {
        token.strip()
        for token in args.identities.split(",")
        if token.strip()
    }
    return select_clips(
        clips,
        categories=categories,
        identities=identities,
        max_clips=args.max_clips,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare HDTF for geometry/pose/audio-conditioned ROI training."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    metadata = subparsers.add_parser("manifest")
    metadata.add_argument("--metadata-root", type=Path, default=DEFAULT_METADATA_ROOT)
    metadata.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATA_ROOT / "metadata" / "official_clips.jsonl",
    )
    metadata.add_argument("--categories", default="RD,WDA,WRA")

    download = subparsers.add_parser("download")
    download.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    download.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_DATA_ROOT / "metadata" / "official_clips.jsonl",
    )
    download.add_argument("--max-height", type=int, default=1080)
    download.add_argument("--overwrite", action="store_true")
    add_selection_arguments(download)

    normalize = subparsers.add_parser("normalize")
    normalize.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    normalize.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_DATA_ROOT / "metadata" / "official_clips.jsonl",
    )
    normalize.add_argument("--fps", type=float, default=25.0)
    normalize.add_argument("--crf", type=int, default=18)
    normalize.add_argument("--preset", default="slow")
    normalize.add_argument(
        "--video-encoder",
        choices=("libx264", "h264_nvenc"),
        default="libx264",
    )
    normalize.add_argument("--overwrite", action="store_true")
    add_selection_arguments(normalize)

    process = subparsers.add_parser("preprocess")
    process.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    process.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_DATA_ROOT / "metadata" / "official_clips.jsonl",
    )
    process.add_argument(
        "--legacy-template",
        type=Path,
        default=DEFAULT_LEGACY_TEMPLATE,
    )
    process.add_argument("--face-landmarker-model", type=Path, default=None)
    process.add_argument("--overwrite", action="store_true")
    process.add_argument("--workers", type=int, default=1)
    add_selection_arguments(process)

    features = subparsers.add_parser("audio-features")
    features.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    features.add_argument("--local-files-only", action="store_true")
    features.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
    )
    features.add_argument("--chunk-seconds", type=float, default=4.0)
    features.add_argument("--overlap-seconds", type=float, default=0.4)
    features.add_argument("--overwrite", action="store_true")

    qa = subparsers.add_parser("qa")
    qa.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    qa.add_argument("--samples-per-clip", type=int, default=64)
    qa.add_argument("--minimum-detection-ratio", type=float, default=0.98)
    qa.add_argument("--maximum-missing-run", type=int, default=5)
    qa.add_argument("--maximum-alignment-rmse", type=float, default=0.5)
    qa.add_argument("--allow-missing-features", action="store_true")

    split = subparsers.add_parser("split")
    split.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--val-fraction", type=float, default=0.05)
    split.add_argument("--test-fraction", type=float, default=0.05)
    split.add_argument("--minimum-detection-ratio", type=float, default=0.98)
    split.add_argument("--maximum-missing-run", type=int, default=5)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "manifest":
        categories = [
            token.strip().upper()
            for token in args.categories.split(",")
            if token.strip()
        ]
        clips = parse_official_metadata(args.metadata_root, categories)
        write_manifest(args.output, clips)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "clips": len(clips),
                    "identities": len({clip.identity for clip in clips}),
                    "hours": sum(clip.duration_seconds for clip in clips) / 3600.0,
                },
                indent=2,
            )
        )
        return

    if args.command == "download":
        clips = selected_from_args(args)
        download_sources(
            clips,
            args.data_root,
            max_height=args.max_height,
            overwrite=args.overwrite,
        )
        return

    if args.command == "normalize":
        clips = selected_from_args(args)
        normalize_clips(
            clips,
            args.data_root,
            fps=args.fps,
            crf=args.crf,
            preset=args.preset,
            video_encoder=args.video_encoder,
            overwrite=args.overwrite,
        )
        return

    if args.command == "preprocess":
        clips = selected_from_args(args)
        results = preprocess_clips(
            clips,
            args.data_root,
            args.legacy_template,
            model_path=args.face_landmarker_model,
            overwrite=args.overwrite,
            workers=args.workers,
        )
        print(
            json.dumps(
                {
                    "processed": sum(result.status == "ok" for result in results),
                    "failed": sum(result.status != "ok" for result in results),
                },
                indent=2,
            )
        )
        return

    if args.command == "audio-features":
        command = [
            sys.executable,
            str(PROJECT_ROOT / "0325" / "scripts" / "wav2npy_layer6.py"),
            "--data-root",
            str(args.data_root / "raw" / "audio"),
            "--feat-root",
            str(args.data_root / "processed" / "features_layer6"),
            "--device",
            args.device,
            "--chunk-seconds",
            str(args.chunk_seconds),
            "--overlap-seconds",
            str(args.overlap_seconds),
        ]
        if args.local_files_only:
            command.append("--local-files-only")
        if args.overwrite:
            command.append("--overwrite")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(SRC_ROOT)
        completed = subprocess.run(command, check=False, env=environment)
        if completed.returncode:
            raise SystemExit(completed.returncode)
        return

    if args.command == "qa":
        command = [
            sys.executable,
            str(
                PROJECT_ROOT
                / "0325"
                / "scripts"
                / "validate_hdtf_full_qa.py"
            ),
            "--data-root",
            str(args.data_root),
            "--samples-per-clip",
            str(args.samples_per_clip),
            "--minimum-detection-ratio",
            str(args.minimum_detection_ratio),
            "--maximum-missing-run",
            str(args.maximum_missing_run),
            "--maximum-alignment-rmse",
            str(args.maximum_alignment_rmse),
        ]
        if args.allow_missing_features:
            command.append("--allow-missing-features")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(SRC_ROOT)
        completed = subprocess.run(command, check=False, env=environment)
        if completed.returncode:
            raise SystemExit(completed.returncode)
        return

    if args.command == "split":
        output = args.data_root / "splits" / "hdtf_identity_split_v1.json"
        payload = build_identity_split(
            args.data_root / "metadata" / "preprocess_qa.jsonl",
            output,
            seed=args.seed,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            minimum_detection_ratio=args.minimum_detection_ratio,
            maximum_missing_run=args.maximum_missing_run,
        )
        print(
            json.dumps(
                {
                    "output": str(output),
                    "train": len(payload["train"]),
                    "val": len(payload["val"]),
                    "test": len(payload["test"]),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
