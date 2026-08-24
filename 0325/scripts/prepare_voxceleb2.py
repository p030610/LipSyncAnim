from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from voxceleb2_pipeline.prepare import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_MODEL_PATH,
    DEFAULT_PERMUTATION,
    audit_dataset,
    build_identity_split,
    extract_audio,
    extract_wav2vec_features,
    preprocess_dataset,
    validate_dataset,
)


def _selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--clip-ids", default="")
    parser.add_argument("--max-clips", type=int, default=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare VoxCeleb2 for frontal2d V8 ROI training."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("audit")

    audio = commands.add_parser("audio")
    audio.add_argument("--workers", type=int, default=4)
    audio.add_argument("--overwrite", action="store_true")
    _selection(audio)

    process = commands.add_parser("preprocess")
    process.add_argument("--workers", type=int, default=1)
    process.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    process.add_argument(
        "--permutation-path",
        type=Path,
        default=DEFAULT_PERMUTATION,
    )
    process.add_argument("--roi-size", type=int, default=192)
    process.add_argument("--overwrite", action="store_true")
    _selection(process)

    features = commands.add_parser("features")
    features.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    features.add_argument("--batch-size", type=int, default=8)
    features.add_argument("--local-files-only", action="store_true")
    features.add_argument("--overwrite", action="store_true")
    _selection(features)

    qa = commands.add_parser("qa")
    qa.add_argument("--minimum-detection-ratio", type=float, default=0.98)
    qa.add_argument("--maximum-missing-run", type=int, default=5)
    qa.add_argument("--maximum-reprojection-rmse", type=float, default=0.5)
    qa.add_argument("--minimum-frame-count-ratio", type=float, default=0.9)
    qa.add_argument("--require-audio-features", action="store_true")

    split = commands.add_parser("split")
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--val-fraction", type=float, default=0.05)
    split.add_argument("--test-fraction", type=float, default=0.05)
    return parser.parse_args()


def _clip_ids(value: str) -> set[str] | None:
    values = {token.strip() for token in value.split(",") if token.strip()}
    return values or None


def main() -> None:
    args = parse_args()
    if args.command == "audit":
        result = audit_dataset(args.data_root)
    elif args.command == "audio":
        result = extract_audio(
            args.data_root,
            workers=args.workers,
            clip_ids=_clip_ids(args.clip_ids),
            max_clips=args.max_clips,
            overwrite=args.overwrite,
        )
    elif args.command == "preprocess":
        result = preprocess_dataset(
            args.data_root,
            model_path=args.model_path,
            permutation_path=args.permutation_path,
            workers=args.workers,
            clip_ids=_clip_ids(args.clip_ids),
            max_clips=args.max_clips,
            overwrite=args.overwrite,
            roi_size=args.roi_size,
        )
    elif args.command == "features":
        result = extract_wav2vec_features(
            args.data_root,
            device=args.device,
            batch_size=args.batch_size,
            local_files_only=args.local_files_only,
            overwrite=args.overwrite,
            clip_ids=_clip_ids(args.clip_ids),
            max_clips=args.max_clips,
        )
    elif args.command == "qa":
        result = validate_dataset(
            args.data_root,
            minimum_detection_ratio=args.minimum_detection_ratio,
            maximum_missing_run=args.maximum_missing_run,
            maximum_reprojection_rmse=args.maximum_reprojection_rmse,
            minimum_frame_count_ratio=args.minimum_frame_count_ratio,
            require_audio_features=args.require_audio_features,
        )
    elif args.command == "split":
        result = build_identity_split(
            args.data_root,
            seed=args.seed,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
        )
    else:
        raise RuntimeError(args.command)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
