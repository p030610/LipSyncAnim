from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

from .render_compare_video import (
    PROJECT_ROOT,
    merge_audio_video,
    extract_audio_to_wav,
    extract_layer6_feature,
    find_matching_feature,
    audio_duration_seconds,
    render_comparison_video,
)
from .config import load_config
from .infer import build_model, load_checkpoint_config, resolve_path, run_dir_from_checkpoint
from .render_videos import infer_coords
from .topology import MouthTopology

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample and render side-by-side comparison videos.")
    parser.add_argument(
        "--video-dirs",
        type=Path,
        nargs="+",
        default=[Path("0319/p1_video"), Path("0319/p2_video"), Path("0319/p3_video")],
        help="Candidate video directories.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("0319/runs/stage1_base/best.pt"),
        help="Checkpoint path.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("0319/configs/stage1_base.yaml"),
        help="Fallback config path.",
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=Path("data/processed/features_layer6"),
        help="Root directory of precomputed layer6 features.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save comparison mp4 files.")
    parser.add_argument("--work-dir", type=Path, default=None, help="Directory for temporary wav/feature/video artifacts.")
    parser.add_argument("--num-samples", type=int, default=3, help="How many videos to sample.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed; 0 means current time.")
    parser.add_argument("--panel-height", type=int, default=720, help="Output panel height.")
    return parser.parse_args()


def collect_videos(video_dirs: list[Path]) -> tuple[list[Path], list[Path]]:
    existing_dirs: list[Path] = []
    videos: list[Path] = []
    for path in video_dirs:
        resolved = path if path.is_absolute() else PROJECT_ROOT / path
        if resolved.is_dir():
            existing_dirs.append(resolved)
            videos.extend(sorted(resolved.glob("*.mp4")))
    return existing_dirs, videos


def main() -> None:
    args = parse_args()
    ckpt_path = resolve_path(args.checkpoint)
    cfg_path = resolve_path(args.config)
    feature_root = resolve_path(args.feature_root)
    run_dir = run_dir_from_checkpoint(ckpt_path)
    output_dir = run_dir / "compare_videos" if args.output_dir is None else (
        args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    )
    work_dir = run_dir / "compare_videos_work" if args.work_dir is None else (
        args.work_dir if args.work_dir.is_absolute() else PROJECT_ROOT / args.work_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    existing_dirs, videos = collect_videos(list(args.video_dirs))
    if not videos:
        raise RuntimeError("No mp4 files found in the provided video directories.")

    seed = args.seed if args.seed != 0 else int(time.time())
    rng = random.Random(seed)
    selected = rng.sample(videos, k=min(args.num_samples, len(videos)))

    fallback_cfg = load_config(cfg_path)
    ckpt, cfg = load_checkpoint_config(ckpt_path, fallback_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    topo = MouthTopology()

    print(f"seed={seed}")
    print(f"video_dirs={','.join(str(p) for p in existing_dirs)}")
    print(f"num_candidates={len(videos)}")
    print(f"selected={len(selected)}")

    for rank, video_path in enumerate(selected, start=1):
        sample_work_dir = work_dir / video_path.stem
        sample_work_dir.mkdir(parents=True, exist_ok=True)
        wav_path = sample_work_dir / f"{video_path.stem}.wav"
        fallback_feature_path = sample_work_dir / f"{video_path.stem}_layer6.npy"
        silent_compare_path = sample_work_dir / f"{video_path.stem}_compare_silent.mp4"
        final_output_path = output_dir / f"{video_path.stem}_compare.mp4"

        extract_audio_to_wav(video_path, wav_path)
        feature_path = find_matching_feature(video_path, feature_root)
        if feature_path is None:
            feature_path = fallback_feature_path
            extract_layer6_feature(wav_path, feature_path)

        pred_coords, _ = infer_coords(model, cfg, feature_path, device)
        render_comparison_video(
            video_path=video_path,
            pred_coords=pred_coords,
            output_path=silent_compare_path,
            topo=topo,
            panel_height=args.panel_height,
            video_to_audio_scale=cfg.data.video_to_audio_scale,
        )
        merge_audio_video(silent_compare_path, wav_path, final_output_path)
        print(
            f"[{rank}/{len(selected)}] video={video_path.name} "
            f"feature={feature_path.name} output={final_output_path}"
        )


if __name__ == "__main__":
    main()
