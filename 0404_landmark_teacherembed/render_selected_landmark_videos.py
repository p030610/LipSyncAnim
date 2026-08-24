from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "0404_landmark_teacherembed" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from stage1_0319.config import load_config
from stage1_0319.infer import build_model, load_checkpoint_config
from stage1_0319.render_videos import (
    audio_duration_seconds,
    infer_coords,
    merge_audio_video,
    render_silent_video,
    resample_audio_predictions_to_landmarks,
)
from stage1_0319.topology import MouthTopology

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render selected landmark prediction videos with audio.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "0404_landmark_teacherembed" / "runs" / "stage1_landmark_teacherembed__ctx2_win5_h512_lat256_g3_t2_bs64_lr2e-4" / "best.pt",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "0404_landmark_teacherembed" / "configs" / "stage1_base.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "0404_landmark_teacherembed" / "selected_landmark_videos",
    )
    parser.add_argument("--canvas-size", type=int, default=512)
    parser.add_argument(
        "--noise-marker-path",
        type=Path,
        default=PROJECT_ROOT / "0401_audio_analysis" / "noise_hold_markers_threshold_0p1.json",
    )
    parser.add_argument(
        "--items",
        nargs="+",
        default=[
            "P8_31::data/raw/audio/P8_16khz/P8_31.wav::data/processed/features_layer6/P8_16khz/P8_31_c.npy",
            "P8_45::data/raw/audio/P8_16khz/P8_45.wav::data/processed/features_layer6/P8_16khz/P8_45_c.npy",
            "P8_99::data/raw/audio/P8_16khz/P8_99.wav::data/processed/features_layer6/P8_16khz/P8_99_c.npy",
            "P3_24::data/raw/audio/P3_16khz/P3_24.wav::data/processed/features_layer6/P3_16khz/P3_24_c.npy",
        ],
        help="Entries formatted as name::wav_path::feature_path",
    )
    return parser.parse_args()


def parse_item(spec: str) -> tuple[str, Path, Path]:
    name, wav_rel, feat_rel = spec.split("::", 2)
    wav_path = (PROJECT_ROOT / wav_rel).resolve()
    feat_path = (PROJECT_ROOT / feat_rel).resolve()
    return name, wav_path, feat_path


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fallback_cfg = load_config(args.config)
    ckpt, cfg = load_checkpoint_config(args.checkpoint, fallback_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    topo = MouthTopology()

    index_lines = [
        "# 0404 Landmark Teacherembed Selected Videos",
        "",
        f"Checkpoint: `{args.checkpoint}`",
        "",
    ]

    for spec in args.items:
        name, wav_path, feat_path = parse_item(spec)
        sample_dir = args.output_dir / name
        sample_dir.mkdir(parents=True, exist_ok=True)

        pred_coords, _ = infer_coords(model, cfg, feat_path, device, noise_marker_path=args.noise_marker_path)
        duration = audio_duration_seconds(wav_path)
        render_coords, render_times, fps = resample_audio_predictions_to_landmarks(
            pred_coords,
            duration=duration,
            video_to_audio_scale=cfg.data.video_to_audio_scale,
        )

        silent_video_path = sample_dir / f"{name}_silent.mp4"
        final_video_path = sample_dir / f"{name}_landmark_with_audio.mp4"
        coords_path = sample_dir / "pred_coords.npy"

        np.save(coords_path, pred_coords)
        render_silent_video(
            render_coords,
            topo,
            silent_video_path,
            fps=fps,
            canvas_size=args.canvas_size,
            frame_times=render_times,
        )
        merge_audio_video(silent_video_path, wav_path, final_video_path)

        print(f"{name}: frames={pred_coords.shape[0]} fps={fps:.3f} video={final_video_path}")
        index_lines.append(f"- `{name}`")
        index_lines.append(f"  video: `{final_video_path}`")
        index_lines.append(f"  coords: `{coords_path}`")

    (args.output_dir / "INDEX.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
