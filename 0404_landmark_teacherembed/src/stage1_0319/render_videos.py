from __future__ import annotations

import argparse
import random
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import Config, load_config
from .infer import build_audio_windows, build_model, load_checkpoint_config, resolve_path, run_dir_from_checkpoint
from .noise_hold import apply_hold_segments_to_sequence, load_noise_hold_segments
from .topology import MouthTopology

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render Stage1 mouth landmark videos with audio.")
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
        "--audio-root",
        type=Path,
        default=Path("data/raw/audio"),
        help="Root directory of raw wav files.",
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=Path("data/processed/features_layer6"),
        help="Root directory of feature npy files.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for rendered mp4 files.")
    parser.add_argument("--num-samples", type=int, default=3, help="Randomly sample this many examples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    parser.add_argument("--canvas-size", type=int, default=512, help="Canvas size for rendered frames.")
    parser.add_argument("--noise-marker-path", type=Path, default=None, help="Optional JSON marker list for low-energy hold.")
    return parser.parse_args()


def collect_candidates(audio_root: Path, feature_root: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for audio_path in sorted(audio_root.rglob("*.wav")):
        speaker_dir = audio_path.parent.name
        feature_path = feature_root / speaker_dir / f"{audio_path.stem}_c.npy"
        if feature_path.exists():
            pairs.append((audio_path, feature_path))
    if not pairs:
        raise RuntimeError(f"No audio-feature pairs found under {audio_root} and {feature_root}")
    return pairs


def infer_coords(
    model: torch.nn.Module,
    cfg: Config,
    feature_path: Path,
    device: torch.device,
    noise_marker_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    audio_seq = np.load(feature_path).astype(np.float32)
    if audio_seq.ndim != 2 or audio_seq.shape[1] != cfg.data.feature_dim:
        raise ValueError(f"Unexpected audio feature shape for {feature_path}: {audio_seq.shape}")
    audio_window_seq = build_audio_windows(audio_seq, context_frames=cfg.data.context_frames)
    audio_window_tensor = torch.from_numpy(audio_window_seq).to(device)
    with torch.no_grad():
        outputs = model(audio_window_tensor)
        pred_coords = outputs["coords"].cpu().numpy().astype(np.float32)
        pred_teeth = outputs["teeth"].cpu().numpy().astype(np.float32)
    if noise_marker_path is not None:
        hold_segments = load_noise_hold_segments(noise_marker_path, feature_path)
        pred_coords = apply_hold_segments_to_sequence(pred_coords, hold_segments)
        pred_teeth = apply_hold_segments_to_sequence(pred_teeth, hold_segments)
    return pred_coords, pred_teeth


def audio_duration_seconds(audio_path: Path) -> float:
    with wave.open(str(audio_path), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
    return float(frames) / float(rate)


def landmark_fps_from_audio(num_audio_frames: int, duration: float, video_to_audio_scale: float) -> float:
    audio_fps = float(num_audio_frames) / max(duration, 1e-6)
    return max(audio_fps / max(video_to_audio_scale, 1e-6), 1.0)


def resample_audio_predictions_to_landmarks(
    pred_coords: np.ndarray,
    duration: float,
    video_to_audio_scale: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    landmark_fps = landmark_fps_from_audio(
        num_audio_frames=pred_coords.shape[0],
        duration=duration,
        video_to_audio_scale=video_to_audio_scale,
    )
    num_landmark_frames = max(1, int(np.floor(duration * landmark_fps + 1e-6)))
    landmark_times = np.arange(num_landmark_frames, dtype=np.float32) / landmark_fps
    audio_indices = np.clip(
        np.round(landmark_times * landmark_fps * video_to_audio_scale).astype(np.int64),
        0,
        pred_coords.shape[0] - 1,
    )
    return pred_coords[audio_indices], landmark_times, landmark_fps


def raw_audio_path_from_feature(feature_path: Path) -> Path | None:
    raw_audio_root = PROJECT_ROOT / "data/raw/audio"
    speaker_dir = feature_path.parent.name
    stem = feature_path.stem[:-2] if feature_path.stem.endswith("_c") else feature_path.stem
    candidate = raw_audio_root / speaker_dir / f"{stem}.wav"
    if candidate.exists():
        return candidate
    return None


def transform_points_to_canvas(pts: np.ndarray, canvas_size: int, margin: int = 48) -> np.ndarray:
    pts = pts.astype(np.float32)
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-6)
    scale = min((canvas_size - 2 * margin) / span[0], (canvas_size - 2 * margin) / span[1])
    centered = pts - (min_xy + max_xy) / 2.0
    transformed = centered * scale
    transformed[:, 0] += canvas_size / 2.0
    transformed[:, 1] += canvas_size / 2.0
    return transformed


def draw_frame_image(
    pts: np.ndarray,
    topo: MouthTopology,
    frame_idx: int,
    total_frames: int,
    canvas_size: int,
    time_sec: float | None = None,
) -> np.ndarray:
    img = np.full((canvas_size, canvas_size, 3), 248, dtype=np.uint8)
    pts_canvas = transform_points_to_canvas(pts, canvas_size=canvas_size)

    def draw_edges(edges: list[tuple[int, int]], color: tuple[int, int, int], thickness: int) -> None:
        for i, j in edges:
            p1 = tuple(np.round(pts_canvas[i]).astype(int))
            p2 = tuple(np.round(pts_canvas[j]).astype(int))
            cv2.line(img, p1, p2, color, thickness, lineType=cv2.LINE_AA)

    draw_edges(topo.outer_loop, (198, 119, 31), 2)
    draw_edges(topo.inner_loop, (44, 160, 44), 2)
    draw_edges(topo.cross_edges, (38, 38, 214), 1)

    for x, y in pts_canvas:
        cv2.circle(img, (int(round(x)), int(round(y))), 3, (18, 18, 18), thickness=-1, lineType=cv2.LINE_AA)

    cv2.putText(
        img,
        f"frame {frame_idx + 1}/{total_frames}",
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (50, 50, 50),
        2,
        cv2.LINE_AA,
    )
    if time_sec is not None:
        cv2.putText(
            img,
            f"t={time_sec:.3f}s",
            (18, canvas_size - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (50, 50, 50),
            2,
            cv2.LINE_AA,
        )
    return img


def render_silent_video(
    pred_coords: np.ndarray,
    topo: MouthTopology,
    silent_video_path: Path,
    fps: float,
    canvas_size: int,
    frame_times: np.ndarray | None = None,
) -> None:
    silent_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(silent_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (canvas_size, canvas_size),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {silent_video_path}")

    try:
        total_frames = pred_coords.shape[0]
        for frame_idx, pts in enumerate(pred_coords):
            time_sec = None if frame_times is None else float(frame_times[frame_idx])
            frame = draw_frame_image(pts, topo, frame_idx, total_frames, canvas_size, time_sec=time_sec)
            writer.write(frame)
    finally:
        writer.release()


def merge_audio_video(silent_video_path: Path, audio_path: Path, output_video_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(silent_video_path),
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(output_video_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def main() -> None:
    args = parse_args()
    ckpt_path = resolve_path(args.checkpoint)
    cfg_path = resolve_path(args.config)
    audio_root = resolve_path(args.audio_root)
    feature_root = resolve_path(args.feature_root)
    output_dir = run_dir_from_checkpoint(ckpt_path) / "render_videos" if args.output_dir is None else (
        args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    fallback_cfg = load_config(cfg_path)
    ckpt, cfg = load_checkpoint_config(ckpt_path, fallback_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    topo = MouthTopology()

    pairs = collect_candidates(audio_root, feature_root)
    rng = random.Random(args.seed)
    selected = rng.sample(pairs, k=min(args.num_samples, len(pairs)))

    print(f"checkpoint={ckpt_path}")
    print(f"audio_root={audio_root}")
    print(f"feature_root={feature_root}")
    print(f"num_candidates={len(pairs)}")
    print(f"selected={len(selected)}")

    for idx, (audio_path, feature_path) in enumerate(selected, start=1):
        pred_coords, _ = infer_coords(model, cfg, feature_path, device, noise_marker_path=args.noise_marker_path)
        duration = audio_duration_seconds(audio_path)
        render_coords, render_times, fps = resample_audio_predictions_to_landmarks(
            pred_coords,
            duration=duration,
            video_to_audio_scale=cfg.data.video_to_audio_scale,
        )

        stem = audio_path.stem
        sample_dir = output_dir / stem
        sample_dir.mkdir(parents=True, exist_ok=True)
        silent_video_path = sample_dir / f"{stem}_silent.mp4"
        final_video_path = sample_dir / f"{stem}_with_audio.mp4"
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
        merge_audio_video(silent_video_path, audio_path, final_video_path)

        print(
            f"[{idx}/{len(selected)}] audio={audio_path.name} "
            f"feature={feature_path.name} audio_frames={pred_coords.shape[0]} "
            f"landmark_frames={render_coords.shape[0]} fps={fps:.3f}"
        )
        print(f"coords_output={coords_path}")
        print(f"video_output={final_video_path}")


if __name__ == "__main__":
    main()
