from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine landmark coords with an independent teeth scalar sequence.")
    parser.add_argument("--coords", type=Path, required=True, help="Predicted coords, shaped [T, 40, 2] or [T, 80/81].")
    parser.add_argument("--teeth", type=Path, required=True, help="Predicted teeth scalar, shaped [T], [T, 1], or [T, ...].")
    parser.add_argument("--output", type=Path, required=True, help="Output geometry81 .npy path.")
    parser.add_argument("--wav-path", type=Path, default=None, help="Optional wav path used to compute video-frame count.")
    parser.add_argument("--fps", type=float, default=29.97, help="Output FPS when --wav-path is provided.")
    parser.add_argument("--target-frames", type=int, default=None, help="Optional explicit output frame count.")
    return parser.parse_args()


def audio_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as fp:
        return float(fp.getnframes()) / float(fp.getframerate())


def flatten_coords(coords: np.ndarray) -> np.ndarray:
    if coords.ndim == 3 and coords.shape[1:] == (40, 2):
        return coords.reshape(coords.shape[0], 80).astype(np.float32)
    if coords.ndim == 2 and coords.shape[1] >= 80:
        return coords[:, :80].astype(np.float32)
    raise ValueError(f"Expected coords [T, 40, 2] or [T, >=80], got {coords.shape}")


def flatten_teeth(teeth: np.ndarray) -> np.ndarray:
    if teeth.ndim == 1:
        return teeth.astype(np.float32)
    if teeth.ndim >= 2 and teeth.shape[0] > 0:
        return teeth.reshape(teeth.shape[0], -1)[:, 0].astype(np.float32)
    raise ValueError(f"Expected teeth [T], [T, 1], or [T, ...], got {teeth.shape}")


def resample_sequence(seq: np.ndarray, target_frames: int) -> np.ndarray:
    if target_frames <= 0:
        raise ValueError(f"target_frames must be positive, got {target_frames}")
    if seq.shape[0] == target_frames:
        return seq
    indices = np.rint(np.linspace(0, seq.shape[0] - 1, target_frames)).astype(np.int64)
    indices = np.clip(indices, 0, seq.shape[0] - 1)
    return seq[indices]


def main() -> None:
    args = parse_args()
    coords80 = flatten_coords(np.load(args.coords))
    teeth = flatten_teeth(np.load(args.teeth))

    if coords80.shape[0] != teeth.shape[0]:
        raise ValueError(f"coords and teeth must have same frame count before video resampling: {coords80.shape[0]} vs {teeth.shape[0]}")

    target_frames = args.target_frames
    if target_frames is None and args.wav_path is not None:
        target_frames = max(1, int(round(audio_duration_seconds(args.wav_path) * args.fps)))

    if target_frames is not None:
        coords80 = resample_sequence(coords80, target_frames)
        teeth = resample_sequence(teeth, target_frames)

    geometry81 = np.concatenate([coords80, np.clip(teeth, 0.0, 1.0)[:, None]], axis=1).astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, geometry81)

    print(f"coords={args.coords}")
    print(f"teeth={args.teeth}")
    print(f"output={args.output}")
    print(f"shape={geometry81.shape}")
    print(f"teeth_min={float(geometry81[:, -1].min()):.6f} teeth_max={float(geometry81[:, -1].max()):.6f} teeth_mean={float(geometry81[:, -1].mean()):.6f}")


if __name__ == "__main__":
    main()
