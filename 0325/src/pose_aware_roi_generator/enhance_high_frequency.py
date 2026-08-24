from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def to_float_rgb(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames)
    if frames.ndim == 3:
        frames = frames[None, ...]
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected frames with shape (T, H, W, 3), got {frames.shape}")
    frames = frames.astype(np.float32)
    if frames.max() > 2.0:
        frames = frames / 255.0
    return np.clip(frames, 0.0, 1.0)


def unsharp_luminance(frame: np.ndarray, amount: float, sigma: float) -> np.ndarray:
    ycrcb = cv2.cvtColor((frame * 255.0).astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)
    y = ycrcb[..., 0] / 255.0
    blur = cv2.GaussianBlur(y, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    boosted_y = np.clip(y + float(amount) * (y - blur), 0.0, 1.0)
    ycrcb[..., 0] = boosted_y * 255.0
    return cv2.cvtColor(np.clip(ycrcb, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB).astype(np.float32) / 255.0


def unsharp_rgb(frame: np.ndarray, amount: float, sigma: float) -> np.ndarray:
    blur = cv2.GaussianBlur(frame, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    return np.clip(frame + float(amount) * (frame - blur), 0.0, 1.0)


def temporal_smooth_residual(residual: np.ndarray, alpha: float) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if alpha <= 0.0 or residual.shape[0] < 3:
        return residual
    smoothed = residual.copy()
    neighbor_avg = 0.5 * (residual[:-2] + residual[2:])
    smoothed[1:-1] = (1.0 - alpha) * residual[1:-1] + alpha * neighbor_avg
    return smoothed


def enhance_frames(
    frames: np.ndarray,
    amount: float,
    sigma: float,
    luminance_only: bool,
    temporal_residual_smoothing: float,
) -> np.ndarray:
    frames = to_float_rgb(frames)
    base = []
    for frame in frames:
        if luminance_only:
            base.append(unsharp_luminance(frame, amount=amount, sigma=sigma))
        else:
            base.append(unsharp_rgb(frame, amount=amount, sigma=sigma))
    boosted = np.stack(base).astype(np.float32)
    if temporal_residual_smoothing > 0:
        residual = temporal_smooth_residual(boosted - frames, temporal_residual_smoothing)
        boosted = np.clip(frames + residual, 0.0, 1.0)
    return boosted


def put_label(frame: np.ndarray, label: str) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, label, (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def write_video(path: Path, frames: np.ndarray, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {path}")
    for frame in frames:
        u8 = (np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
        writer.write(cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
    writer.release()


def encode_h264(input_path: Path, output_path: Path) -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-level:v",
        "4.1",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return True


def mux_audio(video_path: Path, wav_path: Path, out_path: Path) -> bool:
    if not wav_path.exists() or shutil.which("ffmpeg") is None:
        return False
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-i",
        str(wav_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return True


def compute_metrics(pred: np.ndarray, gt: np.ndarray | None) -> dict[str, float]:
    if gt is None:
        return {}
    pred = to_float_rgb(pred)
    gt = to_float_rgb(gt)
    length = min(len(pred), len(gt))
    pred = pred[:length]
    gt = gt[:length]
    mse = float(np.mean((pred - gt) ** 2))
    mae = float(np.mean(np.abs(pred - gt)))
    psnr = 99.0 if mse <= 1e-12 else float(-10.0 * np.log10(mse))
    return {"mse": mse, "mae": mae, "psnr": psnr}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply inference-time high-frequency boosting to generated ROI frames.")
    parser.add_argument("--input-npy", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="roi_hf_boost")
    parser.add_argument("--gt-npy", type=Path, default=None)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--amount", type=float, default=0.45)
    parser.add_argument("--sigma", type=float, default=1.1)
    parser.add_argument("--temporal-residual-smoothing", type=float, default=0.25)
    parser.add_argument("--luminance-only", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    original = to_float_rgb(np.load(args.input_npy))
    boosted = enhance_frames(
        original,
        amount=args.amount,
        sigma=args.sigma,
        luminance_only=args.luminance_only,
        temporal_residual_smoothing=args.temporal_residual_smoothing,
    )
    residual = np.clip(np.abs(boosted - original) * 8.0, 0.0, 1.0)
    compare = np.concatenate(
        [
            np.stack([put_label((f * 255).astype(np.uint8), "Original Pred") for f in original]).astype(np.float32) / 255.0,
            np.stack([put_label((f * 255).astype(np.uint8), "HF Boosted") for f in boosted]).astype(np.float32) / 255.0,
            np.stack([put_label((f * 255).astype(np.uint8), "Boost Residual x8") for f in residual]).astype(np.float32) / 255.0,
        ],
        axis=2,
    )

    boosted_npy = args.out_dir / f"{args.prefix}_boosted.npy"
    preview_png = args.out_dir / f"{args.prefix}_preview_first_frame.png"
    boosted_tmp = args.out_dir / f"{args.prefix}_boosted_tmp.mp4"
    compare_tmp = args.out_dir / f"{args.prefix}_compare_tmp.mp4"
    boosted_mp4 = args.out_dir / f"{args.prefix}_boosted.mp4"
    compare_mp4 = args.out_dir / f"{args.prefix}_compare.mp4"
    boosted_audio_mp4 = args.out_dir / f"{args.prefix}_boosted_with_audio.mp4"

    np.save(boosted_npy, boosted.astype(np.float32))
    Image.fromarray((boosted[0] * 255).astype(np.uint8)).save(preview_png)
    write_video(boosted_tmp, boosted, args.fps)
    write_video(compare_tmp, compare, args.fps)
    encode_h264(boosted_tmp, boosted_mp4)
    encode_h264(compare_tmp, compare_mp4)
    boosted_tmp.unlink(missing_ok=True)
    compare_tmp.unlink(missing_ok=True)

    audio_video = None
    if args.wav_path is not None and mux_audio(boosted_mp4, args.wav_path, boosted_audio_mp4):
        audio_video = str(boosted_audio_mp4)

    gt = to_float_rgb(np.load(args.gt_npy)) if args.gt_npy is not None else None
    summary = {
        "input_npy": str(args.input_npy),
        "boosted_npy": str(boosted_npy),
        "preview_first_frame": str(preview_png),
        "boosted_video": str(boosted_mp4),
        "compare_video": str(compare_mp4),
        "audio_video": audio_video,
        "amount": args.amount,
        "sigma": args.sigma,
        "luminance_only": args.luminance_only,
        "temporal_residual_smoothing": args.temporal_residual_smoothing,
        "original_vs_gt": compute_metrics(original, gt),
        "boosted_vs_gt": compute_metrics(boosted, gt),
    }
    (args.out_dir / f"{args.prefix}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
