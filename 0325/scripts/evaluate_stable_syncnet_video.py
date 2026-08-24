from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_0325 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_0325 / "src"))

from pose_aware_roi_generator.dataset import _latentsync_melspectrogram
from pose_aware_roi_generator.stable_syncnet_loss import StableSyncNetLoss


def parse_video(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--video must use LABEL=PATH")
    label, path = value.split("=", 1)
    return label.strip(), Path(path)


def read_video(path: Path) -> tuple[torch.Tensor, float]:
    capture = cv2.VideoCapture(str(path))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 29.97)
    frames: list[torch.Tensor] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        frames.append(torch.from_numpy(rgb).permute(2, 0, 1))
    capture.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    return torch.stack(frames), fps


def main() -> None:
    parser = argparse.ArgumentParser(description="Score generated full-face videos against an external audio track.")
    parser.add_argument("--video", action="append", type=parse_video, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_0325 / "checkpoints" / "latentsync" / "stable_syncnet.pt",
    )
    parser.add_argument("--clip-stride", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    mel = _latentsync_melspectrogram(args.audio)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    syncnet = StableSyncNetLoss(
        checkpoint_path=args.checkpoint,
        device=device,
        dtype=torch.float16,
        gradient_checkpointing=False,
    ).eval()
    results: dict[str, object] = {}
    with torch.no_grad():
        for label, video_path in args.video:
            frames, fps = read_video(video_path)
            frame_offsets = [
                int(round(frame_index * fps / 25.0))
                for frame_index in range(StableSyncNetLoss.num_frames)
            ]
            similarities: list[float] = []
            for start in range(0, len(frames), max(1, args.clip_stride)):
                indices = [start + offset for offset in frame_offsets]
                if indices[-1] >= len(frames):
                    break
                mel_start = int(80.0 * start / fps)
                mel_window = mel[:, mel_start : mel_start + 52]
                if mel_window.shape[-1] != 52:
                    break
                clip = frames[indices].unsqueeze(0).to(device)
                audio = mel_window.unsqueeze(0).unsqueeze(0).to(device)
                _, similarity = syncnet(clip, audio)
                similarities.append(float(similarity))
            results[label] = {
                "video": str(video_path),
                "frames": len(frames),
                "fps": fps,
                "sync_clips": len(similarities),
                "stable_syncnet_similarity": float(np.mean(similarities)),
                "stable_syncnet_std": float(np.std(similarities)),
                "per_clip": similarities,
            }

    payload = {
        "audio": str(args.audio),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
