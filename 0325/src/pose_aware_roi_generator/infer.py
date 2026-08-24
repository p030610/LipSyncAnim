from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .dataset import build_roi_map, load_image_tensor, resolve_video_roi_root
from .geometry import neutral_pose_sequence
from .model import PoseAwareRoiGenerator


def load_checkpoint(path: Path, device: torch.device) -> tuple[PoseAwareRoiGenerator, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = PoseAwareRoiGenerator(
        image_size=int(cfg.get("image_size", 192)),
        base_channels=int(cfg.get("base_channels", 64)),
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, cfg


def write_video(path: Path, frames: np.ndarray, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {path}")
    for frame in frames:
        bgr = cv2.cvtColor((np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        writer.write(bgr)
    writer.release()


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
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "medium",
        "-crf",
        "20",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render RGB ROI from reference ROI, geometry81 sequence, and optional pose6 sequence.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-roi", type=Path, default=None)
    parser.add_argument(
        "--reference-sequence-root",
        type=Path,
        default=None,
        help="Optional ROI root containing per-frame references. When set, references are resampled to the output length.",
    )
    parser.add_argument("--reference-video-id", type=str, default=None, help="Video id to load from --reference-sequence-root.")
    parser.add_argument("--geometry-sequence", type=Path, required=True)
    parser.add_argument("--pose-sequence", type=Path, default=None)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def load_reference_sequence(
    root: Path,
    video_id: str,
    image_size: int,
    length: int,
    frame_start: int | None = None,
    frame_end: int | None = None,
) -> tuple[torch.Tensor, dict]:
    search_root = resolve_video_roi_root(root, video_id)
    roi_map = build_roi_map(search_root)
    frame_items = sorted((frame_idx, path) for (vid, frame_idx), path in roi_map.items() if vid == video_id)
    if frame_start is not None:
        frame_items = [item for item in frame_items if item[0] >= frame_start]
    if frame_end is not None:
        frame_items = [item for item in frame_items if item[0] <= frame_end]
    if not frame_items:
        raise RuntimeError(f"No ROI reference frames found for video_id={video_id} under {root}")
    indices = np.rint(np.linspace(0, len(frame_items) - 1, length)).astype(np.int64)
    tensors = [load_image_tensor(frame_items[int(idx)][1], image_size) for idx in indices]
    summary = {
        "reference_mode": "sequence_resampled",
        "reference_sequence_root": str(root),
        "reference_search_root": str(search_root),
        "reference_video_id": video_id,
        "reference_source_frames": len(frame_items),
        "reference_output_frames": int(length),
        "reference_frame_start": int(frame_items[0][0]),
        "reference_frame_end": int(frame_items[-1][0]),
    }
    return torch.stack(tensors, dim=0), summary


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(args.checkpoint, device)
    image_size = int(cfg.get("image_size", 192))

    geometry = np.load(args.geometry_sequence).astype(np.float32)
    if geometry.ndim == 1:
        geometry = geometry[None, :]
    if geometry.shape[-1] != 81:
        raise ValueError(f"Expected geometry sequence shape (T, 81), got {geometry.shape}")

    if args.pose_sequence is not None:
        pose = np.load(args.pose_sequence).astype(np.float32)
        if pose.ndim == 1:
            pose = pose[None, :]
        if pose.shape[-1] < 6:
            raise ValueError(f"Expected pose sequence shape (T, 6), got {pose.shape}")
        pose = pose[:, :6]
    else:
        pose = neutral_pose_sequence(len(geometry))

    length = min(len(geometry), len(pose))
    geometry = geometry[:length]
    pose = pose[:length]

    reference_sequence: torch.Tensor | None = None
    reference_summary: dict[str, object]
    if args.reference_sequence_root is not None:
        if not args.reference_video_id:
            raise ValueError("--reference-video-id is required when --reference-sequence-root is set")
        reference_sequence, reference_summary = load_reference_sequence(
            args.reference_sequence_root,
            args.reference_video_id,
            image_size,
            length,
        )
    elif args.reference_roi is not None:
        reference = load_image_tensor(args.reference_roi, image_size).unsqueeze(0).to(device)
        reference_summary = {"reference_mode": "single", "reference_roi": str(args.reference_roi)}
    else:
        raise ValueError("Provide either --reference-roi or --reference-sequence-root/--reference-video-id")

    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(range(0, length, args.batch_size), desc="render"):
            geom_t = torch.from_numpy(geometry[start : start + args.batch_size]).to(device)
            pose_t = torch.from_numpy(pose[start : start + args.batch_size]).to(device)
            if reference_sequence is None:
                ref_t = reference.expand(len(geom_t), -1, -1, -1)
            else:
                ref_t = reference_sequence[start : start + len(geom_t)].to(device)
            pred = model(ref_t, geom_t, pose_t)["rgb"].detach().cpu().clamp(0, 1)
            outputs.append(pred.permute(0, 2, 3, 1).numpy())

    frames = np.concatenate(outputs, axis=0)
    np.save(args.out_dir / "pred_roi_rgb.npy", frames.astype(np.float32))
    Image.fromarray((frames[0] * 255).astype(np.uint8)).save(args.out_dir / "preview_first_frame.jpg")

    silent_video = args.out_dir / "pred_roi_silent.mp4"
    write_video(silent_video, frames, args.fps)
    result = {"frames": int(len(frames)), "silent_video": str(silent_video), "checkpoint": str(args.checkpoint)}
    result.update(reference_summary)
    if args.wav_path is not None:
        audio_video = args.out_dir / "pred_roi_with_audio.mp4"
        if mux_audio(silent_video, args.wav_path, audio_video):
            result["audio_video"] = str(audio_video)
    (args.out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
