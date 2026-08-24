from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .dataset import load_image_tensor
from .geometry import neutral_pose_sequence
from .infer import load_reference_sequence, mux_audio, write_video
from .model_v3 import PoseAwareRoiGeneratorV3


def load_checkpoint(path: Path, device: torch.device) -> tuple[PoseAwareRoiGeneratorV3, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = PoseAwareRoiGeneratorV3(
        image_size=int(cfg.get("image_size", 192)),
        base_channels=int(cfg.get("base_channels", 64)),
        detail_channels=int(cfg.get("detail_channels", 64)),
        detail_blocks=int(cfg.get("detail_blocks", 6)),
        residual_scale=float(cfg.get("residual_scale", 0.42)),
        texture_scale=float(cfg.get("texture_scale", 0.16)),
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render RGB ROI with V3 texture-gated PatchGAN-trained pose-aware renderer.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-roi", type=Path, default=None)
    parser.add_argument("--reference-sequence-root", type=Path, default=None)
    parser.add_argument("--reference-video-id", type=str, default=None)
    parser.add_argument("--geometry-sequence", type=Path, required=True)
    parser.add_argument("--pose-sequence", type=Path, default=None)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-coarse", action="store_true")
    return parser.parse_args()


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
    coarse_outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(range(0, length, args.batch_size), desc="render_v3"):
            geom_t = torch.from_numpy(geometry[start : start + args.batch_size]).to(device)
            pose_t = torch.from_numpy(pose[start : start + args.batch_size]).to(device)
            if reference_sequence is None:
                ref_t = reference.expand(len(geom_t), -1, -1, -1)
            else:
                ref_t = reference_sequence[start : start + len(geom_t)].to(device)
            out = model(ref_t, geom_t, pose_t)
            pred = out["rgb"].detach().cpu().clamp(0, 1)
            outputs.append(pred.permute(0, 2, 3, 1).numpy())
            if args.save_coarse:
                coarse = out["coarse_rgb"].detach().cpu().clamp(0, 1)
                coarse_outputs.append(coarse.permute(0, 2, 3, 1).numpy())

    frames = np.concatenate(outputs, axis=0)
    np.save(args.out_dir / "pred_roi_rgb.npy", frames.astype(np.float32))
    Image.fromarray((frames[0] * 255).astype(np.uint8)).save(args.out_dir / "preview_first_frame.jpg")

    if args.save_coarse and coarse_outputs:
        coarse_frames = np.concatenate(coarse_outputs, axis=0)
        np.save(args.out_dir / "coarse_roi_rgb.npy", coarse_frames.astype(np.float32))
        write_video(args.out_dir / "coarse_roi_silent.mp4", coarse_frames, args.fps)

    silent_video = args.out_dir / "pred_roi_silent.mp4"
    write_video(silent_video, frames, args.fps)
    result = {
        "frames": int(len(frames)),
        "silent_video": str(silent_video),
        "checkpoint": str(args.checkpoint),
        "stage": "pose_aware_roi_generator_v3_gan_texture",
    }
    result.update(reference_summary)
    if args.wav_path is not None:
        audio_video = args.out_dir / "pred_roi_with_audio.mp4"
        if mux_audio(silent_video, args.wav_path, audio_video):
            result["audio_video"] = str(audio_video)
    (args.out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
