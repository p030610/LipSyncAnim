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
from .model_v5_dinet import GeometryConditionedDINetGenerator


def load_checkpoint(path: Path, device: torch.device) -> tuple[GeometryConditionedDINetGenerator, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = payload.get("config", {})
    model = GeometryConditionedDINetGenerator(
        image_size=int(cfg.get("image_size", 192)),
        base_channels=int(cfg.get("base_channels", 48)),
        hole_width_ratio=float(cfg.get("hole_width_ratio", 0.72)),
        hole_height_ratio=float(cfg.get("hole_height_ratio", 0.66)),
        hole_center_y_ratio=float(cfg.get("hole_center_y_ratio", 0.52)),
        feather_radius=int(cfg.get("feather_radius", 5)),
    ).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval(), cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render raw ROIs with the geometry-conditioned DINet-style V5 model.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-roi", type=Path, default=None)
    parser.add_argument("--source-sequence-root", type=Path, default=None)
    parser.add_argument("--source-video-id", type=str, default=None)
    parser.add_argument("--source-frame-start", type=int, default=None)
    parser.add_argument("--source-frame-end", type=int, default=None)
    parser.add_argument("--reference-roi", type=Path, required=True)
    parser.add_argument("--geometry-sequence", type=Path, required=True)
    parser.add_argument("--pose-sequence", type=Path, default=None)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-diagnostics", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(args.checkpoint, device)
    image_size = int(cfg.get("image_size", 192))
    geometry = np.load(args.geometry_sequence).astype(np.float32)
    geometry = geometry[None] if geometry.ndim == 1 else geometry
    if geometry.shape[-1] != 81:
        raise ValueError(f"Expected geometry sequence shape (T, 81), got {geometry.shape}")
    if args.pose_sequence is None:
        pose = neutral_pose_sequence(len(geometry))
    else:
        pose = np.load(args.pose_sequence).astype(np.float32)
        pose = pose[None] if pose.ndim == 1 else pose
        if pose.shape[-1] < 6:
            raise ValueError(f"Expected pose sequence shape (T, 6), got {pose.shape}")
        pose = pose[:, :6]
    length = min(len(geometry), len(pose))
    geometry, pose = geometry[:length], pose[:length]

    if args.source_sequence_root is not None:
        if not args.source_video_id:
            raise ValueError("--source-video-id is required with --source-sequence-root")
        source_sequence, loaded_summary = load_reference_sequence(
            args.source_sequence_root,
            args.source_video_id,
            image_size,
            length,
            frame_start=args.source_frame_start,
            frame_end=args.source_frame_end,
        )
        source_summary = {
            key.replace("reference_", "source_", 1): value
            for key, value in loaded_summary.items()
        }
        source_single = None
    elif args.source_roi is not None:
        source_single = load_image_tensor(args.source_roi, image_size).unsqueeze(0).to(device)
        source_sequence = None
        source_summary = {"source_mode": "single", "source_roi": str(args.source_roi)}
    else:
        raise ValueError("Provide --source-roi or --source-sequence-root/--source-video-id")
    reference = load_image_tensor(args.reference_roi, image_size).unsqueeze(0).to(device)

    frame_groups: list[np.ndarray] = []
    synthesis_groups: list[np.ndarray] = []
    alpha_groups: list[np.ndarray] = []
    masked_source_groups: list[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(range(0, length, args.batch_size), desc="render_v5_dinet"):
            end = min(length, start + args.batch_size)
            geometry_t = torch.from_numpy(geometry[start:end]).to(device)
            pose_t = torch.from_numpy(pose[start:end]).to(device)
            if source_sequence is None:
                source_t = source_single.expand(end - start, -1, -1, -1)
            else:
                source_t = source_sequence[start:end].to(device)
            reference_t = reference.expand(end - start, -1, -1, -1)
            out = model(source_t, reference_t, geometry_t, pose_t)
            frame_groups.append(out["rgb"].cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy())
            if args.save_diagnostics:
                synthesis_groups.append(out["synthesis_rgb"].cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy())
                alpha_groups.append(out["replace_alpha"].cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy())
                masked_source_groups.append(out["masked_source"].cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy())

    frames = np.concatenate(frame_groups, axis=0).astype(np.float32)
    np.save(args.out_dir / "pred_roi_rgb.npy", frames)
    Image.fromarray(np.uint8(frames[0] * 255)).save(args.out_dir / "preview_first_frame.jpg")
    silent_video = args.out_dir / "pred_roi_silent.mp4"
    write_video(silent_video, frames, args.fps)
    result = {
        "stage": "pose_aware_roi_generator_v5_dinet", "frames": len(frames),
        "checkpoint": str(args.checkpoint), "reference_roi": str(args.reference_roi),
        "silent_video": str(silent_video), **source_summary,
    }
    if args.save_diagnostics:
        diagnostics = {
            "synthesis_rgb": np.concatenate(synthesis_groups, axis=0).astype(np.float32),
            "replace_alpha": np.concatenate(alpha_groups, axis=0).astype(np.float32),
            "masked_source": np.concatenate(masked_source_groups, axis=0).astype(np.float32),
        }
        for name, values in diagnostics.items():
            np.save(args.out_dir / f"{name}.npy", values)
            video_values = np.repeat(values, 3, axis=-1) if values.shape[-1] == 1 else values
            write_video(args.out_dir / f"{name}_silent.mp4", video_values, args.fps)
    if args.wav_path is not None:
        audio_video = args.out_dir / "pred_roi_with_audio.mp4"
        if mux_audio(silent_video, args.wav_path, audio_video):
            result["audio_video"] = str(audio_video)
    (args.out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
