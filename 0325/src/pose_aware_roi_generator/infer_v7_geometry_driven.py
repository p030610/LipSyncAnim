from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .dataset import load_image_tensor
from .geometry import load_geometry81, load_pose6, neutral_pose_sequence
from .infer import load_reference_sequence, mux_audio, write_video
from .model_v7_geometry_driven import GeometryDrivenDINetGenerator


def load_checkpoint(path: Path, device: torch.device) -> tuple[GeometryDrivenDINetGenerator, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = payload.get("config", {})
    model = GeometryDrivenDINetGenerator(
        image_size=int(cfg.get("image_size", 192)),
        base_channels=int(cfg.get("base_channels", 48)),
        hole_width_ratio=float(cfg.get("hole_width_ratio", 0.72)),
        hole_height_ratio=float(cfg.get("hole_height_ratio", 0.66)),
        hole_center_y_ratio=float(cfg.get("hole_center_y_ratio", 0.52)),
        feather_radius=int(cfg.get("feather_radius", 5)),
        geometry_sigma=float(cfg.get("geometry_sigma", 2.4)),
        geometry_scale=float(cfg.get("geometry_scale", 0.92)),
        spatial_gain_init=float(cfg.get("spatial_gain_init", 0.15)),
        warp_sigma=float(cfg.get("warp_sigma", 14.0)),
        refiner_channels=int(cfg.get("refiner_channels", 32)),
        refiner_residual_scale=float(cfg.get("refiner_residual_scale", 0.25)),
        minimum_warp_mix=float(cfg.get("minimum_warp_mix", 0.25)),
        strict_semantic_layers=bool(cfg.get("strict_semantic_layers", False)),
        direct_inner_layer=bool(cfg.get("direct_inner_layer", False)),
        warp_mode=str(cfg.get("warp_mode", "dense")),
        tps_regularization=float(cfg.get("tps_regularization", 1e-4)),
        isolate_lip_appearance=bool(cfg.get("isolate_lip_appearance", False)),
    ).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval(), cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render geometry-driven raw ROIs with V7.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-roi", type=Path, default=None)
    parser.add_argument("--source-sequence-root", type=Path, default=None)
    parser.add_argument("--source-video-id", default=None)
    parser.add_argument("--source-frame-start", type=int, default=None)
    parser.add_argument("--source-frame-end", type=int, default=None)
    parser.add_argument("--reference-roi", type=Path, required=True)
    parser.add_argument("--reference-geometry", type=Path, required=True)
    parser.add_argument("--reference-pose", type=Path, default=None)
    parser.add_argument("--geometry-sequence", type=Path, required=True)
    parser.add_argument("--pose-sequence", type=Path, default=None)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-diagnostics", action="store_true")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _as_video(values: np.ndarray) -> np.ndarray:
    return np.repeat(values, 3, axis=-1) if values.shape[-1] == 1 else values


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
    pose = neutral_pose_sequence(len(geometry)) if args.pose_sequence is None else np.load(args.pose_sequence).astype(np.float32)
    pose = pose[None] if pose.ndim == 1 else pose
    if pose.shape[-1] < 6:
        raise ValueError(f"Expected pose sequence shape (T, 6), got {pose.shape}")
    pose = pose[:, :6]
    length = min(len(geometry), len(pose))
    if args.max_frames > 0:
        length = min(length, args.max_frames)
    geometry, pose = geometry[:length], pose[:length]

    if args.source_sequence_root is not None:
        if not args.source_video_id:
            raise ValueError("--source-video-id is required with --source-sequence-root")
        source_sequence, loaded_summary = load_reference_sequence(
            args.source_sequence_root, args.source_video_id, image_size, length,
            frame_start=args.source_frame_start, frame_end=args.source_frame_end,
        )
        source_summary = {key.replace("reference_", "source_", 1): value for key, value in loaded_summary.items()}
        source_single = None
    elif args.source_roi is not None:
        source_single = load_image_tensor(args.source_roi, image_size).unsqueeze(0).to(device)
        source_sequence = None
        source_summary = {"source_mode": "single", "source_roi": str(args.source_roi)}
    else:
        raise ValueError("Provide --source-roi or --source-sequence-root/--source-video-id")

    reference = load_image_tensor(args.reference_roi, image_size).unsqueeze(0).to(device)
    reference_geometry = torch.from_numpy(load_geometry81(args.reference_geometry)).unsqueeze(0).to(device)
    reference_pose_np = (
        load_pose6(args.reference_pose) if args.reference_pose is not None else neutral_pose_sequence(1)[0]
    )
    reference_pose = torch.from_numpy(reference_pose_np.astype(np.float32)).unsqueeze(0).to(device)

    groups: dict[str, list[np.ndarray]] = {"pred_roi_rgb": []}
    diagnostic_names = (
        "masked_source", "warped_reference_rgb", "sanitized_warped_reference_rgb",
        "lip_appearance_reference_rgb",
        "warped_reference_lip_band", "warp_confidence", "geometry_lip_mask",
        "geometry_inner_mouth_mask", "geometry_lip_band", "v6_synthesis_rgb",
        "skin_layer_rgb", "lip_layer_rgb", "inner_layer_rgb", "synthesis_rgb",
    )
    if args.save_diagnostics:
        groups.update({name: [] for name in diagnostic_names})

    amp_context = (
        (lambda: torch.autocast(device_type="cuda", dtype=torch.float16))
        if args.amp and device.type == "cuda" else nullcontext
    )
    with torch.inference_mode():
        for start in tqdm(range(0, length, args.batch_size), desc="render_v7_geometry_driven"):
            end = min(length, start + args.batch_size)
            count = end - start
            source_t = source_single.expand(count, -1, -1, -1) if source_sequence is None else source_sequence[start:end].to(device)
            with amp_context():
                out = model(
                    source_t,
                    reference.expand(count, -1, -1, -1),
                    torch.from_numpy(geometry[start:end]).to(device),
                    torch.from_numpy(pose[start:end]).to(device),
                    reference_geometry.expand(count, -1),
                    reference_pose.expand(count, -1),
                )
            groups["pred_roi_rgb"].append(out["rgb"].float().cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy())
            if args.save_diagnostics:
                for name in diagnostic_names:
                    groups[name].append(out[name].float().cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy())

    arrays = {name: np.concatenate(values, axis=0).astype(np.float32) for name, values in groups.items()}
    frames = arrays.pop("pred_roi_rgb")
    np.save(args.out_dir / "pred_roi_rgb.npy", frames)
    Image.fromarray(np.uint8(frames[0] * 255)).save(args.out_dir / "preview_first_frame.jpg")
    silent_video = args.out_dir / "pred_roi_silent.mp4"
    write_video(silent_video, frames, args.fps)
    for name, values in arrays.items():
        np.save(args.out_dir / f"{name}.npy", values)
        write_video(args.out_dir / f"{name}_silent.mp4", _as_video(values), args.fps)

    result = {
        "stage": "pose_aware_roi_generator_v7_geometry_driven",
        "frames": len(frames), "device": str(device), "checkpoint": str(args.checkpoint),
        "reference_roi": str(args.reference_roi), "reference_geometry": str(args.reference_geometry),
        "reference_pose": str(args.reference_pose) if args.reference_pose else None,
        "geometry_sequence": str(args.geometry_sequence),
        "pose_sequence": str(args.pose_sequence) if args.pose_sequence else None,
        "silent_video": str(silent_video), **source_summary,
    }
    if args.wav_path is not None:
        audio_video = args.out_dir / "pred_roi_with_audio.mp4"
        if mux_audio(silent_video, args.wav_path, audio_video):
            result["audio_video"] = str(audio_video)
    (args.out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
