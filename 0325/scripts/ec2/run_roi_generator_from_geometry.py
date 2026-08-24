from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


DEFAULT_CKPT_NAME = "landmark_ref_to_rgb_roi_v2_temporal_frontalized_v19_params_holdoutP556_rand100_v1"


def parse_args() -> argparse.Namespace:
    home = Path.home()
    repo_root = Path(os.environ.get("LIPSYNC_REPO_DIR", home / "LipSyncAnim"))
    data_root = Path(os.environ.get("LIPSYNC_DATA_ROOT", home / "data/lipsync/processed"))
    ckpt = Path(
        os.environ.get(
            "LIPSYNC_ROI_CHECKPOINT",
            repo_root / "checkpoints" / DEFAULT_CKPT_NAME / "checkpoint_best.pth",
        )
    )
    parser = argparse.ArgumentParser(description="Generate ROI video from a geometry81 sequence using the legacy ROI generator.")
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--geometry-sequence", type=Path, required=True, help="Numpy array shaped [T, 81] or [T, >=81].")
    parser.add_argument("--video-id", type=str, required=True, help="Used to pick a reference ROI if --reference-roi-path is not set.")
    parser.add_argument("--roi-root", type=Path, default=Path(os.environ.get("LIPSYNC_ROI_ROOT", data_root / "Image")))
    parser.add_argument("--checkpoint", type=Path, default=ckpt)
    parser.add_argument("--reference-roi-path", type=Path, default=None)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/roi_generator"))
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--fps", type=float, default=29.97)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if str(args.repo_root) not in sys.path:
        sys.path.insert(0, str(args.repo_root))

    from multimodal_embedding.infer_audio_landmark_ref_to_rgb_roi import (
        encode_reference_roi,
        load_roi_model,
        reconstruct_from_geometry_sequence,
    )
    from multimodal_embedding.infer_audio_to_rgb_roi import (
        list_gt_roi_frames,
        mux_audio_to_mp4,
        resolve_ffmpeg_path,
        tensor_to_bgr_frame,
        write_video,
    )

    out_dir = args.out_dir if args.out_dir.is_absolute() else args.repo_root / "0325" / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    geometry = np.load(args.geometry_sequence).astype(np.float32)
    if geometry.ndim != 2 or geometry.shape[1] < 81:
        raise ValueError(f"Expected geometry sequence [T, >=81], got {geometry.shape}")
    geometry = geometry[:, :81].astype(np.float32)

    reference_roi_path = args.reference_roi_path
    if reference_roi_path is None:
        frames = list_gt_roi_frames(args.roi_root, args.video_id)
        if not frames:
            raise FileNotFoundError(f"No reference ROI frames for {args.video_id} under {args.roi_root}")
        reference_roi_path = frames[len(frames) // 2][1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vis_model, fuser, geometry_mean, geometry_std, pose_mean, pose_std, pose_dim = load_roi_model(args.checkpoint, device)
    if pose_dim != 0:
        raise NotImplementedError(f"Expected pose_dim=0 checkpoint, got pose_dim={pose_dim}")

    image_size = int(getattr(vis_model, "output_size", args.image_size))
    z_ref = encode_reference_roi(reference_roi_path, vis_model, image_size, device)
    pred = reconstruct_from_geometry_sequence(
        geometry_seq_raw=geometry,
        pose_seq_raw=None,
        z_ref=z_ref,
        vis_model=vis_model,
        fuser=fuser,
        batch_size=args.batch_size,
        device=device,
        geometry_mean=geometry_mean,
        geometry_std=geometry_std,
        pose_mean=pose_mean,
        pose_std=pose_std,
    )

    pred_npy = out_dir / f"{args.video_id}_pred_roi.npy"
    silent_mp4 = out_dir / f"{args.video_id}_pred_roi_silent.mp4"
    with_audio_mp4 = out_dir / f"{args.video_id}_pred_roi_with_audio.mp4"
    np.save(pred_npy, pred.numpy().astype(np.float32))

    frames_bgr = [tensor_to_bgr_frame(frame) for frame in pred]
    written_video = write_video(frames_bgr, silent_mp4, args.fps)
    muxed = None
    if args.wav_path is not None:
        ffmpeg = resolve_ffmpeg_path(None)
        if ffmpeg is None:
            raise RuntimeError("ffmpeg not found; install ffmpeg or omit --wav-path.")
        mux_audio_to_mp4(ffmpeg, written_video, args.wav_path, with_audio_mp4)
        muxed = with_audio_mp4

    summary = {
        "geometry_sequence": str(args.geometry_sequence),
        "video_id": args.video_id,
        "checkpoint": str(args.checkpoint),
        "reference_roi_path": str(reference_roi_path),
        "image_size": int(image_size),
        "pred_npy": str(pred_npy),
        "silent_mp4": str(written_video),
        "with_audio_mp4": None if muxed is None else str(muxed),
        "frames": int(len(pred)),
        "fps": float(args.fps),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
