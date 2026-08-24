from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "0406_face") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "0406_face"))
if str(PROJECT_ROOT / "0408_image_editing") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "0408_image_editing"))

from infer_face_from_roionly import sorted_masked_frames
from multimodal_embedding.fullface_compositor_utils import load_rgb, parse_masked_frame_idx
from poisson_edge_ring_blend import build_direct_paste, poisson_blend
from precompute_training_assets import (
    build_cross_boundary_edge_ring,
    build_roi_lookup,
    extract_precise_hole_mask,
    find_coord_meta,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render full mp4 using Poisson edge-ring blending.")
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--base-video-id", type=str, default="P8_101")
    parser.add_argument("--pred-roi-npy", type=Path, default=None)
    parser.add_argument("--masked-root", type=Path, default=PROJECT_ROOT / "data/processed/masked_landmark")
    parser.add_argument("--mask-coord-root", type=Path, default=PROJECT_ROOT / "mask_coordinates")
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--inward-px", type=int, default=8)
    parser.add_argument("--outward-px", type=int, default=10)
    parser.add_argument("--mode", type=str, default="seamless", choices=["seamless", "mixed"])
    parser.add_argument("--solver-iter", type=int, default=12000)
    parser.add_argument("--atol", type=float, default=1e-8)
    parser.add_argument("--btol", type=float, default=1e-8)
    parser.add_argument("--compare", action="store_true")
    return parser.parse_args()


def mux_audio(silent_mp4: Path, wav_path: Path, out_mp4: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(silent_mp4),
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.pred_roi_npy is None:
        pred_roi_npy = args.result_root / "stage2_roionly" / "stage3_roionly" / f"{args.base_video_id}_roionly" / "pred_roi.npy"
    else:
        pred_roi_npy = args.pred_roi_npy
    roi_seq = np.load(pred_roi_npy).astype(np.uint8)

    summary_path = args.result_root / "summary.json"
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if args.wav_path is None and payload.get("driving_wav"):
            args.wav_path = Path(payload["driving_wav"])
        if payload.get("target_fps"):
            args.fps = float(payload["target_fps"])

    base_frames = sorted_masked_frames(args.masked_root, args.base_video_id)
    if not base_frames:
        raise FileNotFoundError(f"No masked frames found for {args.base_video_id}")
    base_indices = np.arange(len(roi_seq), dtype=np.int64)
    base_indices = np.clip(base_indices, 0, len(base_frames) - 1)

    coord_info = find_coord_meta(args.mask_coord_root, args.base_video_id)
    if coord_info is None:
        raise FileNotFoundError(f"No mask_coordinates entry for {args.base_video_id}")
    meta_path, rois = coord_info
    roi_lookup = build_roi_lookup(meta_path, rois)

    silent_mp4 = args.out_dir / f"{args.base_video_id}_poisson_edge_silent.mp4"
    final_mp4 = args.out_dir / f"{args.base_video_id}_poisson_edge_with_audio.mp4"
    compare_mp4 = args.out_dir / f"{args.base_video_id}_gt_vs_poisson_edge.mp4"
    compare_audio_mp4 = args.out_dir / f"{args.base_video_id}_gt_vs_poisson_edge_with_audio.mp4"
    writer = cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (args.image_size, args.image_size))
    compare_writer = None
    if args.compare:
        compare_writer = cv2.VideoWriter(
            str(compare_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (args.image_size * 2, args.image_size)
        )

    used_frames: list[str] = []
    for i, base_idx in enumerate(tqdm(base_indices.tolist(), desc="poisson-edge-video")):
        masked_path = base_frames[base_idx]
        used_frames.append(masked_path.name)
        frame_key = masked_path.stem[:-5] if masked_path.stem.endswith("_mask") else masked_path.stem
        roi_ids = roi_lookup.get(frame_key, [])
        if not roi_ids:
            continue

        masked_rgb = load_rgb(masked_path)
        original_full = load_rgb(args.masked_root / args.base_video_id / "original" / masked_path.name)
        hole_mask = extract_precise_hole_mask(masked_rgb, rois[roi_ids[0]])
        if not hole_mask.any():
            continue

        ys, xs = np.where(hole_mask)
        cx = float((ys.min() + ys.max() + 1) * 0.5)
        cy = float((xs.min() + xs.max() + 1) * 0.5)
        oh, ow = original_full.shape[:2]
        original = np.asarray(Image.fromarray(original_full).resize((args.image_size, args.image_size), Image.Resampling.BICUBIC))
        cx = int(round(cx * (args.image_size / oh)))
        cy = int(round(cy * (args.image_size / ow)))
        hole_resized = np.asarray(
            Image.fromarray(hole_mask.astype(np.uint8) * 255).resize((args.image_size, args.image_size), Image.Resampling.NEAREST)
        ) > 0
        edge_ring = build_cross_boundary_edge_ring(
            hole_resized, inward_px=int(args.inward_px), outward_px=int(args.outward_px)
        )

        pred_roi = roi_seq[i]
        roi_mask = pred_roi.max(axis=2) > 12
        direct_paste = build_direct_paste(original, pred_roi, roi_mask, cx, cy)
        poisson = poisson_blend(
            source=original,
            target=direct_paste,
            mask=edge_ring,
            mode=str(args.mode),
            solver_iter=int(args.solver_iter),
            atol=float(args.atol),
            btol=float(args.btol),
        )

        writer.write(cv2.cvtColor(poisson, cv2.COLOR_RGB2BGR))
        if compare_writer is not None:
            compare = np.concatenate([original, poisson], axis=1)
            compare_writer.write(cv2.cvtColor(compare, cv2.COLOR_RGB2BGR))

    writer.release()
    if compare_writer is not None:
        compare_writer.release()

    if args.wav_path is not None:
        mux_audio(silent_mp4, args.wav_path, final_mp4)
        if args.compare:
            mux_audio(compare_mp4, args.wav_path, compare_audio_mp4)

    summary = {
        "result_root": str(args.result_root),
        "base_video_id": args.base_video_id,
        "pred_roi_npy": str(pred_roi_npy),
        "frames": int(len(roi_seq)),
        "fps": float(args.fps),
        "wav_path": str(args.wav_path) if args.wav_path is not None else None,
        "inward_px": int(args.inward_px),
        "outward_px": int(args.outward_px),
        "mode": str(args.mode),
        "solver_iter": int(args.solver_iter),
        "silent_mp4": str(silent_mp4),
        "final_mp4": str(final_mp4) if args.wav_path is not None else None,
        "compare_mp4": str(compare_mp4) if args.compare else None,
        "compare_audio_mp4": str(compare_audio_mp4) if (args.compare and args.wav_path is not None) else None,
        "used_base_frames_sample": used_frames[:10],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
