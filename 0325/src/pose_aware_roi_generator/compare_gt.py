from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .dataset import build_frame_file_map, build_roi_map, load_image_tensor
from .geometry import load_geometry81, load_pose6
from .infer import load_checkpoint as load_v1_checkpoint
from .infer_v2 import load_checkpoint as load_v2_checkpoint
from .infer_v3 import load_checkpoint as load_v3_checkpoint


def psnr(mse: float) -> float:
    if mse <= 1e-12:
        return 99.0
    return float(-10.0 * math.log10(mse))


def load_rgb(path: Path, image_size: int) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def normalize_pose_pairs(pose: np.ndarray) -> np.ndarray:
    pose = pose.astype(np.float32, copy=True)
    for start in (0, 2, 4):
        pair = pose[:, start : start + 2]
        norm = np.linalg.norm(pair, axis=1, keepdims=True)
        pose[:, start : start + 2] = pair / np.maximum(norm, 1e-6)
    return pose


def interpolate_pose_sequence(
    requested_frames: list[int],
    video_id: str,
    pose_map: dict[tuple[str, int], Path],
) -> tuple[np.ndarray, int]:
    available = sorted(frame_idx for vid, frame_idx in pose_map if vid == video_id)
    if not available:
        raise RuntimeError(f"No pose frames available for {video_id}")
    available_pose = np.stack([load_pose6(pose_map[(video_id, frame_idx)]) for frame_idx in available])
    if len(available) == 1:
        pose = np.repeat(available_pose, len(requested_frames), axis=0)
    else:
        pose = np.stack(
            [
                np.interp(requested_frames, available, available_pose[:, dim])
                for dim in range(available_pose.shape[1])
            ],
            axis=1,
        )
    exact = sum(1 for frame_idx in requested_frames if (video_id, frame_idx) in pose_map)
    return normalize_pose_pairs(pose), len(requested_frames) - exact


def gradient_stats(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred_dx = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    pred_dy = pred[:, 1:, :, :] - pred[:, :-1, :, :]
    target_dx = target[:, :, 1:, :] - target[:, :, :-1, :]
    target_dy = target[:, 1:, :, :] - target[:, :-1, :, :]
    pred_grad = float(np.mean(np.abs(pred_dx)) + np.mean(np.abs(pred_dy)))
    target_grad = float(np.mean(np.abs(target_dx)) + np.mean(np.abs(target_dy)))
    grad_l1 = float(np.mean(np.abs(pred_dx - target_dx)) + np.mean(np.abs(pred_dy - target_dy)))
    return {
        "pred_gradient_mean": pred_grad,
        "gt_gradient_mean": target_grad,
        "gradient_ratio_pred_over_gt": pred_grad / max(target_grad, 1e-12),
        "gradient_l1": grad_l1,
    }


def put_label(frame: np.ndarray, label: str) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, label, (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def write_h264_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.mp4")
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {tmp_path}")
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()

    if shutil.which("ffmpeg") is None:
        tmp_path.replace(path)
        return
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(tmp_path),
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
        str(path),
    ]
    subprocess.run(cmd, check=True)
    tmp_path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare pose-aware ROI generator output against GT ROI frames.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-version", choices=["auto", "v1", "v2", "v3"], default="auto")
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--roi-root", type=Path, default=Path("/home/ubuntu/data/lipsync/processed/Image"))
    parser.add_argument("--geometry-root", type=Path, default=Path("/home/ubuntu/data/lipsync/processed/frontalized_facial81_with_only_trainsets"))
    parser.add_argument("--pose-root", type=Path, default=Path("/home/ubuntu/data/lipsync/processed/pose"))
    parser.add_argument("--reference-roi", type=Path, default=None)
    parser.add_argument(
        "--target-as-reference",
        action="store_true",
        help="Oracle diagnostic mode: use each GT target ROI frame as its own reference frame.",
    )
    parser.add_argument(
        "--interpolate-missing-pose",
        action="store_true",
        help="Keep ROI/geometry frames and linearly interpolate missing GT pose frames.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def load_any_checkpoint(path: Path, device: torch.device, model_version: str):
    if model_version == "v1":
        return load_v1_checkpoint(path, device)
    if model_version == "v2":
        return load_v2_checkpoint(path, device)
    if model_version == "v3":
        return load_v3_checkpoint(path, device)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("stage") == "pose_aware_roi_generator_v3_gan_texture":
        return load_v3_checkpoint(path, device)
    if ckpt.get("stage") == "pose_aware_roi_generator_v2":
        return load_v2_checkpoint(path, device)
    return load_v1_checkpoint(path, device)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_any_checkpoint(args.checkpoint, device, args.model_version)
    image_size = int(cfg.get("image_size", 192))

    roi_map = build_roi_map(args.roi_root)
    geometry_map = build_frame_file_map(args.geometry_root)
    pose_map = build_frame_file_map(args.pose_root)

    frame_ids = sorted(
        frame_idx
        for (video_id, frame_idx), roi_path in roi_map.items()
        if video_id == args.video_id
        and (video_id, frame_idx) in geometry_map
        and (args.interpolate_missing_pose or (video_id, frame_idx) in pose_map)
    )
    if args.max_frames and args.max_frames > 0:
        frame_ids = frame_ids[: args.max_frames]
    if not frame_ids:
        raise RuntimeError(f"No matched GT ROI/geometry/pose frames for {args.video_id}")

    if args.target_as_reference:
        reference_roi = None
    elif args.reference_roi is None:
        mid = frame_ids[len(frame_ids) // 2]
        reference_roi = roi_map[(args.video_id, mid)]
    else:
        reference_roi = args.reference_roi

    geometries = np.stack([load_geometry81(geometry_map[(args.video_id, frame_idx)]) for frame_idx in frame_ids])
    interpolated_pose_count = 0
    if args.interpolate_missing_pose:
        poses, interpolated_pose_count = interpolate_pose_sequence(frame_ids, args.video_id, pose_map)
    else:
        poses = np.stack([load_pose6(pose_map[(args.video_id, frame_idx)]) for frame_idx in frame_ids])
    targets = np.stack([load_rgb(roi_map[(args.video_id, frame_idx)], image_size) for frame_idx in frame_ids])

    reference = None if reference_roi is None else load_image_tensor(reference_roi, image_size).unsqueeze(0).to(device)
    preds: list[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(frame_ids), args.batch_size), desc=f"render {args.video_id}"):
            geom = torch.from_numpy(geometries[start : start + args.batch_size]).to(device)
            pose = torch.from_numpy(poses[start : start + args.batch_size]).to(device)
            if args.target_as_reference:
                ref = torch.from_numpy(targets[start : start + args.batch_size]).permute(0, 3, 1, 2).to(device)
            else:
                ref = reference.expand(len(geom), -1, -1, -1)
            pred = model(ref, geom, pose)["rgb"].detach().cpu().clamp(0.0, 1.0)
            preds.append(pred.permute(0, 2, 3, 1).numpy())
    pred_arr = np.concatenate(preds, axis=0).astype(np.float32)

    diff = np.abs(pred_arr - targets)
    per_frame_rows = []
    comparison_frames: list[np.ndarray] = []
    for i, frame_idx in enumerate(frame_ids):
        mse = float(np.mean((pred_arr[i] - targets[i]) ** 2))
        mae = float(np.mean(diff[i]))
        per_frame_rows.append({"frame_idx": frame_idx, "mse": mse, "mae": mae, "psnr": psnr(mse)})

        gt_u8 = (targets[i] * 255).astype(np.uint8)
        pred_u8 = (pred_arr[i] * 255).astype(np.uint8)
        diff_u8 = np.clip(diff[i] * 5.0 * 255.0, 0, 255).astype(np.uint8)
        frame = np.concatenate(
            [
                put_label(gt_u8, f"GT ROI f{frame_idx}"),
                put_label(pred_u8, "Pred ROI"),
                put_label(diff_u8, "Abs Diff x5"),
            ],
            axis=1,
        )
        comparison_frames.append(frame)

    mean_mse = float(np.mean([row["mse"] for row in per_frame_rows]))
    mean_mae = float(np.mean([row["mae"] for row in per_frame_rows]))
    summary = {
        "video_id": args.video_id,
        "frames": len(frame_ids),
        "frame_start": int(frame_ids[0]),
        "frame_end": int(frame_ids[-1]),
        "checkpoint": str(args.checkpoint),
        "reference_roi": "target_frame" if args.target_as_reference else str(reference_roi),
        "target_as_reference": bool(args.target_as_reference),
        "interpolate_missing_pose": bool(args.interpolate_missing_pose),
        "interpolated_pose_count": int(interpolated_pose_count),
        "mean_mse": mean_mse,
        "mean_mae": mean_mae,
        "mean_psnr": psnr(mean_mse),
    }
    summary.update(gradient_stats(pred_arr, targets))

    np.save(args.out_dir / f"{args.video_id}_pred_roi.npy", pred_arr)
    np.save(args.out_dir / f"{args.video_id}_gt_roi.npy", targets.astype(np.float32))
    np.save(args.out_dir / f"{args.video_id}_frame_ids.npy", np.asarray(frame_ids, dtype=np.int32))
    (args.out_dir / f"{args.video_id}_summary.json").write_text(json.dumps(summary, indent=2))

    csv_path = args.out_dir / f"{args.video_id}_per_frame_metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_idx", "mse", "mae", "psnr"])
        writer.writeheader()
        writer.writerows(per_frame_rows)

    video_path = args.out_dir / f"{args.video_id}_gt_vs_pred_roi.mp4"
    write_h264_video(video_path, comparison_frames, args.fps)
    summary["comparison_video"] = str(video_path)
    summary["per_frame_metrics_csv"] = str(csv_path)
    (args.out_dir / f"{args.video_id}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
