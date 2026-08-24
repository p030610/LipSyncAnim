from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity


PROJECT_0325 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_0325 / "src"))

from pose_aware_roi_generator.dataset import (
    PoseAwareRoiClipDataset,
    build_roi_map,
    load_image_tensor,
)
from pose_aware_roi_generator.losses_v2 import VggPerceptualLoss
from pose_aware_roi_generator.stable_syncnet_loss import (
    StableSyncNetLoss,
    composite_generated_rois,
)


def parse_prediction(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--prediction must use LABEL=PATH")
    label, path = value.split("=", 1)
    return label.strip(), Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare V5 ROI outputs with GT and Stable SyncNet.")
    parser.add_argument("--prediction", action="append", type=parse_prediction, required=True)
    parser.add_argument("--video-id", default="P1_1")
    parser.add_argument("--roi-root", type=Path, default=Path(r"C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image"))
    parser.add_argument(
        "--geometry-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\frontalized_facial81_with_only_trainsets"),
    )
    parser.add_argument("--pose-root", type=Path, default=Path(r"C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\pose"))
    parser.add_argument(
        "--split-path",
        type=Path,
        default=PROJECT_0325 / "runs" / "roi_train_a3_arch_plus_independent_teeth_scalar" / "roi_av_clip_split_v1.json",
    )
    parser.add_argument("--split-name", choices=["train", "val", "test"], default="train")
    parser.add_argument("--face-root", type=Path, default=Path(r"C:\LipSyncAnim\data\processed\facial"))
    parser.add_argument("--roi-metadata-root", type=Path, default=Path(r"C:\LipSyncAnim\data\raw\Image"))
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_EC2_Restore\data\lipsync\raw\audio"),
    )
    parser.add_argument("--mel-cache-dir", type=Path, default=PROJECT_0325 / "runs" / "latentsync_mel_cache")
    parser.add_argument(
        "--syncnet-checkpoint",
        type=Path,
        default=PROJECT_0325 / "checkpoints" / "latentsync" / "stable_syncnet.pt",
    )
    parser.add_argument("--source-fps", type=float, default=29.97)
    parser.add_argument("--clip-stride", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction_arrays = {
        label: np.load(path).astype(np.float32)
        for label, path in args.prediction
    }
    roi_map = build_roi_map(args.roi_root)
    frame_indices = sorted(
        frame_idx for video_id, frame_idx in roi_map
        if video_id.lower() == args.video_id.lower()
    )
    if not frame_indices:
        raise RuntimeError(f"No GT ROI frames found for {args.video_id}")
    frame_count = min(len(frame_indices), *(len(values) for values in prediction_arrays.values()))
    frame_indices = frame_indices[:frame_count]
    gt = torch.stack([
        load_image_tensor(roi_map[(args.video_id, frame_idx)], args.image_size)
        for frame_idx in frame_indices
    ])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vgg = VggPerceptualLoss().to(device).eval()
    metrics: dict[str, dict[str, float]] = {}
    prediction_tensors: dict[str, torch.Tensor] = {}
    for label, values in prediction_arrays.items():
        pred = torch.from_numpy(values[:frame_count]).permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0)
        prediction_tensors[label] = pred
        mse = float((pred - gt).square().mean())
        ssim_values = [
            structural_similarity(
                gt[index].permute(1, 2, 0).numpy(),
                pred[index].permute(1, 2, 0).numpy(),
                channel_axis=2,
                data_range=1.0,
            )
            for index in range(frame_count)
        ]
        vgg_sum = 0.0
        with torch.no_grad():
            for start in range(0, frame_count, args.batch_size):
                end = min(frame_count, start + args.batch_size)
                vgg_sum += float(vgg(pred[start:end].to(device), gt[start:end].to(device))) * (end - start)
        temporal_error = float(
            ((pred[1:] - pred[:-1]) - (gt[1:] - gt[:-1])).abs().mean()
        )
        metrics[label] = {
            "frames": frame_count,
            "psnr_db": -10.0 * float(np.log10(max(mse, 1.0e-12))),
            "ssim": float(np.mean(ssim_values)),
            "vgg_proxy": vgg_sum / frame_count,
            "temporal_delta_l1": temporal_error,
        }

    clip_dataset = PoseAwareRoiClipDataset(
        roi_root=args.roi_root,
        geometry_root=args.geometry_root,
        pose_root=args.pose_root,
        split_path=args.split_path,
        split_name=args.split_name,
        face_root=args.face_root,
        roi_metadata_root=args.roi_metadata_root,
        audio_root=args.audio_root,
        audio_mel_cache_dir=args.mel_cache_dir,
        source_fps=args.source_fps,
        sync_fps=25.0,
        num_frames=16,
        clip_stride=args.clip_stride,
    )
    syncnet = StableSyncNetLoss(
        checkpoint_path=args.syncnet_checkpoint,
        device=device,
        dtype=torch.float16,
        gradient_checkpointing=False,
    ).eval()
    sync_scores = {label: [] for label in prediction_tensors}
    valid_frame_to_position = {frame_idx: position for position, frame_idx in enumerate(frame_indices)}
    with torch.no_grad():
        for clip_index, clip in enumerate(clip_dataset.clips):
            if clip.video_id.lower() != args.video_id.lower():
                continue
            sample = clip_dataset[clip_index]
            positions = [valid_frame_to_position.get(int(frame_idx)) for frame_idx in sample["frame_idx"]]
            if any(position is None for position in positions):
                continue
            faces = sample["face"].unsqueeze(0).to(device)
            boxes = sample["roi_box"].unsqueeze(0)
            mel = sample["mel"].unsqueeze(0).to(device)
            for label, pred in prediction_tensors.items():
                generated = pred[positions].unsqueeze(0).to(device)
                composite = composite_generated_rois(generated, faces, boxes)
                _, similarity = syncnet(composite, mel)
                sync_scores[label].append(float(similarity))

    for label, values in sync_scores.items():
        metrics[label]["stable_syncnet_similarity"] = float(np.mean(values))
        metrics[label]["stable_syncnet_clips"] = len(values)

    payload = {
        "video_id": args.video_id,
        "gt": str(args.roi_root.resolve()),
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
