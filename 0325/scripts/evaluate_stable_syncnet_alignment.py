from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_0325 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_0325 / "src"))

from pose_aware_roi_generator.dataset import PoseAwareRoiClipDataset
from pose_aware_roi_generator.stable_syncnet_loss import StableSyncNetLoss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure Stable SyncNet similarity versus AV offsets on an original animation clip."
    )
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
    parser.add_argument("--split-name", default="train")
    parser.add_argument("--face-root", type=Path, default=Path(r"C:\LipSyncAnim\data\processed\facial"))
    parser.add_argument("--roi-metadata-root", type=Path, default=Path(r"C:\LipSyncAnim\data\raw\Image"))
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_EC2_Restore\data\lipsync\raw\audio"),
    )
    parser.add_argument("--mel-cache-dir", type=Path, default=PROJECT_0325 / "runs" / "latentsync_mel_cache")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_0325 / "checkpoints" / "latentsync" / "stable_syncnet.pt",
    )
    parser.add_argument("--source-fps", type=float, default=29.97)
    parser.add_argument("--clip-stride", type=int, default=8)
    parser.add_argument("--max-clips", type=int, default=12)
    parser.add_argument("--offsets", default="-12,-9,-6,-3,0,3,6,9,12")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_0325 / "runs" / "stable_syncnet_calibration" / "P1_1_offset_curve.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    offsets = [int(value.strip()) for value in args.offsets.split(",") if value.strip()]
    dataset = PoseAwareRoiClipDataset(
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
    clip_indices = [
        index for index, clip in enumerate(dataset.clips)
        if clip.video_id.lower() == args.video_id.lower()
    ]
    if not clip_indices:
        raise RuntimeError(f"No valid Stable SyncNet clips found for {args.video_id}")
    if args.max_clips > 0 and len(clip_indices) > args.max_clips:
        positions = np.linspace(0, len(clip_indices) - 1, args.max_clips).round().astype(int)
        clip_indices = [clip_indices[position] for position in positions]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    syncnet = StableSyncNetLoss(
        checkpoint_path=args.checkpoint,
        device=device,
        dtype=torch.float16,
        gradient_checkpointing=False,
    ).eval()
    scores: dict[int, list[float]] = {offset: [] for offset in offsets}
    with torch.no_grad():
        for clip_index in clip_indices:
            sample = dataset[clip_index]
            faces = sample["face"].unsqueeze(0).to(device)
            start_frame = int(sample["clip_start_frame"])
            for offset in offsets:
                shifted_start = start_frame + offset
                if shifted_start < 0:
                    continue
                mel, _ = dataset.crop_mel(args.video_id, shifted_start)
                _, similarity = syncnet(faces, mel.unsqueeze(0).to(device))
                scores[offset].append(float(similarity))

    rows = [
        {
            "offset_source_frames": offset,
            "offset_seconds": offset / args.source_fps,
            "mean_similarity": float(np.mean(values)) if values else None,
            "std_similarity": float(np.std(values)) if values else None,
            "num_clips": len(values),
        }
        for offset, values in scores.items()
    ]
    valid_rows = [row for row in rows if row["mean_similarity"] is not None]
    best_row = max(valid_rows, key=lambda row: row["mean_similarity"])
    zero_row = next((row for row in valid_rows if row["offset_source_frames"] == 0), None)
    nonzero_rows = [row for row in valid_rows if row["offset_source_frames"] != 0]
    next_best = max(nonzero_rows, key=lambda row: row["mean_similarity"]) if nonzero_rows else None
    payload = {
        "video_id": args.video_id,
        "source_fps": args.source_fps,
        "checkpoint": str(args.checkpoint.resolve()),
        "best_offset_source_frames": best_row["offset_source_frames"],
        "best_offset_seconds": best_row["offset_seconds"],
        "zero_offset_similarity": zero_row["mean_similarity"] if zero_row else None,
        "zero_vs_best_nonzero_margin": (
            zero_row["mean_similarity"] - next_best["mean_similarity"]
            if zero_row is not None and next_best is not None
            else None
        ),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(payload, indent=2))
    print(f"json={args.output}")
    print(f"csv={csv_path}")


if __name__ == "__main__":
    main()
