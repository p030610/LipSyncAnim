from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from pose_aware_roi_generator.audio_conditioning import (
    AudioWindowSpec,
    parse_audio_contexts,
)
from pose_aware_roi_generator.dataset_v8_audio import AudioConditionedRoiDataset
from pose_aware_roi_generator.infer_v8_audio_film import load_checkpoint


def identity_for_clip(clip_id: str) -> str:
    return clip_id.rsplit("_", 1)[0]


def save_rgb(path: Path, tensor: torch.Tensor) -> None:
    image = np.uint8(
        np.clip(tensor.detach().cpu().permute(1, 2, 0).numpy(), 0.0, 1.0)
        * 255.0
        + 0.5
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(path),
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 96],
    )


def save_alpha(path: Path, tensor: torch.Tensor) -> None:
    image = np.uint8(
        np.clip(tensor.detach().cpu().squeeze().numpy(), 0.0, 1.0)
        * 255.0
        + 0.5
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def balanced_positions(
    dataset: AudioConditionedRoiDataset,
    count: int,
    seed: int,
) -> list[int]:
    """Balance a pilot over mouth opening and teeth visibility bins."""
    rng = np.random.default_rng(seed)
    candidate_count = min(len(dataset), max(count * 8, count))
    positions = rng.choice(len(dataset), candidate_count, replace=False)
    rows: list[tuple[int, float, float]] = []
    for position in tqdm(positions, desc="scan_geometry_bins"):
        target_index = dataset.indices[int(position)]
        geometry = dataset._geometry(target_index)  # immutable compact cache
        points = geometry[:80].reshape(40, 2)
        opening = float(np.percentile(points[:, 1], 90) - np.percentile(points[:, 1], 10))
        rows.append((int(position), opening, float(geometry[80])))
    openings = np.asarray([row[1] for row in rows], dtype=np.float32)
    opening_edges = np.quantile(openings, [0.25, 0.50, 0.75])
    bins: dict[tuple[int, int], list[int]] = {}
    for position, opening, teeth in rows:
        opening_bin = int(np.searchsorted(opening_edges, opening, side="right"))
        teeth_bin = int(np.searchsorted([0.05, 0.35, 0.70], teeth, side="right"))
        bins.setdefault((opening_bin, teeth_bin), []).append(position)
    for values in bins.values():
        rng.shuffle(values)
    selected: list[int] = []
    active = sorted(bins)
    while active and len(selected) < count:
        next_active: list[tuple[int, int]] = []
        for key in active:
            values = bins[key]
            if values and len(selected) < count:
                selected.append(values.pop())
            if values:
                next_active.append(key)
        active = next_active
    return selected


def build_dataset(
    args: argparse.Namespace,
    v8_config: dict,
) -> AudioConditionedRoiDataset:
    contexts = parse_audio_contexts(v8_config.get("audio_contexts", "1,2,3"))
    return AudioConditionedRoiDataset(
        roi_root=args.probe_root / "processed" / "Image",
        geometry_root=args.probe_root / "processed" / "frontalized2d_geometry81_v2",
        pose_root=args.probe_root / "processed" / "pose",
        audio_feature_root=args.probe_root / "processed" / "features_layer6",
        split_path=args.probe_root / "splits" / "hdtf_identity_split_v1.json",
        split_name=args.split,
        mouth_projection_root=(
            args.probe_root / "processed" / "roi_metadata_frontal2d_v2"
        ),
        image_size=192,
        audio_spec=AudioWindowSpec(
            video_to_audio_scale=float(
                v8_config.get("video_to_audio_scale", 2.0)
            ),
            contexts=contexts,
            speed_aware=bool(v8_config.get("audio_speed_aware", True)),
            speed_sensitivity=float(
                v8_config.get("audio_speed_sensitivity", 1.0)
            ),
            speed_min_scale=float(
                v8_config.get("audio_speed_min_scale", 0.5)
            ),
            speed_max_scale=float(
                v8_config.get("audio_speed_max_scale", 1.75)
            ),
            speed_smoothing_radius=int(
                v8_config.get("audio_speed_smoothing_radius", 3)
            ),
        ),
        source_swap_probability=1.0,
        min_source_frame_gap=12,
        source_candidate_count=24,
        pose_candidate_fraction=0.5,
        reference_count=5,
        require_mouth_projection=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cache balanced HDTF V8 raw ROIs for conditional GFPGAN training."
    )
    parser.add_argument("--probe-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData"))
    parser.add_argument("--hdtf-root", type=Path, default=Path(r"D:\LipSyncAnim_HDTF"))
    parser.add_argument("--v8-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / f"manifest_{args.split}.jsonl"
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(f"Manifest exists; pass --overwrite: {manifest_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_checkpoint(args.v8_checkpoint, device)
    dataset = build_dataset(args, config)
    positions = balanced_positions(dataset, min(args.samples, len(dataset)), args.seed)
    loader = DataLoader(
        Subset(dataset, positions),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    rows: list[dict[str, object]] = []
    box_cache: dict[str, np.ndarray] = {}
    output_index = 0
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"render_v8_{args.split}"):
            out = model(
                batch["source"].to(device, non_blocking=True),
                batch["reference"].to(device, non_blocking=True),
                batch["geometry"].to(device, non_blocking=True),
                batch["pose"].to(device, non_blocking=True),
                batch["audio_window"].to(device, non_blocking=True),
                mouth_projection63=batch["mouth_projection63"].to(
                    device, non_blocking=True
                ),
            )
            for local_index in range(len(batch["video_id"])):
                clip_id = str(batch["video_id"][local_index])
                frame_idx = int(batch["frame_idx"][local_index])
                stem = f"{clip_id}_f{frame_idx:06d}"
                raw_path = args.out_dir / "raw_roi" / args.split / f"{stem}.jpg"
                alpha_path = args.out_dir / "raw_alpha" / args.split / f"{stem}.png"
                save_rgb(raw_path, out["rgb"][local_index])
                save_alpha(alpha_path, out["replace_alpha"][local_index])

                identity = identity_for_clip(clip_id)
                legacy_meta = (
                    args.hdtf_root
                    / "processed"
                    / "roi_metadata"
                    / f"{identity}_roi"
                    / clip_id
                )
                boxes = box_cache.get(clip_id)
                if boxes is None:
                    boxes = np.load(legacy_meta / "lip_rois.npy", mmap_mode="r")
                    box_cache[clip_id] = boxes
                face_path = (
                    args.hdtf_root
                    / "processed"
                    / "facial"
                    / clip_id
                    / f"{stem}.jpg"
                )
                if not face_path.exists():
                    raise FileNotFoundError(face_path)
                geometry_path = (
                    args.probe_root
                    / "processed"
                    / "frontalized2d_geometry81_v2"
                    / clip_id
                    / f"{stem}_mask.npy"
                )
                pose_path = (
                    args.probe_root
                    / "processed"
                    / "pose"
                    / clip_id
                    / f"{stem}_mask.npy"
                )
                rows.append(
                    {
                        "sample_id": f"{args.split}_{output_index:07d}",
                        "video_id": clip_id,
                        "frame_idx": frame_idx,
                        "target_face": str(face_path.resolve()),
                        "raw_roi": str(raw_path.resolve()),
                        "raw_alpha": str(alpha_path.resolve()),
                        "roi_box": [int(value) for value in boxes[frame_idx]],
                        "geometry81": str(geometry_path.resolve()),
                        "pose6": str(pose_path.resolve()),
                        "projection63": str(
                            Path(batch["mouth_projection_path"][local_index]).resolve()
                        ),
                        "audio_features": str(
                            Path(batch["audio_feature_path"][local_index]).resolve()
                        ),
                        "target_roi": str(batch["target_path"][local_index]),
                        "source_roi": str(batch["source_path"][local_index]),
                        "v8_checkpoint": str(args.v8_checkpoint.resolve()),
                    }
                )
                output_index += 1

    manifest_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    summary = {
        "split": args.split,
        "samples": len(rows),
        "manifest": str(manifest_path.resolve()),
        "v8_checkpoint": str(args.v8_checkpoint.resolve()),
        "v8_epoch": int(torch.load(args.v8_checkpoint, map_location="cpu", weights_only=False).get("epoch", -1)),
        "v8_reference_count": int(config.get("reference_count", 1)),
        "audio_speed_aware": bool(config.get("audio_speed_aware", True)),
        "audio_contexts": str(config.get("audio_contexts", "1,2,3")),
        "sampling": "round-robin opening quartile x teeth-score bin",
    }
    (args.out_dir / f"summary_{args.split}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
