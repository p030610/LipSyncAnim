from __future__ import annotations

import argparse
import hashlib
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator.geometry import TEMPORAL_STABILITY_INDICES  # noqa: E402
from lower_face_generator.preprocess import (  # noqa: E402
    StableLowerFaceCrop,
    build_crop_masks,
    track_upper_transition_step,
)
from lower_face_generator_v2 import (  # noqa: E402
    IdentityBalancedSampler,
    IdentityBalancedSequenceSampler,
    Mixed50RendererDataset,
    MixedSequenceRendererDataset,
    deterministic_validation_indices,
    deterministic_validation_sequence_indices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute sampled M7D transition fields.")
    parser.add_argument(
        "--index", type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
    )
    parser.add_argument(
        "--split", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--samples-per-epoch", type=int, default=1000)
    parser.add_argument("--val-samples-per-identity", type=int, default=20)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument("--warmup-frames", type=int, default=96)
    parser.add_argument("--upper-overlap-px", type=int, default=14)
    parser.add_argument("--boundary-tracking-correction", type=float, default=0.05)
    parser.add_argument("--transition-safety-dilate-px", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--upgrade-existing", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=0,
        help="When positive, cache deterministic contiguous sequence schedules.",
    )
    return parser.parse_args()


def condition_frame(dataset: Mixed50RendererDataset, index: int) -> tuple[int, int]:
    selected_clip, frame = dataset.locate(index)
    digest = hashlib.sha256(f"{dataset.seed}:{index}".encode("ascii")).digest()
    frame_count = int(dataset.frame_counts[selected_clip])
    offset = 8 + int.from_bytes(digest[:4], "little") % min(41, max(frame_count - 1, 1))
    direction = -1 if digest[4] & 1 else 1
    value = int(np.clip(frame + direction * offset, 0, frame_count - 1))
    if value == frame and frame_count > 1:
        value = frame - 1 if frame else 1
    return selected_clip, value


def add_index(
    requested: dict[tuple[int, int], set[int]],
    dataset_id: int,
    dataset: Mixed50RendererDataset,
    index: int,
) -> None:
    selected_clip, frame = dataset.locate(index)
    requested[(dataset_id, selected_clip)].add(frame)
    condition_clip, condition = condition_frame(dataset, index)
    requested[(dataset_id, condition_clip)].add(condition)


def intervals(frames: set[int], warmup: int) -> list[tuple[int, int]]:
    result: list[list[int]] = []
    for frame in sorted(frames):
        start = max(0, frame - max(0, int(warmup)))
        if result and start <= result[-1][1] + 1:
            result[-1][1] = max(result[-1][1], frame)
        else:
            result.append([start, frame])
    return [(start, end) for start, end in result]


def initial_transition(
    masks: dict[str, np.ndarray], radius: int
) -> tuple[np.ndarray, np.ndarray]:
    edit = np.uint8(masks["edit"] > 0)
    if radius > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
        edit = cv2.dilate(edit, kernel)
    support = (
        (masks["upper_overlap"] > 0)
        & (edit > 0)
        & ~(masks["nose_exclusion"] > 0)
    )
    alpha = np.uint8(masks["upper_alpha_target"] * support)
    return np.uint8(support) * 255, alpha


def main() -> None:
    args = parse_args()
    datasets = [
        Mixed50RendererDataset(
            args.index, args.split, split, reference_count=5, seed=args.seed + offset,
            # Build from tracked anchor curves. Using tracked_transition_v4
            # here would mark the destination as an already complete cache and
            # intentionally skip the curve metadata this builder requires.
            upper_boundary_mode="tracked_anchor_curved_v3",
            upper_overlap_px=args.upper_overlap_px,
            boundary_tracking_correction=args.boundary_tracking_correction,
            transition_safety_dilate_px=args.transition_safety_dilate_px,
            transition_cache_dir=args.output_dir,
        )
        for offset, split in enumerate(("train", "val"))
    ]
    requested: dict[tuple[int, int], set[int]] = defaultdict(set)
    if args.sequence_length > 0:
        sequences = [
            MixedSequenceRendererDataset(dataset, args.sequence_length)
            for dataset in datasets
        ]
        sampler = IdentityBalancedSequenceSampler(
            sequences[0], args.samples_per_epoch, args.seed
        )
        for epoch in range(1, args.epochs + 1):
            sampler.set_epoch(epoch)
            for sequence_index in sampler:
                selected_clip, start = sequences[0].locate(int(sequence_index))
                condition = sequences[0].condition_start(selected_clip, start)
                for offset in range(args.sequence_length):
                    requested[(0, selected_clip)].add(start + offset)
                    requested[(0, selected_clip)].add(condition + offset)
        for sequence_index in deterministic_validation_sequence_indices(
            sequences[1], args.val_samples_per_identity
        ):
            selected_clip, start = sequences[1].locate(int(sequence_index))
            condition = sequences[1].condition_start(selected_clip, start)
            for offset in range(args.sequence_length):
                requested[(1, selected_clip)].add(start + offset)
                requested[(1, selected_clip)].add(condition + offset)
    else:
        sampler = IdentityBalancedSampler(datasets[0], args.samples_per_epoch, args.seed)
        for epoch in range(1, args.epochs + 1):
            sampler.set_epoch(epoch)
            for index in sampler:
                add_index(requested, 0, datasets[0], int(index))
        for index in deterministic_validation_indices(
            datasets[1], args.val_samples_per_identity
        ):
            add_index(requested, 1, datasets[1], int(index))

    schedules = {
        key: intervals(frames, args.warmup_frames) for key, frames in requested.items()
    }
    total_work = sum(end - start + 1 for values in schedules.values() for start, end in values)
    total_requested = sum(len(values) for values in requested.values())
    if args.dry_run:
        print(
            f"transition_cache_plan clips={len(schedules):,} "
            f"requested={total_requested:,} work_frames={total_work:,} "
            f"warmup={args.warmup_frames}", flush=True,
        )
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.upgrade_existing:
        progress = tqdm(total=total_requested, desc="M7D complete mask cache", unit="frame")
        written = 0
        for (dataset_id, selected_clip), wanted in requested.items():
            dataset = datasets[dataset_id]
            base_clip = dataset.local_clips[selected_clip]
            clip = dataset.base.clips[base_clip]
            metadata = dataset.base._load_metadata(clip.global_index, clip.row)
            crop = metadata["crop"]
            assert isinstance(crop, StableLowerFaceCrop)
            landmarks = np.asarray(metadata["landmarks"])
            def upgrade_frame(frame: int) -> None:
                path = dataset.base.transition_frame_cache_path(clip.row, frame)
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Missing transported transition cache for upgrade: {path}"
                    )
                with np.load(path) as transition:
                    overlap = np.asarray(transition["overlap"], dtype=np.uint8)
                    alpha = np.asarray(transition["alpha"], dtype=np.uint8)
                masks = build_crop_masks(
                    np.asarray(landmarks[frame], dtype=np.float32),
                    crop,
                    upper_boundary_mode="tracked_transition_v4",
                    upper_overlap_px=args.upper_overlap_px,
                    upper_boundary_parameters=np.asarray(
                        metadata["upper_boundary_parameters"][frame], dtype=np.float32
                    ),
                    upper_boundary_curve_xy=np.asarray(
                        metadata["upper_boundary_curve_xy"][frame], dtype=np.float32
                    ),
                )
                active = overlap > 0
                masks["upper_overlap"] = overlap
                masks["upper_alpha_target"] = alpha
                masks["edit"] = np.maximum(masks["edit"], overlap)
                masks["ring"] = np.maximum(masks["ring"], overlap)
                masks["alpha_core"][active] = 0
                np.savez_compressed(path, **masks)
            with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
                completed = pool.map(upgrade_frame, sorted(wanted))
                for _ in completed:
                    written += 1
                    progress.update(1)
                    progress.set_postfix(clip=clip.row["clip_id"])
        progress.close()
        files = list(args.output_dir.rglob("*.npz"))
        size = sum(path.stat().st_size for path in files)
        print(
            f"transition_cache_upgrade_complete requested={total_requested:,} "
            f"written={written:,} files={len(files):,} bytes={size:,} "
            f"path={args.output_dir}", flush=True,
        )
        return
    progress = tqdm(total=total_work, desc="M7D complete transition cache", unit="frame")
    metadata_lock = threading.Lock()

    def process_clip(item: tuple[tuple[int, int], list[tuple[int, int]]]) -> int:
        (dataset_id, selected_clip), clip_intervals = item
        dataset = datasets[dataset_id]
        base_clip = dataset.local_clips[selected_clip]
        clip = dataset.base.clips[base_clip]
        with metadata_lock:
            metadata = dataset.base._load_metadata(clip.global_index, clip.row)
        crop = metadata["crop"]
        assert isinstance(crop, StableLowerFaceCrop)
        landmarks = np.asarray(metadata["landmarks"])
        stable_face = landmarks[:, np.asarray(TEMPORAL_STABILITY_INDICES), :2]
        stable_crop = (
            stable_face @ crop.face_to_crop[:, :2].T + crop.face_to_crop[:, 2]
        ).astype(np.float32)
        wanted = requested[(dataset_id, selected_clip)]
        clip_written = 0
        for start, end in clip_intervals:
            previous_support = None
            previous_alpha = None
            previous_points = None
            for frame in range(start, end + 1):
                masks = build_crop_masks(
                    np.asarray(landmarks[frame], dtype=np.float32),
                    crop,
                    upper_boundary_mode="tracked_transition_v4",
                    upper_overlap_px=args.upper_overlap_px,
                    upper_boundary_parameters=np.asarray(
                        metadata["upper_boundary_parameters"][frame], dtype=np.float32
                    ),
                    upper_boundary_curve_xy=np.asarray(
                        metadata["upper_boundary_curve_xy"][frame], dtype=np.float32
                    ),
                )
                if previous_support is None:
                    support, alpha = initial_transition(
                        masks, args.transition_safety_dilate_px
                    )
                else:
                    support, alpha = track_upper_transition_step(
                        previous_support,
                        previous_alpha.astype(np.float32) / 255.0,
                        masks["upper_overlap"],
                        masks["upper_alpha_target"].astype(np.float32) / 255.0,
                        masks["edit"],
                        masks["nose_exclusion"],
                        previous_points,
                        stable_crop[frame],
                        correction=args.boundary_tracking_correction,
                        safety_dilate_px=args.transition_safety_dilate_px,
                    )
                if frame in wanted:
                    path = dataset.base.transition_frame_cache_path(clip.row, frame)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    active = support > 0
                    masks["upper_overlap"] = support
                    masks["upper_alpha_target"] = alpha
                    masks["edit"] = np.maximum(masks["edit"], support)
                    masks["ring"] = np.maximum(masks["ring"], support)
                    masks["alpha_core"][active] = 0
                    np.savez_compressed(path, **masks)
                    clip_written += 1
                previous_support, previous_alpha = support, alpha
                previous_points = stable_crop[frame]
                progress.update(1)
        return clip_written

    written = 0
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        for clip_written in pool.map(process_clip, schedules.items()):
            written += clip_written
            progress.set_postfix(cached=f"{written:,}/{total_requested:,}")
    progress.close()
    files = list(args.output_dir.rglob("*.npz"))
    size = sum(path.stat().st_size for path in files)
    print(
        f"transition_cache_complete requested={total_requested:,} written={written:,} "
        f"work_frames={total_work:,} files={len(files):,} bytes={size:,} "
        f"path={args.output_dir}", flush=True,
    )


if __name__ == "__main__":
    main()
