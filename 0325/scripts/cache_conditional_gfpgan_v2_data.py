from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from conditional_gfpgan.sync_dataset_v2 import ConditionalGFPGANSyncClipDataset


def copy_file(source: Path, source_root: Path, cache_root: Path) -> None:
    destination = cache_root / source.relative_to(source_root)
    if destination.exists() and destination.stat().st_size == source.stat().st_size:
        if destination.suffix.lower() not in {".jpg", ".jpeg"}:
            return
        with destination.open("rb") as stream:
            header = stream.read(3)
            stream.seek(-2, 2)
            trailer = stream.read(2)
        if header == b"\xff\xd8\xff" and trailer == b"\xff\xd9":
            return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".copying")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def cache_manifest(
    source_manifest: Path,
    output_manifest: Path,
    source_root: Path,
    cache_root: Path,
) -> set[Path]:
    files: set[Path] = set()
    rows = []
    for line in source_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        target = Path(row["target_face"])
        target.relative_to(source_root)
        files.add(target)
        row["target_face"] = str(cache_root / target.relative_to(source_root))
        rows.append(json.dumps(row, ensure_ascii=True))
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return files


def sync_files(dataset: ConditionalGFPGANSyncClipDataset) -> set[Path]:
    files: set[Path] = set()
    for video_id, start in dataset.clips:
        paths = dataset.paths[video_id]
        files.add(paths["boxes"])
        files.add(paths["audio"])
        for frame_idx in range(start, start + dataset.num_frames):
            files.add(paths["faces"] / f"{video_id}_f{frame_idx:06d}.jpg")
        mel = dataset.hdtf_root / "cache" / "latentsync_mel" / f"{video_id}_mel.pt"
        if mel.exists():
            files.add(mel)
    return files


def write_sync_index(
    cache_root: Path,
    split_name: str,
    dataset: ConditionalGFPGANSyncClipDataset,
) -> None:
    path = cache_root / "cache" / f"conditional_gfpgan_sync_index_{split_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": split_name,
        "num_frames": dataset.num_frames,
        "clips": [
            {"video_id": video_id, "start": int(start)}
            for video_id, start in dataset.clips
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache V2 training HDD reads on NVMe")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dataset-dir", required=True)
    parser.add_argument("--source-hdtf-root", default=r"D:\LipSyncAnim_HDTF")
    parser.add_argument("--cache-hdtf-root", default=r"C:\LipSyncAnim_HDTF_Cache")
    parser.add_argument("--probe-root", default=r"C:\LipSyncAnim_HDTF_ProbeData")
    parser.add_argument("--sync-train-clips", type=int, default=2000)
    parser.add_argument("--sync-val-clips", type=int, default=8)
    parser.add_argument("--sync-clip-stride", type=int, default=8)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dataset_dir)
    source_root = Path(args.source_hdtf_root)
    cache_root = Path(args.cache_hdtf_root)
    files = set()
    for split_name in ("train", "val"):
        files.update(
            cache_manifest(
                dataset_dir / f"manifest_{split_name}.jsonl",
                output_dir / f"manifest_{split_name}.jsonl",
                source_root,
                cache_root,
            )
        )
        summary = dataset_dir / f"summary_{split_name}.json"
        if summary.exists():
            output_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(summary, output_dir / summary.name)

    sync_datasets = {}
    for split_name, max_samples, seed in (
        ("train", args.sync_train_clips, 42),
        ("val", args.sync_val_clips, 43),
    ):
        dataset = ConditionalGFPGANSyncClipDataset(
            probe_root=args.probe_root,
            hdtf_root=source_root,
            split_name=split_name,
            max_samples=max_samples,
            clip_stride=args.sync_clip_stride,
            seed=seed,
        )
        sync_datasets[split_name] = dataset
        files.update(sync_files(dataset))

    missing = [path for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} source files; first={missing[0]}")
    print(f"unique_files={len(files):,} workers={args.workers}", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        tasks = [
            executor.submit(copy_file, path, source_root, cache_root)
            for path in sorted(files)
        ]
        for task in tqdm(tasks, total=len(files), desc="cache_hdtf"):
            task.result()
    for split_name, dataset in sync_datasets.items():
        write_sync_index(cache_root, split_name, dataset)
    print(
        f"cache_ready={cache_root} dataset={output_dir} "
        f"sync_train={len(sync_datasets['train'])} sync_val={len(sync_datasets['val'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
