from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pack per-frame HDTF pose6 files into one memory-mapped array "
            "per clip."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData"),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path(
            r"0325\runs\hdtf_geometry_image_probe_frontal2d_v2"
            r"\pose6_pack_summary.json"
        ),
    )
    return parser.parse_args()


def pack_clip(
    clip_id: str,
    pose_root: Path,
    metadata_root: Path,
) -> dict[str, object]:
    identity = clip_id.rsplit("_", 1)[0]
    output_dir = metadata_root / f"{identity}_roi" / clip_id
    marker = output_dir / "_COMPLETE.json"
    if not marker.exists():
        raise FileNotFoundError(marker)
    frame_count = int(
        json.loads(marker.read_text(encoding="utf-8"))["frame_count"]
    )
    output_path = output_dir / "pose6.npy"
    if output_path.exists():
        shape = np.load(output_path, mmap_mode="r").shape
        if shape == (frame_count, 6):
            return {
                "clip_id": clip_id,
                "frame_count": frame_count,
                "status": "existing",
                "output": str(output_path),
            }
    sequence = np.empty((frame_count, 6), dtype=np.float32)
    clip_pose_root = pose_root / clip_id
    for frame_idx in range(frame_count):
        path = (
            clip_pose_root
            / f"{clip_id}_f{frame_idx:06d}_mask.npy"
        )
        payload = path.read_bytes()
        if len(payload) == 152:
            # The HDTF pose files are standard NPY v1 arrays with a
            # 128-byte header followed by six little-endian float32 values.
            value = np.frombuffer(
                payload,
                dtype="<f4",
                count=6,
                offset=128,
            )
        else:
            value = np.load(path, allow_pickle=False).astype(
                np.float32,
                copy=False,
            ).reshape(-1)
        if value.shape[0] < 6 or not np.isfinite(value[:6]).all():
            raise ValueError(f"Invalid pose6: {path}")
        sequence[frame_idx] = value[:6]
    temporary = output_path.with_suffix(".npy.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, sequence, allow_pickle=False)
    os.replace(temporary, output_path)
    return {
        "clip_id": clip_id,
        "frame_count": frame_count,
        "status": "packed",
        "output": str(output_path),
    }


def main() -> None:
    args = parse_args()
    split_path = (
        args.data_root / "splits" / "hdtf_identity_split_v1.json"
    )
    split = json.loads(split_path.read_text(encoding="utf-8"))
    clip_ids = sorted(
        {
            str(clip_id)
            for split_name in ("train", "val", "test")
            for clip_id in split.get(split_name, [])
        }
    )
    pose_root = args.data_root / "processed" / "pose"
    metadata_root = (
        args.data_root
        / "processed"
        / "roi_metadata_frontal2d_v2"
    )
    records: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as executor:
        future_map = {
            executor.submit(
                pack_clip,
                clip_id,
                pose_root,
                metadata_root,
            ): clip_id
            for clip_id in clip_ids
        }
        for future in tqdm(
            concurrent.futures.as_completed(future_map),
            total=len(future_map),
            desc="pack_pose6",
        ):
            clip_id = future_map[future]
            try:
                records.append(future.result())
            except Exception as error:
                errors.append(
                    {
                        "clip_id": clip_id,
                        "error": repr(error),
                    }
                )
    records.sort(key=lambda item: str(item["clip_id"]))
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "clips_requested": len(clip_ids),
        "clips_ok": len(records),
        "clips_failed": len(errors),
        "frames": sum(int(item["frame_count"]) for item in records),
        "records": records,
        "errors": errors,
    }
    args.summary_out.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(
        f"clips={len(records)}/{len(clip_ids)} "
        f"frames={summary['frames']} failed={len(errors)}"
    )
    print(f"summary={args.summary_out}")
    if errors:
        raise RuntimeError(f"Failed to pack {len(errors)} clips")


if __name__ == "__main__":
    main()
