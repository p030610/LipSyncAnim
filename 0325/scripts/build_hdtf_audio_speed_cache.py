from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build compact wav2vec speed statistics for HDTF V8."
    )
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-frames", type=int, default=4096)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def output_path(feature_root: Path, out_root: Path, feature_path: Path) -> Path:
    relative = feature_path.relative_to(feature_root)
    name = relative.name.replace("_c.npy", "_speed.npz")
    return out_root / relative.parent / name


def valid_cache(path: Path, expected_count: int) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as payload:
            diff_norms = payload["diff_norms"]
            median = float(np.asarray(payload["median"]).reshape(-1)[0])
        return (
            diff_norms.shape == (max(0, expected_count - 1),)
            and np.isfinite(diff_norms).all()
            and np.isfinite(median)
            and median > 0
        )
    except (KeyError, OSError, ValueError):
        return False


def compute_speed(
    feature_path: Path,
    destination: Path,
    chunk_frames: int,
    force: bool,
) -> dict[str, object]:
    features = np.load(feature_path, mmap_mode="r")
    if features.ndim != 2 or features.shape[1] != 768:
        raise ValueError(
            f"Expected wav2vec [T, 768] at {feature_path}, got {features.shape}"
        )
    if not force and valid_cache(destination, len(features)):
        return {
            "feature": str(feature_path),
            "output": str(destination),
            "frames": len(features),
            "status": "cached",
        }

    diff_norms = np.empty(max(0, len(features) - 1), dtype=np.float32)
    for start in range(0, len(diff_norms), max(1, chunk_frames)):
        stop = min(len(diff_norms), start + max(1, chunk_frames))
        block = np.asarray(features[start : stop + 1], dtype=np.float32)
        diff_norms[start:stop] = np.linalg.norm(
            np.diff(block, axis=0), axis=1
        ).astype(np.float32)
    positive = diff_norms[diff_norms > 1e-8]
    median = float(np.median(positive)) if positive.size else 1.0
    median = max(median, 1e-6)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        diff_norms=diff_norms,
        median=np.asarray([median], dtype=np.float32),
    )
    os.replace(temporary, destination)
    return {
        "feature": str(feature_path),
        "output": str(destination),
        "frames": len(features),
        "status": "written",
    }


def main() -> None:
    args = parse_args()
    feature_paths = sorted(args.feature_root.rglob("*_c.npy"))
    if not feature_paths:
        raise FileNotFoundError(
            f"No wav2vec feature files under {args.feature_root}"
        )
    jobs = [
        (
            path,
            output_path(args.feature_root, args.out_root, path),
            args.chunk_frames,
            args.force,
        )
        for path in feature_paths
    ]
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        results = list(
            tqdm(
                executor.map(lambda values: compute_speed(*values), jobs),
                total=len(jobs),
                desc="audio_speed_cache",
            )
        )
    summary = {
        "feature_root": str(args.feature_root.resolve()),
        "out_root": str(args.out_root.resolve()),
        "files": len(results),
        "written": sum(row["status"] == "written" for row in results),
        "cached": sum(row["status"] == "cached" for row in results),
        "total_frames": sum(int(row["frames"]) for row in results),
    }
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
