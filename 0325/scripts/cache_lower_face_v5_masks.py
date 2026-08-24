from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator.geometry import (  # noqa: E402
    causal_smooth_upper_boundary_parameters,
    project_lower_face_to_image,
    track_upper_boundary_curve_sequence,
    upper_boundary_anchor_parameters_sequence,
)
from lower_face_generator.preprocess import StableLowerFaceCrop, build_crop_masks  # noqa: E402
from lower_face_generator_v2 import (  # noqa: E402
    MASK_CACHE_V5_BINARY_NAMES,
    MASK_CACHE_V5_VERSION,
    MaskContractV5Error,
    build_mask_contract_v5,
    encode_mask_chunk_v5,
    validate_mask_contract_v5,
)


STAGE = "lower_face_mask_cache_v5_2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache full V5 source-space ownership masks.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\manifest_mixed_training_v2.jsonl"),
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V5")
    )
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    parser.add_argument("--chunk-frames", type=int, default=64)
    parser.add_argument("--seed", type=int, default=513)
    parser.add_argument(
        "--pairing",
        choices=("same_frame_reconstruction", "cross_separated"),
        default="same_frame_reconstruction",
    )
    parser.add_argument("--upper-overlap-px", type=int, default=14)
    parser.add_argument("--boundary-smoothing-alpha", type=float, default=0.18)
    parser.add_argument("--boundary-tracking-correction", type=float, default=0.05)
    parser.add_argument("--clip-limit", type=int, default=0)
    parser.add_argument("--domain", action="append", choices=("hdtf", "voxceleb2"), default=[])
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty V2 manifest: {path}")
    return rows


def crop_from_contract(path: str | Path) -> StableLowerFaceCrop:
    value = json.loads(Path(path).read_text(encoding="utf-8"))["crop"]
    return StableLowerFaceCrop(
        x=float(value["x"]),
        y=float(value["y"]),
        width=float(value["width"]),
        height=float(value["height"]),
        output_width=int(value["output_width"]),
        output_height=int(value["output_height"]),
    )


def deterministic_source_frames(clip_id: str, frame_count: int, seed: int) -> np.ndarray:
    digest = hashlib.sha256(f"{seed}:{clip_id}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    target = np.arange(frame_count, dtype=np.int32)
    if frame_count <= 1:
        return target
    maximum = min(48, frame_count - 1)
    minimum = min(8, maximum)
    offsets = rng.integers(minimum, maximum + 1, size=frame_count, dtype=np.int32)
    directions = np.where(rng.integers(0, 2, size=frame_count) == 0, -1, 1).astype(np.int32)
    source = target + directions * offsets
    outside = (source < 0) | (source >= frame_count)
    source[outside] = target[outside] - directions[outside] * offsets[outside]
    source = np.clip(source, 0, frame_count - 1)
    equal = source == target
    source[equal] = np.where(target[equal] == 0, 1, target[equal] - 1)
    return source.astype(np.int32)


def project_to_source_crop(
    target_geometry: np.ndarray,
    source_projection: np.ndarray,
    face_to_crop: np.ndarray,
) -> np.ndarray:
    face_points = project_lower_face_to_image(target_geometry, source_projection)
    return (
        face_points @ np.asarray(face_to_crop, dtype=np.float32)[:, :2].T
        + np.asarray(face_to_crop, dtype=np.float32)[:, 2]
    ).astype(np.float32)


def native_masks(
    frame: int,
    landmarks: np.ndarray,
    crop: StableLowerFaceCrop,
    parameters: np.ndarray,
    curves: np.ndarray,
    upper_overlap_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    masks = build_crop_masks(
        np.asarray(landmarks[frame], dtype=np.float32),
        crop,
        upper_boundary_mode="tracked_anchor_curved_v3",
        upper_overlap_px=int(upper_overlap_px),
        upper_boundary_parameters=np.asarray(parameters[frame], dtype=np.float32),
        upper_boundary_curve_xy=np.asarray(curves[frame], dtype=np.float32),
    )
    return np.uint8(masks["edit"] > 0), np.uint8(masks["nose_exclusion"] > 0)


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def existing_result(row: dict, cache_dir: Path, force: bool) -> dict | None:
    contract = cache_dir / "contract_v5.json"
    if force or not contract.is_file():
        return None
    try:
        value = json.loads(contract.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        value.get("version") != MASK_CACHE_V5_VERSION
        or int(value.get("frame_count", -1)) != int(row["frame_count"])
        or value.get("status") != "accepted"
        or value.get("pairing") != row["_pairing"]
    ):
        return None
    expected = int(value.get("chunk_count", 0))
    if expected < 1 or any(not (cache_dir / f"chunk_{index:06d}.npz").is_file() for index in range(expected)):
        return None
    return {
        "status": "accepted",
        "row_index": int(row["_row_index"]),
        "frame_count": int(row["frame_count"]),
        "cache_bytes": int(value.get("cache_bytes", 0)),
        "manifest_row": value["manifest_row"],
        "metrics": value.get("metrics", {}),
        "resumed": True,
    }


def aggregate_metrics(values: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    return {
        key: {
            "min": float(np.min(items)),
            "mean": float(np.mean(items)),
            "max": float(np.max(items)),
        }
        for key, items in values.items()
    }


def process_clip(payload: tuple[dict, dict]) -> dict:
    row, options = payload
    cv2.setNumThreads(1)
    cache_dir = Path(options["output_root"]) / "cache" / row["domain"] / row["identity"] / row["clip_id"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    resumed = existing_result(row, cache_dir, bool(options["force"]))
    if resumed is not None:
        return resumed
    started = time.perf_counter()
    try:
        frame_count = int(row["frame_count"])
        crop = crop_from_contract(row["contract"])
        landmarks = np.load(row["face_landmarks"], mmap_mode="r")
        points = np.load(row["lower_face_points"], mmap_mode="r")
        geometry = np.load(row["lower_face_geometry"], mmap_mode="r")
        projection = np.load(row["projection19"], mmap_mode="r")
        if any(len(value) != frame_count for value in (landmarks, points, geometry, projection)):
            raise ValueError("V2 metadata lengths do not match frame_count")
        raw_parameters = upper_boundary_anchor_parameters_sequence(np.asarray(landmarks))
        parameters = causal_smooth_upper_boundary_parameters(
            raw_parameters, alpha=float(options["boundary_smoothing_alpha"])
        )
        curves = track_upper_boundary_curve_sequence(
            np.asarray(landmarks),
            parameters,
            correction=float(options["boundary_tracking_correction"]),
        )
        if options["pairing"] == "same_frame_reconstruction":
            source_frames = np.arange(frame_count, dtype=np.int32)
        else:
            source_frames = deterministic_source_frames(
                row["clip_id"], frame_count, int(options["seed"])
            )
        native_cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        metric_values: dict[str, list[float]] = defaultdict(list)
        chunk_frames = int(options["chunk_frames"])
        chunk_count = (frame_count + chunk_frames - 1) // chunk_frames
        for chunk_index, start in enumerate(range(0, frame_count, chunk_frames)):
            end = min(start + chunk_frames, frame_count)
            frame_masks: list[dict[str, np.ndarray]] = []
            target_points = np.empty((end - start, points.shape[1], 2), dtype=np.float32)
            chunk_sources = source_frames[start:end]
            for local, target_frame in enumerate(range(start, end)):
                source_frame = int(chunk_sources[local])
                cached_native = native_cache.get(source_frame)
                if cached_native is None:
                    cached_native = native_masks(
                        source_frame,
                        landmarks,
                        crop,
                        parameters,
                        curves,
                        int(options["upper_overlap_px"]),
                    )
                    native_cache[source_frame] = cached_native
                    if len(native_cache) > 256:
                        native_cache.popitem(last=False)
                else:
                    native_cache.move_to_end(source_frame)
                if options["pairing"] == "same_frame_reconstruction":
                    projected = np.asarray(points[target_frame], dtype=np.float32).copy()
                else:
                    projected = project_to_source_crop(
                        np.asarray(geometry[target_frame], dtype=np.float32),
                        np.asarray(projection[source_frame], dtype=np.float32),
                        crop.face_to_crop,
                    )
                target_points[local] = projected
                masks = build_mask_contract_v5(
                    cached_native[0],
                    cached_native[1],
                    np.asarray(points[source_frame], dtype=np.float32),
                    projected,
                )
                metrics = validate_mask_contract_v5(masks)
                for key, value in metrics.items():
                    metric_values[key].append(float(value))
                frame_masks.append(masks)
            packed, alpha = encode_mask_chunk_v5(frame_masks)
            chunk_path = cache_dir / f"chunk_{chunk_index:06d}.npz"
            temporary = cache_dir / f"chunk_{chunk_index:06d}.tmp.npz"
            np.savez_compressed(
                temporary,
                version=np.asarray(MASK_CACHE_V5_VERSION),
                binary_mask_names=np.asarray(MASK_CACHE_V5_BINARY_NAMES),
                image_height=np.asarray(crop.output_height, dtype=np.int32),
                image_width=np.asarray(crop.output_width, dtype=np.int32),
                target_frame_start=np.asarray(start, dtype=np.int32),
                source_frame_indices=chunk_sources.astype(np.int32),
                target_points_px=target_points,
                packed_masks=packed,
                alpha_target_u8=alpha,
            )
            temporary.replace(chunk_path)
        metrics = aggregate_metrics(metric_values)
        cache_bytes = sum(path.stat().st_size for path in cache_dir.glob("chunk_*.npz"))
        manifest_row = {
            key: value for key, value in row.items() if not key.startswith("_")
        }
        manifest_row.update(
            {
                "version_v5": STAGE,
                "mask_contract_v5": "lower_face_exclusive_ownership_v5",
                "mask_cache_v5": str(cache_dir),
                "mask_cache_format_v5": MASK_CACHE_V5_VERSION,
                "mask_cache_chunk_frames_v5": chunk_frames,
                "source_pairing_v5": options["pairing"],
                "target_projection_v5": (
                    "native_same_frame_points"
                    if options["pairing"] == "same_frame_reconstruction"
                    else "canonical_target_geometry_through_source_projection19"
                ),
            }
        )
        contract = {
            "version": MASK_CACHE_V5_VERSION,
            "stage": STAGE,
            "status": "accepted",
            "pairing": options["pairing"],
            "clip_id": row["clip_id"],
            "domain": row["domain"],
            "identity": row["identity"],
            "frame_count": frame_count,
            "image_size": [crop.output_width, crop.output_height],
            "chunk_frames": chunk_frames,
            "chunk_count": chunk_count,
            "binary_mask_names": list(MASK_CACHE_V5_BINARY_NAMES),
            "alpha_encoding": "uint8_linear_0_to_255",
            "cache_bytes": cache_bytes,
            "metrics": metrics,
            "manifest_row": manifest_row,
        }
        atomic_json(cache_dir / "contract_v5.json", contract)
        return {
            "status": "accepted",
            "row_index": int(row["_row_index"]),
            "frame_count": frame_count,
            "cache_bytes": cache_bytes,
            "manifest_row": manifest_row,
            "metrics": metrics,
            "elapsed_seconds": time.perf_counter() - started,
            "resumed": False,
        }
    except MaskContractV5Error as error:
        result = {
            "status": "qa_rejected",
            "row_index": int(row["_row_index"]),
            "domain": row["domain"],
            "identity": row["identity"],
            "clip_id": row["clip_id"],
            "frame_count": int(row["frame_count"]),
            "error": f"{type(error).__name__}: {error}",
        }
        atomic_json(cache_dir / "_QA_REJECTED.json", result)
        return result
    except Exception as error:  # keep the global conversion alive and report the clip
        result = {
            "status": "error",
            "row_index": int(row["_row_index"]),
            "domain": row.get("domain"),
            "identity": row.get("identity"),
            "clip_id": row.get("clip_id"),
            "frame_count": int(row.get("frame_count", 0)),
            "error": f"{type(error).__name__}: {error}",
        }
        atomic_json(cache_dir / "_ERROR.json", result)
        return result


def write_jsonl(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.chunk_frames < 1:
        raise ValueError("--chunk-frames must be positive")
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.manifest)
    domains = set(args.domain)
    if domains:
        rows = [row for row in rows if row["domain"] in domains]
    if args.clip_limit > 0:
        rows = rows[: args.clip_limit]
    for index, row in enumerate(rows):
        row["_row_index"] = index
        row["_pairing"] = args.pairing
    requested_frames = sum(int(row["frame_count"]) for row in rows)
    options = {
        "output_root": str(args.output_root),
        "force": args.force,
        "chunk_frames": args.chunk_frames,
        "seed": args.seed,
        "upper_overlap_px": args.upper_overlap_px,
        "boundary_smoothing_alpha": args.boundary_smoothing_alpha,
        "boundary_tracking_correction": args.boundary_tracking_correction,
        "pairing": args.pairing,
    }
    print(
        f"V5.2 cache start clips={len(rows):,} frames={requested_frames:,} "
        f"workers={args.workers} chunk={args.chunk_frames} output={args.output_root}",
        flush=True,
    )
    started = time.perf_counter()
    results: list[dict] = []
    counts = defaultdict(int)
    completed_frames = 0
    cache_bytes = 0
    progress = tqdm(total=len(rows), desc="V5.2 global clips", unit="clip", dynamic_ncols=True)
    # Alternate long and short clips. This keeps all workers occupied while
    # still producing early global progress instead of waiting for ten long
    # HDTF clips to finish before the first visible update.
    ordered = sorted(rows, key=lambda row: int(row["frame_count"]))
    scheduled: list[dict] = []
    low, high = 0, len(ordered) - 1
    take_high = True
    while low <= high:
        if take_high:
            scheduled.append(ordered[high])
            high -= 1
        else:
            scheduled.append(ordered[low])
            low += 1
        take_high = not take_high
    payloads = [(row, options) for row in scheduled]
    if args.workers <= 1:
        iterator = map(process_clip, payloads)
        for result in iterator:
            results.append(result)
            counts[result["status"]] += 1
            completed_frames += int(result.get("frame_count", 0))
            cache_bytes += int(result.get("cache_bytes", 0))
            progress.update(1)
            progress.set_postfix(
                accepted=counts["accepted"], rejected=counts["qa_rejected"],
                failed=counts["error"], frames=f"{completed_frames:,}",
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process_clip, payload) for payload in payloads]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                counts[result["status"]] += 1
                completed_frames += int(result.get("frame_count", 0))
                cache_bytes += int(result.get("cache_bytes", 0))
                progress.update(1)
                progress.set_postfix(
                    accepted=counts["accepted"], rejected=counts["qa_rejected"],
                    failed=counts["error"], frames=f"{completed_frames:,}",
                )
    progress.close()
    results.sort(key=lambda value: value["row_index"])
    accepted = [result["manifest_row"] for result in results if result["status"] == "accepted"]
    rejected = [result for result in results if result["status"] == "qa_rejected"]
    errors = [result for result in results if result["status"] == "error"]
    write_jsonl(args.output_root / "manifest_v5.jsonl", accepted)
    write_jsonl(args.output_root / "qa_rejected_v5.jsonl", rejected)
    write_jsonl(args.output_root / "errors_v5.jsonl", errors)
    elapsed = time.perf_counter() - started
    summary = {
        "version": STAGE,
        "mask_cache_format": MASK_CACHE_V5_VERSION,
        "source_manifest": str(args.manifest),
        "output_root": str(args.output_root),
        "requested_clips": len(rows),
        "accepted_clips": len(accepted),
        "qa_rejected_clips": len(rejected),
        "failed_clips": len(errors),
        "requested_frames": requested_frames,
        "completed_frames": completed_frames,
        "accepted_frames": sum(int(row["frame_count"]) for row in accepted),
        "cache_bytes": cache_bytes,
        "elapsed_seconds": elapsed,
        "frames_per_second": completed_frames / max(elapsed, 1e-6),
        "workers": args.workers,
        "chunk_frames": args.chunk_frames,
        "pairing": args.pairing,
        "resumed_clips": sum(bool(result.get("resumed")) for result in results),
        "manifest": str(args.output_root / "manifest_v5.jsonl"),
        "errors": str(args.output_root / "errors_v5.jsonl"),
        "qa_rejected": str(args.output_root / "qa_rejected_v5.jsonl"),
    }
    (args.output_root / "summary_v5.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
