from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_DATA_ROOT = Path(r"C:\LipSyncAnim_VoxCeleb2_Work")
QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze effective source resolution of VoxCeleb2 V3 ROIs."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--image-workers", type=int, default=8)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def describe(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    result = {
        "count": int(len(values)),
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "max": float(np.max(values)),
    }
    result.update(
        {
            f"p{int(round(quantile * 100)):02d}": float(
                np.quantile(values, quantile)
            )
            for quantile in QUANTILES
        }
    )
    return result


def inspect_clip_image(
    data_root: Path,
    identity: str,
    clip_id: str,
    frame_count: int,
) -> dict[str, Any]:
    frame_index = max(0, frame_count // 2)
    path = (
        data_root
        / "processed"
        / "Image"
        / f"{identity}_roi"
        / f"{clip_id}_f{frame_index:06d}.jpg"
    )
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return {"clip_id": clip_id, "status": "missing", "path": str(path)}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {
        "clip_id": clip_id,
        "status": "ok",
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "jpeg_bytes": int(path.stat().st_size),
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def inspect_video(
    data_root: Path,
    row: dict[str, Any],
) -> tuple[str, int, int, float]:
    path = data_root / Path(row["source_clip_relpath"])
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return row["clip_id"], 0, 0, 0.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    return row["clip_id"], width, height, fps


def collect_split(
    data_root: Path,
    clip_ids: list[str],
    rows_by_clip: dict[str, dict[str, Any]],
    *,
    inspect_images: bool,
    image_workers: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    widths: list[np.ndarray] = []
    heights: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    native_lip_widths: list[np.ndarray] = []
    native_lip_heights: list[np.ndarray] = []
    frame_counts: list[int] = []
    clip_records: list[tuple[str, str, int]] = []
    for clip_id in clip_ids:
        row = rows_by_clip[clip_id]
        identity = row["identity"]
        metadata_dir = (
            data_root
            / "processed"
            / "roi_metadata_frontal2d_v3"
            / f"{identity}_roi"
            / clip_id
        )
        boxes = np.load(
            metadata_dir / "mouth_boxes_original.npy",
            mmap_mode="r",
        )
        affines = np.load(
            metadata_dir / "original_to_roi_affine.npy",
            mmap_mode="r",
        )
        landmarks_roi = np.load(
            metadata_dir / "lip_landmarks_roi.npy",
            mmap_mode="r",
        )
        widths.append(np.asarray(boxes[:, 2], dtype=np.float32))
        heights.append(np.asarray(boxes[:, 3], dtype=np.float32))
        clip_scale = np.asarray(affines[:, 0, 0], dtype=np.float32)
        scales.append(clip_scale)
        lip_width_roi = np.ptp(
            np.asarray(landmarks_roi[:, :, 0], dtype=np.float32),
            axis=1,
        )
        lip_height_roi = np.ptp(
            np.asarray(landmarks_roi[:, :, 1], dtype=np.float32),
            axis=1,
        )
        native_lip_widths.append(lip_width_roi / clip_scale)
        native_lip_heights.append(lip_height_roi / clip_scale)
        frame_count = int(len(boxes))
        frame_counts.append(frame_count)
        clip_records.append((identity, clip_id, frame_count))

    width = np.concatenate(widths)
    height = np.concatenate(heights)
    scale = np.concatenate(scales)
    native_lip_width = np.concatenate(native_lip_widths)
    native_lip_height = np.concatenate(native_lip_heights)
    source_sampling_side = 192.0 / scale
    output_mouth_width = width * scale
    output_mouth_height = height * scale
    minimum_dimension = np.minimum(width, height)
    aspect_ratio = width / np.maximum(height, 1e-6)
    arrays = {
        "source_mouth_width_px": width,
        "source_mouth_height_px": height,
        "source_mouth_min_dimension_px": minimum_dimension,
        "native_lip_landmark_width_px": native_lip_width,
        "native_lip_landmark_height_px": native_lip_height,
        "source_sampling_footprint_side_px": source_sampling_side,
        "resize_scale_output_per_source": scale,
        "output_mouth_width_px": output_mouth_width,
        "output_mouth_height_px": output_mouth_height,
        "mouth_box_aspect_ratio": aspect_ratio,
    }
    summary: dict[str, Any] = {
        "clips": len(clip_ids),
        "frames": int(len(width)),
        "hours_at_25fps": len(width) / 25.0 / 3600.0,
        "metrics": {name: describe(values) for name, values in arrays.items()},
        "thresholds": {
            "source_min_dimension_lt_32px": float(np.mean(minimum_dimension < 32)),
            "source_min_dimension_lt_48px": float(np.mean(minimum_dimension < 48)),
            "source_min_dimension_lt_64px": float(np.mean(minimum_dimension < 64)),
            "source_mouth_width_lt_64px": float(np.mean(width < 64)),
            "source_mouth_width_lt_96px": float(np.mean(width < 96)),
            "native_lip_width_lt_32px": float(np.mean(native_lip_width < 32)),
            "native_lip_width_lt_48px": float(np.mean(native_lip_width < 48)),
            "native_lip_width_lt_64px": float(np.mean(native_lip_width < 64)),
            "native_lip_height_lt_16px": float(np.mean(native_lip_height < 16)),
            "native_lip_height_lt_24px": float(np.mean(native_lip_height < 24)),
            "native_lip_height_lt_32px": float(np.mean(native_lip_height < 32)),
            "mouth_width_at_48px_floor": float(
                np.mean(np.isclose(width, 48.0, atol=0.25))
            ),
            "mouth_height_at_48px_floor": float(
                np.mean(np.isclose(height, 48.0, atol=0.25))
            ),
            "resize_upscaled_any": float(np.mean(scale > 1.0)),
            "resize_upscaled_1_5x_or_more": float(np.mean(scale >= 1.5)),
            "resize_upscaled_2x_or_more": float(np.mean(scale >= 2.0)),
            "resize_upscaled_3x_or_more": float(np.mean(scale >= 3.0)),
            "resize_upscaled_3_5x_or_more": float(np.mean(scale >= 3.5)),
            "resize_downscaled": float(np.mean(scale < 1.0)),
            "output_mouth_height_lt_64px": float(
                np.mean(output_mouth_height < 64)
            ),
            "output_mouth_height_lt_96px": float(
                np.mean(output_mouth_height < 96)
            ),
        },
    }

    image_records: list[dict[str, Any]] = []
    if inspect_images:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, image_workers)
        ) as executor:
            futures = [
                executor.submit(
                    inspect_clip_image,
                    data_root,
                    identity,
                    clip_id,
                    frame_count,
                )
                for identity, clip_id, frame_count in clip_records
            ]
            for index, future in enumerate(
                concurrent.futures.as_completed(futures),
                start=1,
            ):
                image_records.append(future.result())
                if index % 500 == 0:
                    print(
                        f"image quality samples {index}/{len(futures)}",
                        flush=True,
                    )
        valid_images = [
            record for record in image_records if record["status"] == "ok"
        ]
        summary["stored_roi"] = {
            "sampled_clips": len(image_records),
            "readable": len(valid_images),
            "dimensions": dict(
                Counter(
                    f"{record['width']}x{record['height']}"
                    for record in valid_images
                )
            ),
            "jpeg_bytes": describe(
                np.asarray(
                    [record["jpeg_bytes"] for record in valid_images],
                    dtype=np.float32,
                )
            ),
            "laplacian_variance": describe(
                np.asarray(
                    [record["laplacian_variance"] for record in valid_images],
                    dtype=np.float32,
                )
            ),
        }
    return summary, arrays, image_records


def save_plot(output: Path, arrays: dict[str, np.ndarray]) -> None:
    width = arrays["native_lip_landmark_width_px"]
    height = arrays["native_lip_landmark_height_px"]
    scale = arrays["resize_scale_output_per_source"]
    output_height = arrays["output_mouth_height_px"]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    axes[0, 0].hist(width, bins=100, color="#2878b5")
    axes[0, 0].axvline(48, color="#d64b3c", linestyle="--", label="48 px")
    axes[0, 0].set_title("Native lip-landmark width")
    axes[0, 0].set_xlabel("pixels")
    axes[0, 0].legend()

    axes[0, 1].hist(height, bins=100, color="#4a9f67")
    axes[0, 1].axvline(24, color="#d64b3c", linestyle="--", label="24 px")
    axes[0, 1].set_title("Native lip-landmark height")
    axes[0, 1].set_xlabel("pixels")
    axes[0, 1].legend()

    axes[1, 0].hist(np.clip(scale, 0, 4), bins=100, color="#8a62a6")
    axes[1, 0].axvline(1, color="#333333", linestyle="--", label="no resize")
    axes[1, 0].axvline(2, color="#d64b3c", linestyle="--", label="2x upscale")
    axes[1, 0].set_title("192 ROI resize scale")
    axes[1, 0].set_xlabel("output pixels / source pixel")
    axes[1, 0].legend()

    axes[1, 1].hist(output_height, bins=100, color="#d28b36")
    axes[1, 1].axvline(64, color="#d64b3c", linestyle="--", label="64 px")
    axes[1, 1].set_title("Mouth-box height inside 192 ROI")
    axes[1, 1].set_xlabel("output pixels")
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.grid(alpha=0.18)
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)


def format_percent(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def write_markdown(
    path: Path,
    report: dict[str, Any],
) -> None:
    train = report["splits"]["train"]
    metrics = train["metrics"]
    thresholds = train["thresholds"]
    video = report["train_video_resolution"]
    stored = train["stored_roi"]
    lines = [
        "# VoxCeleb2 ROI Resolution Analysis",
        "",
        "## Scope",
        "",
        f"- Train clips: {train['clips']:,}",
        f"- Train frames: {train['frames']:,}",
        f"- Duration: {train['hours_at_25fps']:.3f} hours",
        "- Stored tensor/JPEG resolution: 192 x 192",
        "- ROI resize: isotropic, aspect-preserving",
        "",
        "## Effective Source Resolution",
        "",
        "| Metric | P05 | P50 | P95 | Mean |",
        "|---|---:|---:|---:|---:|",
        (
            "| Source mouth width | "
            f"{metrics['source_mouth_width_px']['p05']:.1f}px | "
            f"{metrics['source_mouth_width_px']['p50']:.1f}px | "
            f"{metrics['source_mouth_width_px']['p95']:.1f}px | "
            f"{metrics['source_mouth_width_px']['mean']:.1f}px |"
        ),
        (
            "| Source mouth height | "
            f"{metrics['source_mouth_height_px']['p05']:.1f}px | "
            f"{metrics['source_mouth_height_px']['p50']:.1f}px | "
            f"{metrics['source_mouth_height_px']['p95']:.1f}px | "
            f"{metrics['source_mouth_height_px']['mean']:.1f}px |"
        ),
        (
            "| Native lip landmark width | "
            f"{metrics['native_lip_landmark_width_px']['p05']:.1f}px | "
            f"{metrics['native_lip_landmark_width_px']['p50']:.1f}px | "
            f"{metrics['native_lip_landmark_width_px']['p95']:.1f}px | "
            f"{metrics['native_lip_landmark_width_px']['mean']:.1f}px |"
        ),
        (
            "| Native lip landmark height | "
            f"{metrics['native_lip_landmark_height_px']['p05']:.1f}px | "
            f"{metrics['native_lip_landmark_height_px']['p50']:.1f}px | "
            f"{metrics['native_lip_landmark_height_px']['p95']:.1f}px | "
            f"{metrics['native_lip_landmark_height_px']['mean']:.1f}px |"
        ),
        (
            "| Resize scale | "
            f"{metrics['resize_scale_output_per_source']['p05']:.2f}x | "
            f"{metrics['resize_scale_output_per_source']['p50']:.2f}x | "
            f"{metrics['resize_scale_output_per_source']['p95']:.2f}x | "
            f"{metrics['resize_scale_output_per_source']['mean']:.2f}x |"
        ),
        (
            "| Mouth height in output | "
            f"{metrics['output_mouth_height_px']['p05']:.1f}px | "
            f"{metrics['output_mouth_height_px']['p50']:.1f}px | "
            f"{metrics['output_mouth_height_px']['p95']:.1f}px | "
            f"{metrics['output_mouth_height_px']['mean']:.1f}px |"
        ),
        "",
        "## Thresholds",
        "",
        (
            "- Source minimum mouth dimension below 48 px: "
            + format_percent(thresholds["source_min_dimension_lt_48px"])
            + " (the 48 px crop floor makes this approximately zero)"
        ),
        (
            "- Native lip landmark width below 32 / 48 / 64 px: "
            + " / ".join(
                format_percent(thresholds[key])
                for key in (
                    "native_lip_width_lt_32px",
                    "native_lip_width_lt_48px",
                    "native_lip_width_lt_64px",
                )
            )
        ),
        (
            "- Native lip landmark height below 16 / 24 / 32 px: "
            + " / ".join(
                format_percent(thresholds[key])
                for key in (
                    "native_lip_height_lt_16px",
                    "native_lip_height_lt_24px",
                    "native_lip_height_lt_32px",
                )
            )
        ),
        (
            "- Source mouth width below 96 px: "
            + format_percent(thresholds["source_mouth_width_lt_96px"])
        ),
        (
            "- Any upscaling: "
            + format_percent(thresholds["resize_upscaled_any"])
        ),
        (
            "- 1.5x or stronger upscaling: "
            + format_percent(thresholds["resize_upscaled_1_5x_or_more"])
        ),
        (
            "- 2x or stronger upscaling: "
            + format_percent(thresholds["resize_upscaled_2x_or_more"])
        ),
        (
            "- 3x / 3.5x or stronger upscaling: "
            + format_percent(thresholds["resize_upscaled_3x_or_more"])
            + " / "
            + format_percent(thresholds["resize_upscaled_3_5x_or_more"])
        ),
        (
            "- Width / height clamped at the 48 px crop floor: "
            + format_percent(thresholds["mouth_width_at_48px_floor"])
            + " / "
            + format_percent(thresholds["mouth_height_at_48px_floor"])
        ),
        "",
        "## Stored ROI Samples",
        "",
        f"- Readable middle-frame samples: {stored['readable']:,}/{stored['sampled_clips']:,}",
        f"- Dimensions: {stored['dimensions']}",
        f"- Median JPEG size: {stored['jpeg_bytes']['p50'] / 1024.0:.2f} KiB",
        f"- Median Laplacian variance: {stored['laplacian_variance']['p50']:.2f}",
        "",
        "## Source Video Resolutions",
        "",
    ]
    for resolution, count in video["counts"].items():
        lines.append(f"- {resolution}: {count:,} clips")
    lines.extend(
        [
            "",
            "![ROI resolution distributions](roi_resolution_distributions.png)",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_root = args.data_root
    output_dir = args.output_dir or data_root / "analysis" / "roi_resolution_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    split = json.loads(
        (data_root / "splits" / "voxceleb2_identity_split_v1.json").read_text(
            encoding="utf-8"
        )
    )
    accepted = read_jsonl(data_root / "metadata" / "qa_accepted.jsonl")
    rows_by_clip = {row["clip_id"]: row for row in accepted}
    report: dict[str, Any] = {
        "data_root": str(data_root),
        "stored_roi_resolution": [192, 192],
        "splits": {},
    }
    train_arrays: dict[str, np.ndarray] | None = None
    train_images: list[dict[str, Any]] = []
    for split_name in ("train", "val", "test"):
        summary, arrays, image_records = collect_split(
            data_root,
            split[split_name],
            rows_by_clip,
            inspect_images=split_name == "train",
            image_workers=args.image_workers,
        )
        report["splits"][split_name] = summary
        if split_name == "train":
            train_arrays = arrays
            train_images = image_records
        print(
            f"{split_name}: {summary['clips']} clips, "
            f"{summary['frames']} frames",
            flush=True,
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, args.image_workers)
    ) as executor:
        video_records = list(
            executor.map(
                lambda row: inspect_video(data_root, row),
                (rows_by_clip[clip_id] for clip_id in split["train"]),
            )
        )
    resolution_counts = Counter(
        f"{width}x{height}"
        for _, width, height, _ in video_records
        if width > 0 and height > 0
    )
    fps_values = np.asarray(
        [fps for _, _, _, fps in video_records if fps > 0],
        dtype=np.float32,
    )
    report["train_video_resolution"] = {
        "readable_clips": int(sum(width > 0 for _, width, _, _ in video_records)),
        "counts": dict(
            sorted(
                resolution_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
        ),
        "fps": describe(fps_values),
    }
    (output_dir / "roi_resolution_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "train_image_quality_samples.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in train_images),
        encoding="utf-8",
    )
    assert train_arrays is not None
    save_plot(output_dir / "roi_resolution_distributions.png", train_arrays)
    write_markdown(output_dir / "ROI_RESOLUTION_ANALYSIS.md", report)
    print(output_dir, flush=True)


if __name__ == "__main__":
    main()
