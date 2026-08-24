from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hdtf_pipeline.frontal2d import project_frontal2d_to_roi_numpy  # noqa: E402
from pose_aware_roi_generator.rasterizer import (  # noqa: E402
    INNER_LIP_ORDER,
    OUTER_LIP_ORDER,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render direct-vs-frontal2d reconstruction QA sheets."
    )
    parser.add_argument("--clip-id", required=True)
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "0325" / "runs" / "frontal2d_qa",
    )
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--tile-size", type=int, default=256)
    return parser.parse_args()


def draw_contours(
    image: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    rounded = np.rint(points).astype(np.int32)
    for order in (OUTER_LIP_ORDER, INNER_LIP_ORDER):
        contour = rounded[np.asarray(order, dtype=np.int32)]
        cv2.polylines(
            image,
            [contour.reshape(-1, 1, 2)],
            True,
            color,
            thickness,
            cv2.LINE_AA,
        )
    for point in rounded:
        cv2.circle(image, tuple(point), 2, color, -1, cv2.LINE_AA)


def label(image: np.ndarray, text: str) -> None:
    cv2.rectangle(image, (0, 0), (image.shape[1], 24), (16, 16, 16), -1)
    cv2.putText(
        image,
        text,
        (6, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )


def geometry_tile(
    points: np.ndarray,
    title: str,
    size: int,
    shared_extent: float,
) -> np.ndarray:
    tile = np.full((size, size, 3), 246, dtype=np.uint8)
    center = np.asarray([size / 2.0, size / 2.0 + 10.0], dtype=np.float32)
    scale = (size * 0.38) / max(shared_extent, 1e-5)
    pixels = points * scale + center
    cv2.line(tile, (int(center[0]), 25), (int(center[0]), size - 10), (210, 210, 210), 1)
    cv2.line(tile, (10, int(center[1])), (size - 10, int(center[1])), (210, 210, 210), 1)
    draw_contours(tile, pixels, (24, 92, 210), 2)
    label(tile, title)
    return tile


def main() -> None:
    args = parse_args()
    clip_id = args.clip_id
    identity = clip_id.rsplit("_", 1)[0]
    metadata_root = (
        args.processed_root
        / "roi_metadata_frontal2d_v2"
        / f"{identity}_roi"
        / clip_id
    )
    projection = np.load(metadata_root / "mouth_projection63.npy").astype(
        np.float32
    )
    frontal = np.load(metadata_root / "lip_landmarks_frontal2d.npy").astype(
        np.float32
    )
    direct = np.load(metadata_root / "lip_landmarks_roi.npy").astype(np.float32)
    marker = json.loads(
        (metadata_root / "_COMPLETE.json").read_text(encoding="utf-8")
    )
    old_geometry_root = (
        args.processed_root
        / "frontalized_facial81_with_only_trainsets"
        / clip_id
    )
    roi_root = args.processed_root / "Image" / f"{identity}_roi"
    frame_count = len(frontal)
    sample_count = min(max(1, args.samples), frame_count)
    indices = np.linspace(
        0,
        frame_count - 1,
        sample_count,
        dtype=np.int32,
    )
    size = args.tile_size
    rows: list[np.ndarray] = []
    sampled_errors: list[float] = []

    for frame_index in indices:
        stem = f"{clip_id}_f{frame_index:06d}"
        roi = cv2.imread(str(roi_root / f"{stem}.jpg"), cv2.IMREAD_COLOR)
        if roi is None:
            raise FileNotFoundError(roi_root / f"{stem}.jpg")
        roi = cv2.resize(roi, (size, size), interpolation=cv2.INTER_LANCZOS4)
        scale_xy = np.asarray(
            [size / 192.0, size / 192.0],
            dtype=np.float32,
        )

        direct_tile = roi.copy()
        draw_contours(
            direct_tile,
            direct[frame_index] * scale_xy,
            (40, 220, 40),
            2,
        )
        label(direct_tile, f"Direct ROI landmark | f={frame_index:04d}")

        old_geometry = np.load(
            old_geometry_root / f"{stem}_mask.npy"
        ).astype(np.float32)
        old_points = old_geometry[:80].reshape(40, 2)
        new_points = frontal[frame_index]
        shared_extent = max(
            float(np.max(np.abs(old_points))),
            float(np.max(np.abs(new_points))),
            0.55,
        )
        old_tile = geometry_tile(
            old_points,
            "Legacy similarity geometry",
            size,
            shared_extent,
        )
        new_tile = geometry_tile(
            new_points,
            "New inverse-pose frontal2D",
            size,
            shared_extent,
        )

        reconstructed = project_frontal2d_to_roi_numpy(
            new_points,
            projection[frame_index],
        )
        error = float(
            np.sqrt(np.mean((reconstructed - direct[frame_index]) ** 2))
        )
        sampled_errors.append(error)
        replay_tile = roi.copy()
        draw_contours(
            replay_tile,
            direct[frame_index] * scale_xy,
            (40, 220, 40),
            3,
        )
        draw_contours(
            replay_tile,
            reconstructed * scale_xy,
            (230, 40, 230),
            1,
        )
        label(
            replay_tile,
            f"ROI replay green/direct magenta/v2 | RMSE={error:.4f}px",
        )
        rows.append(
            np.concatenate(
                [direct_tile, old_tile, new_tile, replay_tile],
                axis=1,
            )
        )

    sheet = np.concatenate(rows, axis=0)
    clip_out = args.out_dir / clip_id
    clip_out.mkdir(parents=True, exist_ok=True)
    sheet_path = clip_out / f"{clip_id}_frontal2d_qa_sheet.png"
    cv2.imwrite(str(sheet_path), sheet)
    summary = {
        "clip_id": clip_id,
        "frame_count": frame_count,
        "sampled_frames": indices.tolist(),
        "sampled_reprojection_rmse_mean_px": float(np.mean(sampled_errors)),
        "sampled_reprojection_rmse_max_px": float(np.max(sampled_errors)),
        "all_frame_reprojection_rmse_mean_px": marker[
            "reprojection_rmse_mean_px"
        ],
        "all_frame_reprojection_rmse_max_px": marker[
            "reprojection_rmse_max_px"
        ],
        "legacy_roi_replay_rmse_mean_px": marker[
            "legacy_roi_replay_rmse_mean_px"
        ],
        "sheet": str(sheet_path),
    }
    summary_path = clip_out / f"{clip_id}_frontal2d_qa.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
