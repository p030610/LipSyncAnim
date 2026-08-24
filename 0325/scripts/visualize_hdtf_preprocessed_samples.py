from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pose_aware_roi_generator.geometry import (  # noqa: E402
    adapt_canonical_points_to_view,
    points_to_pixels,
)
from pose_aware_roi_generator.rasterizer import (  # noqa: E402
    INNER_LIP_ORDER,
    OUTER_LIP_ORDER,
)


def _fit_panel(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4,
    )
    panel = np.full((size, size, 3), 24, dtype=np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    panel[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return panel


def _read_video_frame(path: Path, frame_idx: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Cannot decode frame {frame_idx} from {path}")
    return frame


def _pose_angles(pose6: np.ndarray) -> tuple[float, float, float]:
    return tuple(
        math.degrees(math.atan2(float(pose6[index]), float(pose6[index + 1])))
        for index in (0, 2, 4)
    )


def _geometry_pixels(
    geometry81: np.ndarray,
    pose6: np.ndarray,
    image_size: int,
    geometry_scale: float,
) -> np.ndarray:
    points = torch.from_numpy(geometry81[:80].reshape(1, 40, 2).astype(np.float32))
    pose = torch.from_numpy(pose6[:6].reshape(1, 6).astype(np.float32))
    with torch.no_grad():
        view_points = adapt_canonical_points_to_view(points, pose)
        pixels = points_to_pixels(
            view_points,
            image_size,
            geometry_scale=geometry_scale,
        )
    return pixels[0].numpy()


def _draw_geometry(image: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    output = image.copy()
    outer = np.rint(pixels[list(OUTER_LIP_ORDER)]).astype(np.int32)
    inner = np.rint(pixels[list(INNER_LIP_ORDER)]).astype(np.int32)
    cv2.polylines(output, [outer], True, (255, 220, 32), 2, cv2.LINE_AA)
    cv2.polylines(output, [inner], True, (32, 180, 255), 2, cv2.LINE_AA)
    for index, point in enumerate(np.rint(pixels).astype(np.int32)):
        color = (80, 240, 80) if index in OUTER_LIP_ORDER else (80, 160, 255)
        cv2.circle(output, tuple(point), 2, color, -1, cv2.LINE_AA)
    return output


def _draw_geometry_panel(
    pixels: np.ndarray,
    pose6: np.ndarray,
    teeth: float,
    size: int,
) -> np.ndarray:
    panel = np.full((size, size, 3), 24, dtype=np.uint8)
    panel = _draw_geometry(panel, pixels)
    yaw, pitch, roll = _pose_angles(pose6)
    lines = (
        f"geometry81: 40x2 + teeth",
        f"teeth: {teeth:.3f}",
        f"yaw:   {yaw:+.2f} deg",
        f"pitch: {pitch:+.2f} deg",
        f"roll:  {roll:+.2f} deg",
    )
    y = 24
    for line in lines:
        cv2.putText(
            panel,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        y += 21
    return panel


def _header(text: str, width: int, height: int) -> np.ndarray:
    header = np.full((height, width, 3), 18, dtype=np.uint8)
    cv2.putText(
        header,
        text,
        (14, height - 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return header


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\LipSyncAnim_HDTF"))
    parser.add_argument("--clip-id", default="Radio15_0")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--panel-size", type=int, default=320)
    parser.add_argument("--geometry-scale", type=float, default=0.6667)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "hdtf_sample_visualization"
        / "preprocessed_examples.png",
    )
    args = parser.parse_args()

    marker_candidates = list(
        (args.data_root / "processed" / "roi_metadata").rglob(
            f"{args.clip_id}/_COMPLETE.json"
        )
    )
    if not marker_candidates:
        raise FileNotFoundError(f"No completed preprocessing marker for {args.clip_id}")
    marker = json.loads(marker_candidates[0].read_text(encoding="utf-8"))
    identity = str(marker["identity"])
    frame_count = int(marker["frame_count"])
    frame_indices = np.linspace(
        0,
        max(0, frame_count - 1),
        min(args.samples, frame_count),
        dtype=np.int32,
    ).tolist()

    video_path = args.data_root / "clips_cfr25" / f"{args.clip_id}.mp4"
    face_root = args.data_root / "processed" / "facial" / args.clip_id
    roi_root = args.data_root / "processed" / "Image" / f"{identity}_roi"
    geometry_root = (
        args.data_root
        / "processed"
        / "frontalized_facial81_with_only_trainsets"
        / args.clip_id
    )
    pose_root = args.data_root / "processed" / "pose" / args.clip_id
    boxes = np.load(marker_candidates[0].parent / "lip_rois.npy")

    columns = (
        "Normalized frame",
        "Stable 512 face + ROI",
        "192 mouth ROI",
        "ROI + geometry81",
        "Geometry / pose6 values",
    )
    panel_size = args.panel_size
    label_height = 38
    rows: list[np.ndarray] = []
    for frame_idx in frame_indices:
        stem = f"{args.clip_id}_f{frame_idx:06d}"
        source = _read_video_frame(video_path, frame_idx)
        face = cv2.imread(str(face_root / f"{stem}.jpg"), cv2.IMREAD_COLOR)
        roi = cv2.imread(str(roi_root / f"{stem}.jpg"), cv2.IMREAD_COLOR)
        if face is None or roi is None:
            raise FileNotFoundError(f"Missing face or ROI image for {stem}")
        geometry81 = np.load(geometry_root / f"{stem}_mask.npy").astype(np.float32)
        pose6 = np.load(pose_root / f"{stem}_mask.npy").astype(np.float32)
        pixels = _geometry_pixels(
            geometry81,
            pose6,
            roi.shape[0],
            args.geometry_scale,
        )

        face_boxed = face.copy()
        x, y, width, height = boxes[frame_idx].tolist()
        cv2.rectangle(
            face_boxed,
            (x, y),
            (x + width - 1, y + height - 1),
            (40, 230, 80),
            3,
            cv2.LINE_AA,
        )
        geometry_overlay = _draw_geometry(roi, pixels)
        geometry_panel = _draw_geometry_panel(
            pixels,
            pose6,
            float(geometry81[80]),
            roi.shape[0],
        )
        panels = [
            _fit_panel(source, panel_size),
            _fit_panel(face_boxed, panel_size),
            _fit_panel(roi, panel_size),
            _fit_panel(geometry_overlay, panel_size),
            _fit_panel(geometry_panel, panel_size),
        ]
        row = cv2.hconcat(panels)
        row_label = _header(
            f"{args.clip_id}   frame {frame_idx:06d}   t={frame_idx / 25.0:.2f}s",
            row.shape[1],
            label_height,
        )
        rows.append(cv2.vconcat([row_label, row]))

    column_header = cv2.hconcat(
        [_header(name, panel_size, 54) for name in columns]
    )
    sheet = cv2.vconcat([column_header, *rows])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet):
        raise RuntimeError(f"Failed to write {args.output}")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "clip_id": args.clip_id,
                "frames": frame_indices,
                "shape": list(sheet.shape),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
