from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render frame-indexed mouth-mask temporal jump diagnostics.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--size", type=int, default=310)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--crf", type=int, default=16)
    return parser.parse_args()


def load_mask(path: Path, size: int) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 127


def load_frame(path: Path, size: int) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(path)
    return cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)


def mask_metrics(previous: np.ndarray | None, current: np.ndarray) -> tuple[float, float, float]:
    if previous is None:
        return 1.0, 0.0, 0.0
    intersection = int(np.logical_and(previous, current).sum())
    union = int(np.logical_or(previous, current).sum())
    iou = intersection / max(1, union)
    area_delta = abs(int(current.sum()) - int(previous.sum())) / max(1, int(previous.sum()))

    previous_points = cv2.findNonZero(previous.astype(np.uint8))
    current_points = cv2.findNonZero(current.astype(np.uint8))
    if previous_points is None or current_points is None:
        centroid_shift = 0.0
    else:
        previous_center = previous_points[:, 0, :].mean(axis=0)
        current_center = current_points[:, 0, :].mean(axis=0)
        centroid_shift = float(np.linalg.norm(current_center - previous_center))
    return iou, area_delta, centroid_shift


def normalized_mask(mask: np.ndarray, canvas_size: int = 128, content_size: int = 112) -> np.ndarray:
    points = cv2.findNonZero(mask.astype(np.uint8))
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    if points is None:
        return canvas > 0
    x, y, w, h = cv2.boundingRect(points)
    crop = mask[y : y + h, x : x + w].astype(np.uint8)
    scale = min(content_size / max(1, w), content_size / max(1, h))
    width = max(1, int(round(w * scale)))
    height = max(1, int(round(h * scale)))
    resized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_NEAREST)
    left = (canvas_size - width) // 2
    top = (canvas_size - height) // 2
    canvas[top : top + height, left : left + width] = resized
    return canvas > 0


def binary_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = int(np.logical_and(first, second).sum())
    union = int(np.logical_or(first, second).sum())
    return intersection / max(1, union)


def overlay_mask(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    output = frame.copy()
    selected = mask > 0
    tint = np.zeros_like(output)
    tint[:] = (255, 96, 0)
    output[selected] = cv2.addWeighted(output[selected], 0.35, tint[selected], 0.65, 0.0)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, (255, 180, 0), 2, cv2.LINE_AA)
    return output


def make_panel(frame: np.ndarray, label: str) -> np.ndarray:
    header = np.full((28, frame.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(header, label, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([header, frame])


def run_ffmpeg(frame_dir: Path, output: Path, fps: float, crf: int) -> None:
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        f"{fps:.8f}",
        "-i",
        str(frame_dir / "%06d.png"),
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    render_dir = output.parent / (output.stem + "_frames")
    render_dir.mkdir(parents=True, exist_ok=True)

    mask_paths = sorted((run_dir / "masks_erase").glob("frame_*.png"))
    frame_ids = sorted(int(path.stem.rsplit("_", 1)[1]) for path in mask_paths)
    rows: list[dict[str, float | int | bool]] = []
    rendered: dict[int, np.ndarray] = {}
    previous_masks: dict[str, np.ndarray] = {}

    for sequence_index, frame_id in enumerate(frame_ids):
        original = load_frame(run_dir / "frames_original" / f"{sequence_index:06d}.png", args.size)
        cleanplate = load_frame(run_dir / "frames_cleanplate" / f"{sequence_index:06d}.png", args.size)
        masks = {
            "erase": load_mask(run_dir / "masks_erase" / f"frame_{frame_id:04d}.png", args.size),
            "parse": load_mask(run_dir / "masks_roi_gated" / f"frame_{frame_id:04d}.png", args.size),
            "mediapipe": load_mask(run_dir / "masks_mediapipe_lip_hull" / f"frame_{frame_id:04d}.png", args.size),
        }
        erase_iou, area_delta, centroid_shift = mask_metrics(previous_masks.get("erase"), masks["erase"])
        parse_iou, _, _ = mask_metrics(previous_masks.get("parse"), masks["parse"])
        mediapipe_iou, _, _ = mask_metrics(previous_masks.get("mediapipe"), masks["mediapipe"])
        shape_iou = (
            binary_iou(normalized_mask(previous_masks["erase"]), normalized_mask(masks["erase"]))
            if "erase" in previous_masks
            else 1.0
        )
        parse_mediapipe_iou = binary_iou(masks["parse"], masks["mediapipe"])
        jump = sequence_index > 0 and (erase_iou < 0.45 or area_delta > 0.35 or centroid_shift > 14.0)
        jump_score = (1.0 - erase_iou) + min(area_delta, 1.0) * 0.5 + min(centroid_shift / 20.0, 1.0) * 0.5
        if not jump:
            cause = "STABLE"
        elif shape_iou >= 0.80:
            cause = "POSITION/CROP SHIFT"
        elif parse_mediapipe_iou < 0.65:
            cause = "DETECTOR DISAGREEMENT"
        elif shape_iou < 0.75:
            cause = "REAL SHAPE/POSE CHANGE"
        else:
            cause = "MIXED MOTION"

        mask_view = overlay_mask(original, masks["erase"])
        panels = np.hstack(
            [
                make_panel(original, "Original"),
                make_panel(mask_view, "Final erase mask"),
                make_panel(cleanplate, "Telea clean plate"),
            ]
        )
        status_h = 66
        status = np.full((status_h, panels.shape[1], 3), 12, dtype=np.uint8)
        color = (40, 40, 255) if jump else (235, 235, 235)
        cv2.putText(
            status,
            f"FRAME {frame_id:04d}",
            (12, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.86,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            status,
            f"CAUSE: {cause}",
            (205, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.57,
            color,
            2 if jump else 1,
            cv2.LINE_AA,
        )
        cv2.putText(
            status,
            f"raw IoU {erase_iou:.3f}   normalized shape IoU {shape_iou:.3f}   ParseNet/MediaPipe agreement {parse_mediapipe_iou:.3f}   area {area_delta * 100:.1f}%   center {centroid_shift:.1f}px",
            (12, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            color,
            1,
            cv2.LINE_AA,
        )
        rendered_frame = np.vstack([status, panels])
        rendered[frame_id] = rendered_frame
        cv2.imwrite(str(render_dir / f"{sequence_index:06d}.png"), rendered_frame)

        rows.append(
            {
                "frame_id": frame_id,
                "erase_iou_prev": erase_iou,
                "parse_iou_prev": parse_iou,
                "mediapipe_iou_prev": mediapipe_iou,
                "normalized_shape_iou_prev": shape_iou,
                "parse_mediapipe_iou": parse_mediapipe_iou,
                "erase_area_delta": area_delta,
                "erase_centroid_shift_px": centroid_shift,
                "jump_score": jump_score,
                "jump": jump,
                "cause": cause,
            }
        )
        previous_masks = masks

    run_ffmpeg(render_dir, output, args.fps, args.crf)

    csv_path = output.with_name(output.stem + "_metrics.csv")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ranked = sorted(rows[1:], key=lambda row: float(row["jump_score"]), reverse=True)[: max(1, args.top_k)]
    sheet = np.vstack([rendered[int(row["frame_id"])] for row in ranked])
    sheet_path = output.with_name(output.stem + "_top_jumps.jpg")
    cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"video={output}")
    print(f"metrics={csv_path}")
    print(f"sheet={sheet_path}")
    print("top_frames=" + ",".join(str(int(row["frame_id"])) for row in ranked))


if __name__ == "__main__":
    main()
