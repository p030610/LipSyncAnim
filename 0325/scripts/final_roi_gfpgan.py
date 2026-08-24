from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from lipsync_postprocess.masks import build_feather_alpha
from lipsync_postprocess.restoration import build_gfpgan, restore_aligned_face_gfpgan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restore the completed mouth composite, then paste its rectangular ROI opaquely onto the original face."
    )
    parser.add_argument("--composite-frames-dir", type=Path, required=True)
    parser.add_argument("--original-frames-dir", type=Path, required=True)
    parser.add_argument("--insert-mask-dir", type=Path, required=True)
    parser.add_argument("--erase-mask-dir", type=Path, required=True)
    parser.add_argument("--source-video", type=Path, required=True, help="Video supplying FPS and optional audio.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--margin-x", type=float, default=0.10)
    parser.add_argument("--margin-top", type=float, default=0.08)
    parser.add_argument("--margin-bottom", type=float, default=0.12)
    parser.add_argument("--bbox-ema", type=float, default=0.65)
    parser.add_argument("--feather-radius", type=int, default=2)
    parser.add_argument("--crf", type=int, default=14)
    return parser.parse_args()


def numbered_paths(directory: Path) -> list[Path]:
    paths = sorted(directory.resolve().glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG files under {directory}")
    return paths


def read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8)


def union_bbox(insert: np.ndarray, erase: np.ndarray) -> np.ndarray:
    points = cv2.findNonZero(np.maximum(insert, erase))
    if points is None:
        raise ValueError("Both insert and erase masks are empty")
    x, y, width, height = cv2.boundingRect(points)
    return np.array([x, y, x + width, y + height], dtype=np.float32)


def expand_bbox(box: np.ndarray, shape: tuple[int, int], args: argparse.Namespace) -> np.ndarray:
    height, width = shape
    x1, y1, x2, y2 = box
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    return np.array(
        [
            max(0.0, x1 - box_width * args.margin_x),
            max(0.0, y1 - box_height * args.margin_top),
            min(float(width), x2 + box_width * args.margin_x),
            min(float(height), y2 + box_height * args.margin_bottom),
        ],
        dtype=np.float32,
    )


def rectangle_mask(shape: tuple[int, int], box: np.ndarray) -> np.ndarray:
    height, width = shape
    x1, y1, x2, y2 = np.rint(box).astype(int)
    x1 = int(np.clip(x1, 0, width - 1))
    y1 = int(np.clip(y1, 0, height - 1))
    x2 = int(np.clip(x2, x1 + 1, width))
    y2 = int(np.clip(y2, y1 + 1, height))
    mask = np.zeros((height, width), dtype=np.float32)
    mask[y1:y2, x1:x2] = 1.0
    return mask


def run(command: list[str]) -> None:
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def probe_fps(video: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate", "-of", "default=nw=1:nk=1", str(video),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    numerator, denominator = result.stdout.strip().split("/")
    return float(numerator) / float(denominator)


def encode(frames: Path, source_video: Path, output: Path, fps: float, crf: int) -> None:
    temporary = output.with_name(output.stem + "_silent_tmp.mp4")
    run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-framerate", f"{fps:.8f}",
            "-i", str(frames / "%06d.png"), "-c:v", "libx264", "-preset", "slow",
            "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
        ]
    )
    run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-i", str(temporary), "-i", str(source_video),
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", str(output),
        ]
    )
    temporary.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    composite_paths = numbered_paths(args.composite_frames_dir)
    original_paths = numbered_paths(args.original_frames_dir)
    insert_paths = numbered_paths(args.insert_mask_dir)
    erase_paths = numbered_paths(args.erase_mask_dir)
    counts = {len(composite_paths), len(original_paths), len(insert_paths), len(erase_paths)}
    if len(counts) != 1:
        raise ValueError(
            f"Input count mismatch: composite={len(composite_paths)}, original={len(original_paths)}, "
            f"insert={len(insert_paths)}, erase={len(erase_paths)}"
        )

    first = cv2.imread(str(composite_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise FileNotFoundError(composite_paths[0])
    shape = first.shape[:2]

    boxes: list[np.ndarray] = []
    previous: np.ndarray | None = None
    for insert_path, erase_path in zip(insert_paths, erase_paths):
        insert = read_mask(insert_path, shape)
        erase = read_mask(erase_path, shape)
        box = expand_bbox(union_bbox(insert, erase), shape, args)
        if previous is not None:
            box = previous * args.bbox_ema + box * (1.0 - args.bbox_ema)
        boxes.append(box)
        previous = box

    output_dir = args.output_dir.resolve()
    final_dir = output_dir / "frames_final"
    diagnostic_dir = output_dir / "frames_diagnostic"
    gfpgan_dir = output_dir / "frames_gfpgan_source"
    roi_mask_dir = output_dir / "masks_roi_rectangle"
    for directory in (final_dir, diagnostic_dir, gfpgan_dir, roi_mask_dir):
        directory.mkdir(parents=True, exist_ok=True)

    gfpgan = build_gfpgan(args.checkpoint_root.resolve())
    for index, (composite_path, original_path, box) in enumerate(
        tqdm(zip(composite_paths, original_paths, boxes), total=len(boxes), desc="Opaque ROI GFPGAN")
    ):
        composite = cv2.imread(str(composite_path), cv2.IMREAD_COLOR)
        original = cv2.imread(str(original_path), cv2.IMREAD_COLOR)
        if composite is None or original is None:
            raise FileNotFoundError(composite_path if composite is None else original_path)
        if original.shape[:2] != shape:
            original = cv2.resize(original, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)

        # GFPGAN sees the completed face, but only its ROI rectangle is used below.
        restored_source = restore_aligned_face_gfpgan(composite, gfpgan)
        rectangle = rectangle_mask(shape, box)
        hard_alpha = rectangle[..., None]
        hard_insert = np.uint8(
            np.clip(restored_source.astype(np.float32) * hard_alpha + original.astype(np.float32) * (1.0 - hard_alpha), 0, 255)
        )
        alpha = build_feather_alpha(rectangle, args.feather_radius)[..., None]
        final = np.uint8(
            np.clip(restored_source.astype(np.float32) * alpha + original.astype(np.float32) * (1.0 - alpha), 0, 255)
        )

        overlay = original.copy()
        x1, y1, x2, y2 = np.rint(box).astype(int)
        cv2.rectangle(overlay, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 255), 1, cv2.LINE_AA)
        diagnostic = np.hstack([original, composite, restored_source, hard_insert, final])
        header = np.full((34, diagnostic.shape[1], 3), 14, dtype=np.uint8)
        labels = ["Original face O", "Lip-core composite", "GFPGAN source", "Opaque ROI insert", "Outer 2px feather"]
        for panel, label in enumerate(labels):
            cv2.putText(header, label, (panel * shape[1] + 7, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(header, f"FRAME {index:04d}", (diagnostic.shape[1] - 105, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)

        cv2.imwrite(str(gfpgan_dir / f"{index:06d}.png"), restored_source)
        cv2.imwrite(str(roi_mask_dir / f"{index:06d}.png"), np.uint8(rectangle * 255))
        cv2.imwrite(str(final_dir / f"{index:06d}.png"), final)
        cv2.imwrite(str(diagnostic_dir / f"{index:06d}.png"), np.vstack([header, diagnostic]))

    source_video = args.source_video.resolve()
    fps = probe_fps(source_video)
    output_video = output_dir / "P1_1_opaque_rectangle_roi_gfpgan_with_audio_h264.mp4"
    diagnostic_video = output_dir / "P1_1_opaque_rectangle_roi_gfpgan_diagnostic_h264.mp4"
    encode(final_dir, source_video, output_video, fps, args.crf)
    encode(diagnostic_dir, source_video, diagnostic_video, fps, args.crf)

    summary = {
        "frames": len(composite_paths),
        "pipeline": [
            "soft-hybrid erase plus opaque generated lip core composite",
            "aligned GFPGAN restoration source",
            "opaque union-mouth ROI rectangle insertion onto original face",
            f"outer-only {args.feather_radius}px feather",
        ],
        "roi_source": "bounding rectangle of union(original erase mask, generated insert mask)",
        "margins": {"x": args.margin_x, "top": args.margin_top, "bottom": args.margin_bottom},
        "bbox_ema": args.bbox_ema,
        "output": str(output_video),
        "diagnostic": str(diagnostic_video),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
