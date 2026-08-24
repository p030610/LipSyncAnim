from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lipsync_postprocess.mouth_removal_diagnostic import (  # noqa: E402
    detect_mediapipe_lip_hulls,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a selected HDTF facial sequence for ProPainter."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--frame-start", type=int, required=True)
    parser.add_argument("--frame-count", type=int, required=True)
    parser.add_argument("--face-landmarker", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--mouth-dilate", type=int, default=4)
    return parser.parse_args()


def repair_masks(masks: list[np.ndarray]) -> tuple[list[np.ndarray], list[int]]:
    valid = [index for index, mask in enumerate(masks) if np.any(mask)]
    if not valid:
        raise RuntimeError("MediaPipe failed on every source frame")
    repaired = [mask.copy() for mask in masks]
    failures: list[int] = []
    for index, mask in enumerate(masks):
        if np.any(mask):
            continue
        failures.append(index)
        nearest = min(valid, key=lambda candidate: abs(candidate - index))
        repaired[index] = masks[nearest].copy()
    return repaired, failures


def main() -> None:
    args = parse_args()
    if args.frame_count <= 0:
        raise ValueError("frame-count must be positive")
    source_dir = args.data_root / "processed" / "facial" / args.video_id
    frames: list[np.ndarray] = []
    for offset in tqdm(range(args.frame_count), desc="Read HDTF source faces"):
        frame_index = args.frame_start + offset
        path = source_dir / f"{args.video_id}_f{frame_index:06d}.jpg"
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(path)
        frames.append(
            cv2.resize(frame, (args.size, args.size), interpolation=cv2.INTER_LANCZOS4)
        )

    hulls, detector_failures = detect_mediapipe_lip_hulls(
        frames, args.face_landmarker.resolve()
    )
    hull_masks, repaired_failures = repair_masks(
        [np.uint8(mask > 0.5) for mask in hulls]
    )
    radius = max(0, int(args.mouth_dilate))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)
    )

    output_dir = args.output_dir.resolve()
    frame_dir = output_dir / "frames_original"
    mouth_dir = output_dir / "masks_mouth"
    hull_dir = output_dir / "masks_lip_hull"
    for directory in (frame_dir, mouth_dir, hull_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for index, (frame, hull) in enumerate(zip(frames, hull_masks)):
        mouth = cv2.dilate(hull, kernel) if radius else hull
        cv2.imwrite(str(frame_dir / f"{index:06d}.png"), frame)
        cv2.imwrite(str(hull_dir / f"{index:06d}.png"), hull * 255)
        cv2.imwrite(str(mouth_dir / f"{index:06d}.png"), mouth * 255)

    summary = {
        "video_id": args.video_id,
        "source_frame_start": args.frame_start,
        "source_frame_stop_exclusive": args.frame_start + args.frame_count,
        "frames": args.frame_count,
        "size": args.size,
        "mouth_dilate": radius,
        "mediapipe_detector_failures": detector_failures,
        "repaired_failures": repaired_failures,
        "frame_dir": str(frame_dir),
        "mouth_mask_dir": str(mouth_dir),
        "lip_hull_dir": str(hull_dir),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
