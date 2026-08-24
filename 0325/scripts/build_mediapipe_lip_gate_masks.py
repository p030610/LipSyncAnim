from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from lipsync_postprocess.mouth_removal_diagnostic import detect_mediapipe_lip_hulls


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build tight MediaPipe lip alpha gates from face frames.")
    parser.add_argument("--frame-dir", type=Path, required=True)
    parser.add_argument("--pattern", default="*_draft.png")
    parser.add_argument("--face-landmarker", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dilate", type=int, default=3)
    parser.add_argument("--feather", type=int, default=3)
    return parser.parse_args()


def frame_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(?:^|_)f(\d+)(?:_|\.|$)", path.name, re.IGNORECASE)
    if match is None:
        match = re.match(r"(\d+)", path.name)
    return (int(match.group(1)) if match else 10**9, path.name)


def repair_masks(masks: list[np.ndarray]) -> tuple[list[np.ndarray], list[int]]:
    valid = [index for index, mask in enumerate(masks) if np.any(mask)]
    if not valid:
        raise RuntimeError("MediaPipe failed on every frame")
    repaired = [mask.copy() for mask in masks]
    failed: list[int] = []
    for index, mask in enumerate(masks):
        if np.any(mask):
            continue
        failed.append(index)
        nearest = min(valid, key=lambda candidate: abs(candidate - index))
        repaired[index] = masks[nearest].copy()
    return repaired, failed


def main() -> None:
    args = parse_args()
    paths = sorted(args.frame_dir.resolve().glob(args.pattern), key=frame_key)
    if not paths:
        raise FileNotFoundError(f"No frames matching {args.pattern} under {args.frame_dir}")
    frames = []
    for path in paths:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(path)
        frames.append(frame)
    hulls, detector_failures = detect_mediapipe_lip_hulls(frames, args.face_landmarker.resolve())
    masks, repaired = repair_masks([np.uint8(mask > 0.5) for mask in hulls])

    core_dir = args.output_dir.resolve() / "core"
    soft_dir = args.output_dir.resolve() / "soft"
    core_dir.mkdir(parents=True, exist_ok=True)
    soft_dir.mkdir(parents=True, exist_ok=True)
    radius = max(0, int(args.dilate))
    feather = max(0, int(args.feather))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    for index, core in enumerate(masks):
        support = cv2.dilate(core, kernel) if radius else core.copy()
        soft = support.astype(np.float32)
        if feather:
            size = feather * 2 + 1
            soft = cv2.GaussianBlur(soft, (size, size), max(0.1, feather / 2.0))
            soft /= max(1e-6, float(soft.max()))
        soft[core > 0] = 1.0
        cv2.imwrite(str(core_dir / f"{index:06d}.png"), core * 255)
        cv2.imwrite(str(soft_dir / f"{index:06d}.png"), np.uint8(np.clip(soft, 0, 1) * 255))
    print(f"frames={len(frames)} detector_failures={detector_failures} repaired={repaired}")


if __name__ == "__main__":
    main()
