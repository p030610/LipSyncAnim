from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


FRAME_RE = re.compile(r"crop_f(?P<frame>\d+)_p\d+_mask\.(jpg|jpeg|png)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare aligned original, clean-plate, and baseline frames for a green-fixed compositor run."
    )
    parser.add_argument("--face-root", type=Path, required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--cleanplate-dir", type=Path, required=True)
    parser.add_argument("--erase-mask-dir", type=Path, required=True)
    parser.add_argument("--baseline-video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=260)
    parser.add_argument("--mask-feather", type=int, default=2)
    parser.add_argument(
        "--cleanplate-green-guard",
        action="store_true",
        help="Replace green chroma inherited by an old clean plate with pixels from the repaired original.",
    )
    parser.add_argument("--green-excess-min", type=float, default=12.0)
    parser.add_argument("--green-excess-delta", type=float, default=12.0)
    parser.add_argument("--green-guard-dilate", type=int, default=2)
    return parser.parse_args()


def frame_index(path: Path) -> int:
    match = FRAME_RE.match(path.name)
    if match is None:
        raise ValueError(path)
    return int(match.group("frame"))


def read(path: Path, size: int, grayscale: bool = False) -> np.ndarray:
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(path)
    interpolation = cv2.INTER_NEAREST if grayscale else cv2.INTER_AREA
    return cv2.resize(image, (size, size), interpolation=interpolation)


def read_video(path: Path, count: int, size: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < count:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA))
    capture.release()
    if len(frames) != count:
        raise ValueError(f"Expected {count} baseline frames, got {len(frames)}")
    return frames


def remove_inherited_cleanplate_green(
    cleanplate: np.ndarray,
    original: np.ndarray,
    erase_mask: np.ndarray,
    excess_minimum: float,
    excess_delta: float,
    dilate_radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    clean = cleanplate.astype(np.float32)
    source = original.astype(np.float32)
    clean_excess = clean[..., 1] - 0.5 * (clean[..., 0] + clean[..., 2])
    source_excess = source[..., 1] - 0.5 * (source[..., 0] + source[..., 2])
    strong = np.uint8(
        (erase_mask > 0.05)
        & (clean[..., 1] >= 90.0)
        & (clean_excess >= float(excess_minimum))
        & ((clean_excess - source_excess) >= float(excess_delta))
    )
    weak = np.uint8(
        (erase_mask > 0.01)
        & (clean[..., 1] >= 70.0)
        & (clean_excess >= max(2.0, float(excess_minimum) * 0.25))
        & ((clean_excess - source_excess) >= max(4.0, float(excess_delta) * 0.4))
    )
    suspicious = np.zeros_like(strong)
    if np.any(strong):
        count, labels = cv2.connectedComponents(weak, connectivity=8)
        selected_labels = np.unique(labels[strong > 0])
        for label in selected_labels:
            if 0 < label < count:
                suspicious[labels == label] = 1
    if dilate_radius > 0 and np.any(suspicious):
        radius = int(dilate_radius)
        # The encoded bbox halo is a long, low-saturation horizontal/vertical
        # streak. Extend farther along the line so gaps between strong chroma
        # samples cannot leave visible fragments behind.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 32 + 1, radius * 2 + 1))
        suspicious = cv2.dilate(suspicious, kernel)
        suspicious = suspicious * np.uint8(erase_mask > 0.01)
    if not np.any(suspicious):
        return cleanplate, suspicious

    alpha = cv2.GaussianBlur(suspicious.astype(np.float32), (0, 0), sigmaX=0.8, sigmaY=0.8)
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    repaired = clean * (1.0 - alpha) + source * alpha
    return np.uint8(np.clip(repaired, 0, 255)), suspicious


def main() -> None:
    args = parse_args()
    original_paths = sorted(
        (path for path in (args.face_root / args.video_id / "original").glob("*") if FRAME_RE.match(path.name)),
        key=frame_index,
    )
    cleanplate_paths = sorted(args.cleanplate_dir.glob("*.png"))
    mask_paths = sorted(args.erase_mask_dir.glob("*.png"))
    if len({len(original_paths), len(cleanplate_paths), len(mask_paths)}) != 1:
        raise ValueError(
            f"Count mismatch: original={len(original_paths)} cleanplate={len(cleanplate_paths)} mask={len(mask_paths)}"
        )
    baselines = read_video(args.baseline_video, len(original_paths), args.size)

    original_dir = args.output_dir / "frames_original"
    clean_dir = args.output_dir / "frames_cleanplate"
    baseline_dir = args.output_dir / "frames_baseline"
    green_guard_dir = args.output_dir / "cleanplate_green_guard_masks"
    directories = [original_dir, clean_dir, baseline_dir]
    if args.cleanplate_green_guard:
        directories.append(green_guard_dir)
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    guarded_pixels = 0
    guarded_frames = 0
    for index, (original_path, cleanplate_path, mask_path, baseline) in enumerate(
        tqdm(
            zip(original_paths, cleanplate_paths, mask_paths, baselines),
            total=len(original_paths),
            desc="Prepare green-fixed compositor inputs",
        )
    ):
        original = read(original_path, args.size)
        old_cleanplate = read(cleanplate_path, args.size)
        mask = np.float32(read(mask_path, args.size, grayscale=True) > 0)
        if args.cleanplate_green_guard:
            old_cleanplate, green_guard = remove_inherited_cleanplate_green(
                old_cleanplate,
                original,
                mask,
                args.green_excess_min,
                args.green_excess_delta,
                args.green_guard_dilate,
            )
            count = int(np.count_nonzero(green_guard))
            guarded_pixels += count
            guarded_frames += int(count > 0)
            cv2.imwrite(str(green_guard_dir / f"{index:06d}.png"), green_guard * 255)
        if args.mask_feather > 0:
            sigma = max(0.1, float(args.mask_feather))
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
            mask = np.clip(mask, 0.0, 1.0)
        cleanplate = np.uint8(
            np.clip(
                old_cleanplate.astype(np.float32) * mask[..., None]
                + original.astype(np.float32) * (1.0 - mask[..., None]),
                0,
                255,
            )
        )
        cv2.imwrite(str(original_dir / f"{index:06d}.png"), original)
        cv2.imwrite(str(clean_dir / f"{index:06d}.png"), cleanplate)
        cv2.imwrite(str(baseline_dir / f"{index:06d}.png"), baseline)

    print(f"frames={len(original_paths)}")
    print(f"original_dir={original_dir.resolve()}")
    print(f"cleanplate_dir={clean_dir.resolve()}")
    print(f"baseline_dir={baseline_dir.resolve()}")
    if args.cleanplate_green_guard:
        print(f"green_guard_frames={guarded_frames}")
        print(f"green_guard_pixels={guarded_pixels}")


if __name__ == "__main__":
    main()
