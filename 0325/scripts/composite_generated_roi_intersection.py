from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paste a generated ROI onto original frames only inside extracted-mask/ROI intersection."
    )
    parser.add_argument("--original-dir", type=Path, required=True)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--extracted-mask-dir", type=Path, required=True)
    parser.add_argument("--roi-mask-dir", type=Path, required=True)
    parser.add_argument("--roi-mask-pattern", default="*.png")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--video-id", default="P1_1")
    parser.add_argument("--inner-feather", type=int, default=2)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--crf", type=int, default=14)
    return parser.parse_args()


def sorted_pngs(directory: Path) -> list[Path]:
    paths = sorted(directory.resolve().glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG files under {directory}")
    return paths


def read_resized(path: Path, size: tuple[int, int], grayscale: bool = False) -> np.ndarray:
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(path)
    interpolation = cv2.INTER_NEAREST if grayscale else cv2.INTER_AREA
    return cv2.resize(image, size, interpolation=interpolation)


def inner_feather_alpha(mask: np.ndarray, radius: int) -> np.ndarray:
    binary = np.uint8(mask > 0)
    if radius <= 0:
        return binary.astype(np.float32)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    alpha = np.clip(distance / max(1.0, float(radius)), 0.0, 1.0)
    return alpha * alpha * (3.0 - 2.0 * alpha)


def composite(source: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    result = source.astype(np.float32) * alpha[..., None]
    result += background.astype(np.float32) * (1.0 - alpha[..., None])
    return np.uint8(np.clip(result, 0, 255))


def overlay(frame: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    result = frame.copy()
    selected = mask > 0
    if not np.any(selected):
        return result
    tint = np.zeros_like(frame)
    tint[:] = color
    result[selected] = cv2.addWeighted(result[selected], 0.42, tint[selected], 0.58, 0.0)
    contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, color, 1, cv2.LINE_AA)
    return result


def add_header(panels: list[np.ndarray], labels: list[str], frame_index: int) -> np.ndarray:
    body = np.hstack(panels)
    width = panels[0].shape[1]
    header = np.full((50, body.shape[1], 3), 14, dtype=np.uint8)
    frame_label = f"FRAME {frame_index:04d}"
    (frame_width, _), _ = cv2.getTextSize(frame_label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
    cv2.putText(
        header,
        frame_label,
        (body.shape[1] - frame_width - 7, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    for index, label in enumerate(labels):
        cv2.putText(
            header,
            label,
            (index * width + 7, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return np.vstack([header, body])


def encode(frames: Path, output: Path, fps: float, crf: int) -> None:
    result = subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-framerate", f"{fps:.8f}",
            "-i", str(frames / "%06d.png"), "-c:v", "libx264", "-preset", "slow",
            "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ],
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def main() -> None:
    args = parse_args()
    originals = sorted_pngs(args.original_dir)
    generated = sorted_pngs(args.generated_dir)
    extracted_masks = sorted_pngs(args.extracted_mask_dir)
    roi_masks = sorted(args.roi_mask_dir.resolve().glob(args.roi_mask_pattern))
    if not roi_masks:
        raise FileNotFoundError(f"No ROI masks matching {args.roi_mask_pattern} under {args.roi_mask_dir}")
    if len({len(originals), len(generated), len(extracted_masks), len(roi_masks)}) != 1:
        raise ValueError(
            "Input count mismatch: "
            f"{len(originals)}, {len(generated)}, {len(extracted_masks)}, {len(roi_masks)}"
        )

    probe = cv2.imread(str(generated[0]), cv2.IMREAD_COLOR)
    if probe is None:
        raise FileNotFoundError(generated[0])
    size = (probe.shape[1], probe.shape[0])

    output_dir = args.output_dir.resolve()
    hard_dir = output_dir / "frames_hard_intersection"
    feather_dir = output_dir / "frames_inner_feather_intersection"
    intersection_dir = output_dir / "masks_extracted_intersect_generated_roi"
    diagnostic_dir = output_dir / "frames_diagnostic"
    for directory in (hard_dir, feather_dir, intersection_dir, diagnostic_dir):
        directory.mkdir(parents=True, exist_ok=True)

    selected = {0, 16, 39, 70, 121, 126, 130, len(originals) - 1}
    selected_rows: list[np.ndarray] = []
    extracted_areas: list[int] = []
    roi_areas: list[int] = []
    intersection_areas: list[int] = []
    for index, paths in enumerate(
        tqdm(zip(originals, generated, extracted_masks, roi_masks), total=len(originals), desc="ROI intersection composite")
    ):
        original_path, generated_path, extracted_path, roi_path = paths
        original = read_resized(original_path, size)
        source = read_resized(generated_path, size)
        extracted = np.uint8(read_resized(extracted_path, size, grayscale=True) > 0)
        roi = np.uint8(read_resized(roi_path, size, grayscale=True) > 0)
        intersection = extracted * roi
        hard = composite(source, original, intersection.astype(np.float32))
        feather_alpha = inner_feather_alpha(intersection, args.inner_feather)
        feathered = composite(source, original, feather_alpha)

        diagnostic = add_header(
            [
                original,
                source,
                overlay(original, extracted, (0, 165, 255)),
                overlay(original, roi, (255, 0, 255)),
                overlay(original, intersection, (0, 255, 255)),
                hard,
                feathered,
            ],
            [
                "Original",
                "GFPGAN generated source",
                "Extracted mask",
                "Generated ROI support",
                "Intersection",
                "Hard intersection paste",
                f"Inner {args.inner_feather}px feather",
            ],
            index,
        )
        extracted_areas.append(int(extracted.sum()))
        roi_areas.append(int(roi.sum()))
        intersection_areas.append(int(intersection.sum()))
        cv2.imwrite(str(hard_dir / f"{index:06d}.png"), hard)
        cv2.imwrite(str(feather_dir / f"{index:06d}.png"), feathered)
        cv2.imwrite(str(intersection_dir / f"{index:06d}.png"), intersection * 255)
        cv2.imwrite(str(diagnostic_dir / f"{index:06d}.png"), diagnostic)
        if index in selected:
            selected_rows.append(diagnostic)

    hard_video = output_dir / f"{args.video_id}_generated_roi_extracted_mask_intersection_hard_h264.mp4"
    feather_video = output_dir / f"{args.video_id}_generated_roi_extracted_mask_intersection_feathered_h264.mp4"
    diagnostic_video = output_dir / f"{args.video_id}_generated_roi_extracted_mask_intersection_diagnostic_h264.mp4"
    figure_path = output_dir / f"{args.video_id}_generated_roi_extracted_mask_intersection_figure.jpg"
    encode(hard_dir, hard_video, args.fps, args.crf)
    encode(feather_dir, feather_video, args.fps, args.crf)
    encode(diagnostic_dir, diagnostic_video, args.fps, args.crf)
    cv2.imwrite(str(figure_path), np.vstack(selected_rows), [cv2.IMWRITE_JPEG_QUALITY, 95])

    summary = {
        "video_id": args.video_id,
        "frames": len(originals),
        "operation": "original + GFPGAN generated source inside extracted_mask AND generated_roi_support",
        "inner_feather": args.inner_feather,
        "mean_extracted_mask_area": float(np.mean(extracted_areas)),
        "mean_generated_roi_area": float(np.mean(roi_areas)),
        "mean_intersection_area": float(np.mean(intersection_areas)),
        "mean_intersection_over_generated_roi": float(
            np.mean(np.asarray(intersection_areas) / np.maximum(1, np.asarray(roi_areas)))
        ),
        "hard_output": str(hard_video),
        "feathered_output": str(feather_video),
        "diagnostic": str(diagnostic_video),
        "figure": str(figure_path),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
