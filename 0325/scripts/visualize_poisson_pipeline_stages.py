from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize raw ROI through true-Poisson mouth compositing.")
    parser.add_argument("--original-dir", type=Path, required=True)
    parser.add_argument("--raw-roi-npy", type=Path, required=True)
    parser.add_argument("--raw-paste-video", type=Path, required=True)
    parser.add_argument("--cleanplate-dir", type=Path, required=True)
    parser.add_argument("--gfpgan-dir", type=Path, required=True)
    parser.add_argument("--core-dir", type=Path, required=True)
    parser.add_argument("--ring-dir", type=Path, required=True)
    parser.add_argument("--poisson-source-dir", type=Path, required=True)
    parser.add_argument("--final-dir", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--crf", type=int, default=14)
    parser.add_argument("--selected", default="0,16,39,70,121,126,130,131")
    return parser.parse_args()


def sorted_images(directory: Path) -> list[Path]:
    paths = sorted(directory.resolve().glob("*.png"))
    if not paths:
        raise FileNotFoundError(directory)
    return paths


def read_image(path: Path, size: tuple[int, int], grayscale: bool = False) -> np.ndarray:
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    if image is None:
        raise FileNotFoundError(path)
    interpolation = cv2.INTER_NEAREST if grayscale else cv2.INTER_AREA
    return cv2.resize(image, size, interpolation=interpolation)


def read_video(path: Path, count: int, size: tuple[int, int]) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path.resolve()))
    frames: list[np.ndarray] = []
    while len(frames) < count:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    capture.release()
    if len(frames) != count:
        raise ValueError(f"Expected {count} frames from {path}, got {len(frames)}")
    return frames


def mask_overlay(image: np.ndarray, core: np.ndarray, ring: np.ndarray) -> np.ndarray:
    result = image.copy()
    for mask, color in ((ring, (255, 128, 0)), (core, (0, 255, 255))):
        selected = mask > 0
        tint = np.zeros_like(result)
        tint[:] = color
        result[selected] = cv2.addWeighted(result[selected], 0.35, tint[selected], 0.65, 0.0)
        contours, _ = cv2.findContours(np.uint8(selected), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, color, 1, cv2.LINE_AA)
    return result


def add_header(panels: list[np.ndarray], labels: list[str], index: int) -> np.ndarray:
    body = np.hstack(panels)
    panel_width = panels[0].shape[1]
    header = np.full((48, body.shape[1], 3), 14, dtype=np.uint8)
    for panel_index, label in enumerate(labels):
        cv2.putText(
            header,
            label,
            (panel_index * panel_width + 7, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    frame_label = f"FRAME {index:04d}"
    (text_width, _), _ = cv2.getTextSize(frame_label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
    cv2.putText(
        header,
        frame_label,
        (body.shape[1] - text_width - 7, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, body])


def main() -> None:
    args = parse_args()
    originals = sorted_images(args.original_dir)
    cleanplates = sorted_images(args.cleanplate_dir)
    gfpgan = sorted_images(args.gfpgan_dir)
    cores = sorted_images(args.core_dir)
    rings = sorted_images(args.ring_dir)
    poisson_sources = sorted_images(args.poisson_source_dir)
    finals = sorted_images(args.final_dir)
    counts = {len(paths) for paths in (originals, cleanplates, gfpgan, cores, rings, poisson_sources, finals)}
    if len(counts) != 1:
        raise ValueError(f"Input count mismatch: {sorted(counts)}")
    count = len(originals)

    probe = cv2.imread(str(originals[0]), cv2.IMREAD_COLOR)
    if probe is None:
        raise FileNotFoundError(originals[0])
    size = (probe.shape[1], probe.shape[0])
    raw_roi = np.load(args.raw_roi_npy.resolve())
    if len(raw_roi) != count:
        raise ValueError(f"Expected {count} raw ROI frames, got {len(raw_roi)}")
    raw_pastes = read_video(args.raw_paste_video, count, size)

    output_dir = args.output_dir.resolve()
    frame_dir = output_dir / "frames_raw_roi_to_true_poisson"
    frame_dir.mkdir(parents=True, exist_ok=True)
    selected = {int(value.strip()) for value in args.selected.split(",") if value.strip()}
    selected_rows: list[np.ndarray] = []
    labels = [
        "Original",
        "Raw predicted ROI",
        "Raw ROI pasted",
        "ProPainter clean plate",
        "GFPGAN source",
        "Core + Poisson ring",
        "RGB Poisson ring",
        "Final composite",
    ]

    for index in range(count):
        roi = raw_roi[index]
        if np.issubdtype(roi.dtype, np.floating):
            roi = np.uint8(np.clip(roi * 255.0, 0, 255))
        else:
            roi = np.uint8(roi)
        roi = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR)
        roi = cv2.resize(roi, size, interpolation=cv2.INTER_CUBIC)
        original = read_image(originals[index], size)
        cleanplate = read_image(cleanplates[index], size)
        restored = read_image(gfpgan[index], size)
        core = read_image(cores[index], size, grayscale=True)
        ring = read_image(rings[index], size, grayscale=True)
        poisson = read_image(poisson_sources[index], size)
        final = read_image(finals[index], size)
        row = add_header(
            [
                original,
                roi,
                raw_pastes[index],
                cleanplate,
                restored,
                mask_overlay(restored, core, ring),
                poisson,
                final,
            ],
            labels,
            index,
        )
        cv2.imwrite(str(frame_dir / f"{index:06d}.png"), row)
        if index in selected:
            selected_rows.append(row)

    silent = output_dir / "P5_56_raw_roi_to_true_poisson_process_h264.mp4"
    with_audio = output_dir / "P5_56_raw_roi_to_true_poisson_process_with_audio_h264.mp4"
    figure = output_dir / "P5_56_raw_roi_to_true_poisson_process_sheet.jpg"
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-framerate", f"{args.fps:.8f}",
            "-i", str(frame_dir / "%06d.png"), "-c:v", "libx264", "-preset", "slow",
            "-crf", str(args.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent),
        ],
        check=True,
    )
    duration = count / args.fps
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-i", str(silent), "-i", str(args.audio.resolve()),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", "apad", "-c:a", "aac",
            "-b:a", "192k", "-t", f"{duration:.8f}", "-movflags", "+faststart", str(with_audio),
        ],
        check=True,
    )
    cv2.imwrite(str(figure), np.vstack(selected_rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(figure)
    print(with_audio)


if __name__ == "__main__":
    main()
