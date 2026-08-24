from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flatten residual expression shading inside a ProPainter clean-plate mask.")
    parser.add_argument("--original-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--propainter-dir", type=Path, required=True)
    parser.add_argument("--audio-video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--harmonic-iterations", type=int, default=240)
    parser.add_argument("--inner-feather", type=int, default=3)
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


def harmonic_fill(frame: np.ndarray, mask: np.ndarray, iterations: int) -> np.ndarray:
    initialized = cv2.inpaint(frame, mask * 255, 7.0, cv2.INPAINT_TELEA).astype(np.float32)
    selected = mask > 0
    for _ in range(max(1, int(iterations))):
        neighbors = cv2.filter2D(
            initialized,
            cv2.CV_32F,
            np.array([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32),
            borderType=cv2.BORDER_REFLECT,
        )
        initialized[selected] = neighbors[selected]
    return np.uint8(np.clip(initialized, 0, 255))


def smooth_cleanplate(propainter: np.ndarray, mask: np.ndarray, harmonic: np.ndarray, inner_feather: int) -> np.ndarray:
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    alpha = np.clip(distance / max(1.0, float(inner_feather)), 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    output = harmonic.astype(np.float32) * alpha[..., None]
    output += propainter.astype(np.float32) * (1.0 - alpha[..., None])
    return np.uint8(np.clip(output, 0, 255))


def overlay(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    alpha = (mask.astype(np.float32) / 255.0)[..., None] * 0.55
    tint = np.zeros_like(frame)
    tint[:, :, 2] = 255
    return np.uint8(np.clip(frame * (1.0 - alpha) + tint * alpha, 0, 255))


def add_header(panels: list[np.ndarray], labels: list[str], frame_index: int) -> np.ndarray:
    body = np.hstack(panels)
    width = panels[0].shape[1]
    header = np.full((34, body.shape[1], 3), 14, dtype=np.uint8)
    for index, label in enumerate(labels):
        cv2.putText(header, label, (index * width + 7, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(header, f"FRAME {frame_index:04d}", (body.shape[1] - 110, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([header, body])


def run(command: list[str]) -> None:
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def encode(frames: Path, audio_video: Path, output: Path, fps: float, crf: int) -> None:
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
            "ffmpeg", "-loglevel", "error", "-y", "-i", str(temporary), "-i", str(audio_video),
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(output),
        ]
    )
    temporary.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    originals = sorted_pngs(args.original_dir)
    masks = sorted_pngs(args.mask_dir)
    propainter_frames = sorted_pngs(args.propainter_dir)
    if len({len(originals), len(masks), len(propainter_frames)}) != 1:
        raise ValueError(f"Input count mismatch: {len(originals)}, {len(masks)}, {len(propainter_frames)}")

    probe = cv2.imread(str(propainter_frames[0]), cv2.IMREAD_COLOR)
    if probe is None:
        raise FileNotFoundError(propainter_frames[0])
    size = (probe.shape[1], probe.shape[0])

    output_dir = args.output_dir.resolve()
    final_dir = output_dir / "frames_smooth_cleanplate"
    diagnostic_dir = output_dir / "frames_diagnostic"
    for directory in (final_dir, diagnostic_dir):
        directory.mkdir(parents=True, exist_ok=True)

    selected = {0, 16, 39, 70, 126}
    selected_rows: list[np.ndarray] = []
    for index, (original_path, mask_path, propainter_path) in enumerate(
        tqdm(zip(originals, masks, propainter_frames), total=len(originals), desc="Smooth ProPainter clean plate")
    ):
        original = read_resized(original_path, size)
        mask = np.uint8(read_resized(mask_path, size, grayscale=True) > 0)
        propainter = read_resized(propainter_path, size)
        harmonic = harmonic_fill(propainter, mask, args.harmonic_iterations)
        cleanplate = smooth_cleanplate(propainter, mask, harmonic, args.inner_feather)
        diagnostic = add_header(
            [original, overlay(original, mask * 255), propainter, harmonic, cleanplate],
            ["Original", "Perioral mask", "ProPainter", "Harmonic skin fill", "Smooth clean plate"],
            index,
        )
        cv2.imwrite(str(final_dir / f"{index:06d}.png"), cleanplate)
        cv2.imwrite(str(diagnostic_dir / f"{index:06d}.png"), diagnostic)
        if index in selected:
            selected_rows.append(diagnostic)

    figure_path = output_dir / "P1_1_propainter_smooth_cleanplate_figure.jpg"
    cv2.imwrite(str(figure_path), np.vstack(selected_rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    output_video = output_dir / "P1_1_propainter_smooth_perioral_cleanplate_with_audio_h264.mp4"
    diagnostic_video = output_dir / "P1_1_propainter_smooth_cleanplate_diagnostic_with_audio_h264.mp4"
    encode(final_dir, args.audio_video.resolve(), output_video, args.fps, args.crf)
    encode(diagnostic_dir, args.audio_video.resolve(), diagnostic_video, args.fps, args.crf)
    summary = {
        "frames": len(originals),
        "completion": "ProPainter initialization followed by harmonic skin interpolation",
        "harmonic_iterations": args.harmonic_iterations,
        "inner_feather": args.inner_feather,
        "output": str(output_video),
        "diagnostic": str(diagnostic_video),
        "figure": str(figure_path),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
