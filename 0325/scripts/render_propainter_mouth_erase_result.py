from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render ProPainter mouth-erasure footage and diagnostics.")
    parser.add_argument("--original-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--inpaint-dir", type=Path, required=True)
    parser.add_argument("--audio-video", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--video-id", default="P1_1")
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


def mask_overlay(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    alpha = (mask.astype(np.float32) / 255.0)[..., None] * 0.55
    color = np.zeros_like(frame)
    color[:, :, 2] = 255
    return np.uint8(np.clip(frame * (1.0 - alpha) + color * alpha, 0, 255))


def run(command: list[str]) -> None:
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def encode(frames: Path, audio_video: Path | None, output: Path, fps: float, crf: int) -> None:
    video_target = output if audio_video is None else output.with_name(output.stem + "_silent_tmp.mp4")
    run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-framerate", f"{fps:.8f}",
            "-i", str(frames / "%06d.png"), "-c:v", "libx264", "-preset", "slow",
            "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video_target),
        ]
    )
    if audio_video is None:
        return
    run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-i", str(video_target), "-i", str(audio_video),
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(output),
        ]
    )
    video_target.unlink(missing_ok=True)


def add_header(panels: list[np.ndarray], labels: list[str], frame_index: int) -> np.ndarray:
    panel_width = panels[0].shape[1]
    body = np.hstack(panels)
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
            (index * panel_width + 7, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return np.vstack([header, body])


def main() -> None:
    args = parse_args()
    originals = sorted_pngs(args.original_dir)
    masks = sorted_pngs(args.mask_dir)
    inpaints = sorted_pngs(args.inpaint_dir)
    if len({len(originals), len(masks), len(inpaints)}) != 1:
        raise ValueError(f"Input count mismatch: {len(originals)}, {len(masks)}, {len(inpaints)}")

    probe = cv2.imread(str(inpaints[0]), cv2.IMREAD_COLOR)
    if probe is None:
        raise FileNotFoundError(inpaints[0])
    size = (probe.shape[1], probe.shape[0])

    output_dir = args.output_dir.resolve()
    footage_dir = output_dir / "frames_erase"
    diagnostic_dir = output_dir / "frames_diagnostic"
    for directory in (footage_dir, diagnostic_dir):
        directory.mkdir(parents=True, exist_ok=True)

    selected = {0, 16, 39, 70, 121, 126, 130, len(inpaints) - 1}
    selected_rows: list[np.ndarray] = []
    outside_errors: list[float] = []
    for index, (original_path, mask_path, inpaint_path) in enumerate(
        tqdm(zip(originals, masks, inpaints), total=len(inpaints), desc="Render ProPainter erase")
    ):
        original = read_resized(original_path, size)
        mask = read_resized(mask_path, size, grayscale=True)
        mask = np.uint8(mask > 0) * 255
        inpaint = read_resized(inpaint_path, size)
        overlay = mask_overlay(original, mask)
        masked_input = original.copy()
        masked_input[mask > 0] = 0
        diagnostic = add_header(
            [original, overlay, masked_input, inpaint],
            ["Original face", "Extracted mouth mask", "Masked input", "ProPainter erase"],
            index,
        )

        outside = mask == 0
        outside_errors.append(float(np.abs(original.astype(np.float32) - inpaint.astype(np.float32))[outside].mean()))
        cv2.imwrite(str(footage_dir / f"{index:06d}.png"), inpaint)
        cv2.imwrite(str(diagnostic_dir / f"{index:06d}.png"), diagnostic)
        if index in selected:
            selected_rows.append(diagnostic)

    figure = np.vstack(selected_rows)
    figure_path = output_dir / f"{args.video_id}_propainter_mouth_erase_process_figure.jpg"
    cv2.imwrite(str(figure_path), figure, [cv2.IMWRITE_JPEG_QUALITY, 95])

    audio_video = args.audio_video.resolve() if args.audio_video is not None else None
    audio_suffix = "_with_audio" if audio_video is not None else ""
    footage_video = output_dir / f"{args.video_id}_propainter_mouth_erased{audio_suffix}_h264.mp4"
    diagnostic_video = output_dir / f"{args.video_id}_original_mask_propainter_erase_diagnostic{audio_suffix}_h264.mp4"
    encode(footage_dir, audio_video, footage_video, args.fps, args.crf)
    encode(diagnostic_dir, audio_video, diagnostic_video, args.fps, args.crf)

    summary = {
        "frames": len(inpaints),
        "video_id": args.video_id,
        "mask": "corner/face union clipped by the inverse dilated MediaPipe nose hull",
        "propainter_mask_dilation": 0,
        "outside_mask_mae_0_255": float(np.mean(outside_errors)),
        "footage": str(footage_video),
        "diagnostic": str(diagnostic_video),
        "figure": str(figure_path),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
