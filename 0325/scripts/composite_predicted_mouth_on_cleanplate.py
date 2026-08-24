from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from lipsync_postprocess.masks import build_feather_alpha
from lipsync_postprocess.mouth_removal_diagnostic import (
    connected_probability_region,
    detect_mediapipe_lip_hulls,
    keep_components_touching_anchor,
    mask_overlay,
)
from lipsync_postprocess.parsing import DEFAULT_FACEXFORMER_ROOT, build_face_parser, parse_lip_masks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Insert a predicted mouth onto an original-mouth clean plate.")
    parser.add_argument("--source-video", type=Path, required=True, help="Aligned predicted/GFPGAN face video.")
    parser.add_argument("--mask-run", type=Path, required=True, help="Original-mouth removal run directory.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parser-backend", choices=("facexformer", "parsenet"), default="facexformer")
    parser.add_argument("--parsing-checkpoint", type=Path, default=None)
    parser.add_argument("--facexformer-root", type=Path, default=DEFAULT_FACEXFORMER_ROOT)
    parser.add_argument("--face-landmarker", type=Path, required=True)
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lip-prob-high", type=float, default=0.55)
    parser.add_argument("--lip-prob-low", type=float, default=0.15)
    parser.add_argument("--insert-dilate-x", type=int, default=1)
    parser.add_argument("--insert-dilate-y", type=int, default=1)
    parser.add_argument("--feather-radius", type=int, default=2)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--size", type=int, default=260)
    parser.add_argument("--crf", type=int, default=14)
    return parser.parse_args()


def read_video(path: Path, size: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA))
    capture.release()
    return frames


def load_sequence(directory: Path, count: int, size: int) -> list[np.ndarray]:
    frames = []
    for index in range(count):
        path = directory / f"{index:06d}.png"
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(path)
        frames.append(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA))
    return frames


def load_erase_masks(directory: Path, count: int, size: int) -> list[np.ndarray]:
    masks = []
    for index in range(count):
        path = directory / f"frame_{index:04d}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(path)
        masks.append(cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255.0)
    return masks


def build_insert_mask(
    probability: np.ndarray,
    landmark_mask: np.ndarray,
    original_erase: np.ndarray,
    high_threshold: float,
    low_threshold: float,
    dilate_x: int,
    dilate_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    gate = np.ones_like(probability, dtype=np.float32)
    connected = connected_probability_region(
        probability,
        gate,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
        min_pixels=8,
    )
    if np.any(landmark_mask > 0.5):
        connected = keep_components_touching_anchor(connected, landmark_mask, radius=2)
        support = np.maximum(connected, (landmark_mask > 0.5).astype(np.uint8))
    else:
        support = connected

    points = cv2.findNonZero(support.astype(np.uint8))
    if points is None:
        fallback = (original_erase > 0.5).astype(np.float32)
        return connected.astype(np.float32), fallback

    core = np.zeros_like(support, dtype=np.uint8)
    cv2.fillConvexPoly(core, cv2.convexHull(points), 1)
    if dilate_x > 0 or dilate_y > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (max(1, dilate_x * 2 + 1), max(1, dilate_y * 2 + 1)),
        )
        core = cv2.dilate(core, kernel)

    # Keep insertion local while allowing a generated mouth slightly wider than the erased original.
    erase_support = (original_erase > 0.5).astype(np.uint8)
    erase_support = cv2.dilate(erase_support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5)))
    core *= erase_support
    return connected.astype(np.float32), core.astype(np.float32)


def encode(frame_dir: Path, output: Path, fps: float, crf: int, audio: Path | None = None) -> None:
    silent = output if audio is None else output.with_name(output.stem + "_silent_tmp.mp4")
    command = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-framerate", f"{fps:.8f}", "-i", str(frame_dir / "%06d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    if audio is None:
        return
    mux = [
        "ffmpeg", "-loglevel", "error", "-y", "-i", str(silent), "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", str(output),
    ]
    result = subprocess.run(mux, text=True, capture_output=True)
    silent.unlink(missing_ok=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_frames = read_video(args.source_video.resolve(), args.size)
    count = len(source_frames)
    if count == 0:
        raise RuntimeError("Source video has no frames.")

    cleanplates = load_sequence(args.mask_run.resolve() / "frames_cleanplate", count, args.size)
    originals = load_sequence(args.mask_run.resolve() / "frames_original", count, args.size)
    erase_masks = load_erase_masks(args.mask_run.resolve() / "masks_erase", count, args.size)

    parser = build_face_parser(
        args.parser_backend,
        args.parsing_checkpoint,
        device=args.device,
        facexformer_root=args.facexformer_root,
    )
    probabilities: list[np.ndarray] = []
    for start in tqdm(range(0, count, args.batch_size), desc=f"Generated {args.parser_backend}"):
        probabilities.extend(
            parse_lip_masks(
                source_frames[start : start + args.batch_size],
                parser,
                min_pixels=1,
                amp=True,
                soft=True,
            )
        )
    landmark_masks, failed_indices = detect_mediapipe_lip_hulls(source_frames, args.face_landmarker.resolve())

    final_dir = output_dir / "frames_final"
    diagnostic_dir = output_dir / "frames_diagnostic"
    insert_mask_dir = output_dir / "masks_insert"
    for directory in (final_dir, diagnostic_dir, insert_mask_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for index in tqdm(range(count), desc="Composite"):
        connected, core = build_insert_mask(
            probabilities[index],
            landmark_masks[index],
            erase_masks[index],
            high_threshold=args.lip_prob_high,
            low_threshold=args.lip_prob_low,
            dilate_x=args.insert_dilate_x,
            dilate_y=args.insert_dilate_y,
        )
        alpha = build_feather_alpha(core, args.feather_radius)[..., None]
        final = np.clip(
            source_frames[index].astype(np.float32) * alpha
            + cleanplates[index].astype(np.float32) * (1.0 - alpha),
            0,
            255,
        ).astype(np.uint8)

        erase_view = mask_overlay(originals[index], erase_masks[index], (255, 128, 0))
        insert_view = mask_overlay(source_frames[index], core, (0, 255, 0))
        diagnostic = np.hstack([originals[index], erase_view, source_frames[index], insert_view, final])
        header = np.full((36, diagnostic.shape[1], 3), 14, dtype=np.uint8)
        labels = ["Original", "Old-mouth erase", "Predicted+GFPGAN", "Generated insert core", "Final"]
        for panel_index, label in enumerate(labels):
            cv2.putText(
                header,
                label,
                (panel_index * args.size + 7, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(header, f"FRAME {index:04d}", (diagnostic.shape[1] - 112, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        diagnostic = np.vstack([header, diagnostic])

        cv2.imwrite(str(final_dir / f"{index:06d}.png"), final)
        cv2.imwrite(str(diagnostic_dir / f"{index:06d}.png"), diagnostic)
        cv2.imwrite(str(insert_mask_dir / f"frame_{index:04d}.png"), (core * 255).astype(np.uint8))

    silent_output = output_dir / "P1_1_predicted_mouth_soft_hybrid_anchorfix_silent_h264.mp4"
    audio_output = output_dir / "P1_1_predicted_mouth_soft_hybrid_anchorfix_with_audio_h264.mp4"
    diagnostic_output = output_dir / "P1_1_predicted_mouth_soft_hybrid_anchorfix_diagnostic_h264.mp4"
    encode(final_dir, silent_output, args.fps, args.crf)
    encode(diagnostic_dir, diagnostic_output, args.fps, args.crf)
    if args.audio is not None:
        encode(final_dir, audio_output, args.fps, args.crf, args.audio.resolve())

    summary = {
        "frames": count,
        "source_video": str(args.source_video.resolve()),
        "mask_run": str(args.mask_run.resolve()),
        "generated_mediapipe_failed_frames": failed_indices,
        "silent_output": str(silent_output),
        "audio_output": str(audio_output) if args.audio is not None else None,
        "diagnostic_output": str(diagnostic_output),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
