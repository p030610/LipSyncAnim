from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare skin-constrained harmonic clean-plate masks.")
    parser.add_argument("--original-dir", type=Path, required=True)
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--full-lower-dir", type=Path, required=True)
    parser.add_argument("--audio-video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--crf", type=int, default=14)
    return parser.parse_args()


def sorted_pngs(directory: Path) -> list[Path]:
    paths = sorted(directory.resolve().glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG files under {directory}")
    return paths


def read_resized(path: Path, size: tuple[int, int]) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(path)
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def add_header(panels: list[np.ndarray], labels: list[str], frame_index: int) -> np.ndarray:
    panel_width = panels[0].shape[1]
    body = np.hstack(panels)
    header = np.full((34, body.shape[1], 3), 14, dtype=np.uint8)
    for index, label in enumerate(labels):
        cv2.putText(
            header,
            label,
            (index * panel_width + 7, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        header,
        f"FRAME {frame_index:04d}",
        (body.shape[1] - 110, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, body])


def run(command: list[str]) -> None:
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def encode(frames: Path, audio_video: Path, output: Path, fps: float, crf: int) -> None:
    silent = output.with_name(output.stem + "_silent_tmp.mp4")
    run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-framerate", f"{fps:.8f}",
            "-i", str(frames / "%06d.png"), "-c:v", "libx264", "-preset", "slow",
            "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent),
        ]
    )
    run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-i", str(silent), "-i", str(audio_video),
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(output),
        ]
    )
    silent.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    originals = sorted_pngs(args.original_dir)
    local_frames = sorted_pngs(args.local_dir)
    full_frames = sorted_pngs(args.full_lower_dir)
    if len({len(originals), len(local_frames), len(full_frames)}) != 1:
        raise ValueError(
            f"Input count mismatch: original={len(originals)}, local={len(local_frames)}, "
            f"full_lower={len(full_frames)}"
        )

    probe = cv2.imread(str(local_frames[0]), cv2.IMREAD_COLOR)
    if probe is None:
        raise FileNotFoundError(local_frames[0])
    size = (probe.shape[1], probe.shape[0])

    output_dir = args.output_dir.resolve()
    frame_dir = output_dir / "frames_comparison"
    frame_dir.mkdir(parents=True, exist_ok=True)
    selected = {0, 16, 39, 70, 126}
    selected_rows: list[np.ndarray] = []

    triples = zip(originals, local_frames, full_frames)
    for index, (original_path, local_path, full_path) in enumerate(
        tqdm(triples, total=len(originals), desc="Render skin-constrained comparison")
    ):
        row = add_header(
            [
                read_resized(original_path, size),
                read_resized(local_path, size),
                read_resized(full_path, size),
            ],
            ["Original", "Local: extended mask x skin", "Full: face below nose"],
            index,
        )
        cv2.imwrite(str(frame_dir / f"{index:06d}.png"), row)
        if index in selected:
            selected_rows.append(row)

    figure = output_dir / "P1_1_skin_constrained_cleanplate_comparison_figure.jpg"
    cv2.imwrite(str(figure), np.vstack(selected_rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    video = output_dir / "P1_1_original_vs_local_skin_vs_full_lower_face_with_audio_h264.mp4"
    encode(frame_dir, args.audio_video.resolve(), video, args.fps, args.crf)

    summary = {
        "frames": len(originals),
        "panels": ["original", "corner-extended perioral mask intersected with safe face support", "safe face support below nose"],
        "video": str(video),
        "figure": str(figure),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
