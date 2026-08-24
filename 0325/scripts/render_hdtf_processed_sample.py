from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pose_aware_roi_generator.geometry import (  # noqa: E402
    canonical_points_to_roi_pixels,
)
from pose_aware_roi_generator.rasterizer import (  # noqa: E402
    INNER_LIP_ORDER,
    OUTER_LIP_ORDER,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a 2x2 HDTF preprocessing QA sample."
    )
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\LipSyncAnim_HDTF"))
    parser.add_argument("--clip-id", default="BobCasey1_0")
    parser.add_argument(
        "--out",
        type=Path,
        default=(
            PROJECT_ROOT
            / "0325"
            / "runs"
            / "hdtf_processed_samples"
            / "BobCasey1_0_processed_qa_h264.mp4"
        ),
    )
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="veryfast")
    return parser.parse_args()


def find_single(root: Path, pattern: str) -> Path:
    matches = sorted(root.rglob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one match for {pattern!r} under {root}, got {len(matches)}"
        )
    return matches[0]


def fit_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized_width = max(1, int(round(image.shape[1] * scale)))
    resized_height = max(1, int(round(image.shape[0] * scale)))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )
    x = (width - resized_width) // 2
    y = (height - resized_height) // 2
    canvas[y : y + resized_height, x : x + resized_width] = resized
    return canvas


def make_panel(
    image: np.ndarray,
    title: str,
    detail: str,
    width: int = 640,
    height: int = 360,
) -> np.ndarray:
    header = 42
    panel = np.full((height, width, 3), 18, dtype=np.uint8)
    panel[header:] = fit_image(image, width, height - header)
    cv2.putText(
        panel,
        title,
        (12, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        detail,
        (12, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (180, 195, 210),
        1,
        cv2.LINE_AA,
    )
    return panel


def draw_geometry(
    roi: np.ndarray,
    direct: np.ndarray,
    exact: np.ndarray,
) -> np.ndarray:
    output = roi.copy()
    for points, color, thickness in (
        (direct, (70, 230, 70), 3),
        (exact, (255, 190, 40), 1),
    ):
        rounded = np.rint(points).astype(np.int32)
        for order in (OUTER_LIP_ORDER, INNER_LIP_ORDER):
            contour = rounded[np.asarray(order, dtype=np.int32)]
            cv2.polylines(
                output,
                [contour],
                True,
                color,
                thickness,
                cv2.LINE_AA,
            )
    return output


def main() -> None:
    args = parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg was not found on PATH")

    processed = args.data_root / "processed"
    identity = args.clip_id.rsplit("_", 1)[0]
    metadata_dir = (
        processed
        / "roi_metadata"
        / f"{identity}_roi"
        / args.clip_id
    )
    roi_dir = processed / "Image" / f"{identity}_roi"
    face_dir = processed / "facial" / args.clip_id
    geometry_dir = (
        processed
        / "frontalized_facial81_with_only_trainsets"
        / args.clip_id
    )
    source_video = args.data_root / "clips_cfr25" / f"{args.clip_id}.mp4"
    audio_path = (
        args.data_root
        / "raw"
        / "audio"
        / f"{identity}_16khz"
        / f"{args.clip_id}.wav"
    )

    geometry_paths = sorted(geometry_dir.glob(f"{args.clip_id}_f*_mask.npy"))
    geometry = np.stack(
        [np.load(path).astype(np.float32).reshape(-1) for path in geometry_paths]
    )
    direct = np.load(metadata_dir / "lip_landmarks_roi.npy").astype(np.float32)
    alignment5 = np.load(metadata_dir / "mouth_alignment5.npy").astype(np.float32)
    canonical = torch.from_numpy(geometry[:, :80].reshape(-1, 40, 2))
    exact = canonical_points_to_roi_pixels(
        canonical,
        torch.from_numpy(alignment5),
    ).numpy()
    rmse = np.sqrt(np.mean((exact - direct) ** 2, axis=(1, 2)))

    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open source video: {source_video}")
    decoded_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    length = min(len(geometry), len(direct), len(alignment5), decoded_frames)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x720",
        "-r",
        str(args.fps),
        "-i",
        "pipe:0",
    ]
    if audio_path.exists():
        command.extend(["-i", str(audio_path)])
    command.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            args.preset,
            "-crf",
            str(args.crf),
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if audio_path.exists():
        command.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    command.extend(["-movflags", "+faststart", str(args.out)])

    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    written = 0
    try:
        for frame_idx in range(length):
            ok, original = capture.read()
            if not ok:
                break
            face_path = face_dir / f"{args.clip_id}_f{frame_idx:06d}.jpg"
            roi_path = roi_dir / f"{args.clip_id}_f{frame_idx:06d}.jpg"
            face = cv2.imread(str(face_path), cv2.IMREAD_COLOR)
            roi = cv2.imread(str(roi_path), cv2.IMREAD_COLOR)
            if face is None or roi is None:
                raise FileNotFoundError(
                    f"Missing processed frame {frame_idx}: {face_path}, {roi_path}"
                )
            overlay = draw_geometry(roi, direct[frame_idx], exact[frame_idx])
            frame_label = f"frame {frame_idx:06d}"
            top = np.concatenate(
                [
                    make_panel(original, "Normalized source", frame_label),
                    make_panel(face, "Stable face crop", "512x512"),
                ],
                axis=1,
            )
            bottom = np.concatenate(
                [
                    make_panel(roi, "Mouth ROI", "192x192 target"),
                    make_panel(
                        overlay,
                        "ROI geometry QA",
                        f"direct green / exact cyan  RMSE {rmse[frame_idx]:.6f}px",
                    ),
                ],
                axis=1,
            )
            process.stdin.write(np.concatenate([top, bottom], axis=0).tobytes())
            written += 1
    finally:
        capture.release()
        process.stdin.close()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {return_code}")

    summary = {
        "clip_id": args.clip_id,
        "frames": written,
        "fps": args.fps,
        "duration_seconds": written / args.fps,
        "audio": str(audio_path) if audio_path.exists() else None,
        "exact_rmse_mean_px": float(rmse[:written].mean()),
        "exact_rmse_max_px": float(rmse[:written].max()),
        "output": str(args.out),
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
