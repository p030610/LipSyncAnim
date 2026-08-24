from __future__ import annotations

import argparse
import json
import re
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

from face_ai_blender.infer import mux_audio, write_video  # noqa: E402


FRAME_RE = re.compile(r"crop_f(?P<frame>\d+)_p\d+_mask\.(?:jpg|npy)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Cross-drive an existing animation face with predicted human-audio "
            "geometry, the frontal2d V8 ROI generator, Face AI Blender, and GFPGAN."
        )
    )
    parser.add_argument("--source-clip", default="P1_1")
    parser.add_argument(
        "--animation-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim\data\processed"),
    )
    parser.add_argument(
        "--driver-run",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "hdtf_cross_audio_debfischer_by_debbiedingell_epoch19",
    )
    parser.add_argument(
        "--driver-video",
        type=Path,
        default=Path(r"D:\LipSyncAnim_HDTF\clips_cfr25\DebbieDingell0_0.mp4"),
    )
    parser.add_argument("--driver-clip", default="DebbieDingell0_0")
    parser.add_argument("--driver-frame-start", type=int, default=3900)
    parser.add_argument(
        "--driver-audio-features",
        type=Path,
        default=Path(
            r"C:\LipSyncAnim_HDTF_ProbeData\processed\features_layer6"
            r"\DebbieDingell0_16khz\DebbieDingell0_0_c.npy"
        ),
    )
    parser.add_argument(
        "--roi-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "pose_aware_roi_generator_v8_hdtf_frontal2d_v2"
        / "checkpoint_best.pth",
    )
    parser.add_argument(
        "--face-blender-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "face_ai_blender_v1"
        / "best.pt",
    )
    parser.add_argument(
        "--gfpgan-checkpoint-root",
        type=Path,
        default=Path(r"C:\VideoRetalking\checkpoints"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "animation_cross_audio_p1_1_by_debbiedingell_epoch19",
    )
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--reference-seed", type=int, default=325)
    parser.add_argument("--roi-batch-size", type=int, default=8)
    parser.add_argument("--alignment-cx", type=float, default=96.0)
    parser.add_argument("--alignment-cy", type=float, default=82.0)
    parser.add_argument("--alignment-scale", type=float, default=129.0)
    parser.add_argument("--alignment-angle-deg", type=float, default=0.0)
    parser.add_argument("--skip-gfpgan", action="store_true")
    return parser.parse_args()


def run(command: list[str], env: dict[str, str] | None = None) -> None:
    print("$ " + " ".join(command), flush=True)
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"Command failed with exit code {completed.returncode}: "
            + " ".join(command)
        )


def frame_index(path: Path) -> int:
    match = FRAME_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unsupported animation frame name: {path.name}")
    return int(match.group("frame"))


def indexed_files(directory: Path, suffix: str) -> list[Path]:
    paths = [
        path
        for path in directory.glob(f"*{suffix}")
        if FRAME_RE.match(path.name)
    ]
    return sorted(paths, key=lambda path: (frame_index(path), path.name))


def load_checkpoint_metadata(path: Path) -> dict[str, object]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "epoch": int(payload.get("epoch", -1)),
        "metrics": payload.get("metrics", payload.get("val_metrics", {})),
    }


def build_animation_projection63(
    frame_count: int,
    cx: float,
    cy: float,
    scale: float,
    angle_degrees: float,
) -> tuple[np.ndarray, np.ndarray]:
    angle = np.deg2rad(float(angle_degrees))
    sine = float(np.sin(angle))
    cosine = float(np.cos(angle))
    alignment5 = np.asarray(
        [cx, cy, scale, sine, cosine],
        dtype=np.float32,
    )

    # Identity 3D camera plus this affine is exactly equivalent to alignment5:
    # [x, y] -> center + scale * R(angle) * [x, y].
    affine = np.asarray(
        [
            [scale * cosine, -scale * sine, cx],
            [scale * sine, scale * cosine, cy],
        ],
        dtype=np.float32,
    )
    projection = np.concatenate(
        [
            np.eye(3, dtype=np.float32).reshape(-1),
            np.zeros(3, dtype=np.float32),
            np.asarray([0.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32),
            np.zeros(40, dtype=np.float32),
            affine.reshape(-1),
        ]
    ).astype(np.float32)
    if projection.shape != (63,):
        raise RuntimeError(f"Invalid animation projection shape: {projection.shape}")
    return (
        np.repeat(projection[None], frame_count, axis=0),
        np.repeat(alignment5[None], frame_count, axis=0),
    )


def load_source_pose(pose_dir: Path, frame_ids: list[int]) -> np.ndarray:
    pose_paths = indexed_files(pose_dir, ".npy")
    pose_map = {frame_index(path): path for path in pose_paths}
    missing = [value for value in frame_ids if value not in pose_map]
    if missing:
        raise FileNotFoundError(
            f"Missing animation pose frames: {missing[:10]} (total={len(missing)})"
        )
    return np.stack(
        [np.load(pose_map[value]).astype(np.float32)[:6] for value in frame_ids]
    )


def load_rgb_frames(paths: list[Path]) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return frames


def probe_video(path: Path) -> dict[str, object]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,codec_type,width,height,pix_fmt,sample_rate,channels,nb_read_frames",
            "-show_entries",
            "format=duration,size",
            "-of",
            "json",
            str(path),
        ],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(completed.stdout)


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    inputs_dir = out_dir / "inputs"
    render_dir = out_dir / "roi_render"
    face_dir = out_dir / "face_ai_blender"
    outputs_dir = out_dir / "outputs"
    for directory in (inputs_dir, render_dir, face_dir, outputs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    driver_geometry_path = (
        args.driver_run.resolve() / "inputs" / "predicted_driver_geometry81.npy"
    )
    driver_audio_path = (
        args.driver_run.resolve() / "inputs" / "driver_audio_segment.wav"
    )
    required = [
        driver_geometry_path,
        driver_audio_path,
        args.driver_audio_features,
        args.roi_checkpoint,
        args.face_blender_checkpoint,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    face_root = args.animation_root.resolve() / "masked_landmark_out"
    original_dir = face_root / args.source_clip / "original"
    original_paths = indexed_files(original_dir, ".jpg")
    if not original_paths:
        raise RuntimeError(f"No animation frames found under {original_dir}")
    frame_count = len(original_paths)
    if args.max_frames > 0:
        frame_count = min(frame_count, int(args.max_frames))
        original_paths = original_paths[:frame_count]
    frame_ids = [frame_index(path) for path in original_paths]

    driver_geometry = np.load(driver_geometry_path).astype(np.float32)
    if len(driver_geometry) < frame_count:
        raise ValueError(
            f"Driver geometry has {len(driver_geometry)} frames, "
            f"but animation requires {frame_count}"
        )
    driver_geometry = driver_geometry[:frame_count]
    source_pose = load_source_pose(
        args.animation_root.resolve() / "pose" / args.source_clip,
        frame_ids,
    )
    projection63, alignment5 = build_animation_projection63(
        frame_count,
        args.alignment_cx,
        args.alignment_cy,
        args.alignment_scale,
        args.alignment_angle_deg,
    )

    geometry_out = inputs_dir / "predicted_driver_geometry81.npy"
    pose_out = inputs_dir / "source_pose6.npy"
    projection_out = inputs_dir / "animation_projection63.npy"
    alignment_out = inputs_dir / "animation_alignment5.npy"
    np.save(geometry_out, driver_geometry)
    np.save(pose_out, source_pose)
    np.save(projection_out, projection63)
    np.save(alignment_out, alignment5)

    duration = frame_count / float(args.fps)
    audio_out = inputs_dir / "driver_audio_segment.wav"
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(driver_audio_path),
            "-t",
            f"{duration:.8f}",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(audio_out),
        ]
    )

    source_silent = outputs_dir / "animation_source_silent_h264.mp4"
    source_audio = outputs_dir / "animation_source_with_driver_audio_h264.mp4"
    write_video(source_silent, load_rgb_frames(original_paths), args.fps)
    mux_audio(source_silent, audio_out, source_audio)

    driver_segment = outputs_dir / "human_driver_segment_h264.mp4"
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{args.driver_frame_start / args.fps:.8f}",
            "-t",
            f"{duration:.8f}",
            "-i",
            str(args.driver_video.resolve()),
            "-vf",
            "fps=25,scale=384:384:force_original_aspect_ratio=increase,crop=384:384",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(driver_segment),
        ]
    )

    environment = dict(**__import__("os").environ)
    environment["PYTHONPATH"] = str(SRC_ROOT)
    environment["PYTHONUNBUFFERED"] = "1"
    run(
        [
            sys.executable,
            "-m",
            "pose_aware_roi_generator.infer_v8_audio_film",
            "--checkpoint",
            str(args.roi_checkpoint.resolve()),
            "--source-sequence-root",
            str((args.animation_root.resolve() / "Image")),
            "--source-video-id",
            args.source_clip,
            "--source-frame-start",
            str(frame_ids[0]),
            "--source-frame-end",
            str(frame_ids[-1]),
            "--reference-sequence-root",
            str((args.animation_root.resolve() / "Image")),
            "--reference-video-id",
            args.source_clip,
            "--reference-seed",
            str(args.reference_seed),
            "--reference-count",
            "5",
            "--geometry-sequence",
            str(geometry_out),
            "--pose-sequence",
            str(pose_out),
            "--mouth-projection-sequence",
            str(projection_out),
            "--mouth-projection-frame-start",
            "0",
            "--audio-features",
            str(args.driver_audio_features.resolve()),
            "--target-frame-start",
            str(args.driver_frame_start),
            "--wav-path",
            str(audio_out),
            "--out-dir",
            str(render_dir),
            "--fps",
            str(args.fps),
            "--batch-size",
            str(args.roi_batch_size),
            "--save-diagnostics",
        ],
        env=environment,
    )

    run(
        [
            sys.executable,
            "-m",
            "face_ai_blender.infer",
            "--checkpoint",
            str(args.face_blender_checkpoint.resolve()),
            "--video-id",
            args.source_clip,
            "--face-root",
            str(face_root),
            "--roi-npy",
            str(render_dir / "pred_roi_rgb.npy"),
            "--out-dir",
            str(face_dir),
            "--wav-path",
            str(audio_out),
            "--fps",
            str(args.fps),
            "--face-length-mode",
            "roi",
            "--blend-policy",
            "opaque_hole_core",
            "--opaque-core-erode",
            "0",
            "--save-compare",
        ],
        env=environment,
    )

    raw_face = face_dir / f"{args.source_clip}_face_ai_blend_with_audio.mp4"
    final_face = outputs_dir / "animation_cross_audio_gfpgan_h264.mp4"
    if args.skip_gfpgan:
        shutil.copy2(raw_face, final_face)
    else:
        run(
            [
                sys.executable,
                str(PROJECT_ROOT / "0325" / "scripts" / "apply_gfpgan_roi_restoration.py"),
                "--input",
                str(raw_face),
                "--output",
                str(final_face),
                "--background",
                str(source_silent),
                "--checkpoint-root",
                str(args.gfpgan_checkpoint_root.resolve()),
                "--face-root",
                str(face_root),
                "--video-id",
                args.source_clip,
                "--mask-base",
                "hole",
                "--restore-mask",
                "core",
                "--final-composite",
                "rectangle",
                "--blend-method",
                "laplacian",
                "--feather-radius",
                "2",
                "--color-match",
                "lab",
                "--color-match-strength",
                "0.75",
                "--mouth-color-match-strength",
                "0.10",
                "--crf",
                "18",
                "--preset",
                "medium",
            ],
            env=environment,
        )

    review_3view = outputs_dir / "animation_source_raw_final_3view_h264.mp4"
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source_audio),
            "-i",
            str(raw_face),
            "-i",
            str(final_face),
            "-filter_complex",
            (
                "[0:v]scale=384:384[s];"
                "[1:v]scale=384:384[r];"
                "[2:v]scale=384:384[f];"
                "[s][r][f]hstack=inputs=3[v]"
            ),
            "-map",
            "[v]",
            "-map",
            "2:a:0?",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(review_3view),
        ]
    )

    review_2x2 = outputs_dir / "animation_source_driver_raw_final_2x2_h264.mp4"
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source_audio),
            "-i",
            str(driver_segment),
            "-i",
            str(raw_face),
            "-i",
            str(final_face),
            "-filter_complex",
            (
                "[0:v]scale=384:384[s];"
                "[1:v]scale=384:384[d];"
                "[2:v]scale=384:384[r];"
                "[3:v]scale=384:384[f];"
                "[s][d]hstack[top];"
                "[r][f]hstack[bottom];"
                "[top][bottom]vstack[v]"
            ),
            "-map",
            "[v]",
            "-map",
            "3:a:0?",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(review_2x2),
        ]
    )

    roi_meta = load_checkpoint_metadata(args.roi_checkpoint)
    summary = {
        "stage": "animation_cross_audio_full_pipeline",
        "source_clip": args.source_clip,
        "driver_clip": args.driver_clip,
        "frames": frame_count,
        "fps": args.fps,
        "duration_seconds": duration,
        "driver_frame_start": args.driver_frame_start,
        "geometry_used_for_generation": "audio_regressor_prediction",
        "driver_gt_used_for_generation": False,
        "projection_adapter": {
            "type": "alignment5_equivalent_projection63",
            "alignment5": alignment5[0].tolist(),
            "note": (
                "The animation source has no native MediaPipe-3D frontal2d "
                "metadata; its validated 2D alignment is packed exactly into "
                "the projection63 raster contract."
            ),
        },
        "reference_count": 5,
        "roi_checkpoint": str(args.roi_checkpoint.resolve()),
        "roi_checkpoint_epoch": roi_meta["epoch"],
        "face_blender_checkpoint": str(args.face_blender_checkpoint.resolve()),
        "gfpgan_enabled": not args.skip_gfpgan,
        "outputs": {
            "source_with_driver_audio": str(source_audio),
            "driver_segment": str(driver_segment),
            "raw_face": str(raw_face),
            "final_face": str(final_face),
            "review_3view": str(review_3view),
            "review_2x2": str(review_2x2),
        },
        "video_probes": {
            "final_face": probe_video(final_face),
            "review_3view": probe_video(review_3view),
            "review_2x2": probe_video(review_2x2),
        },
    }
    summary_path = out_dir / "animation_cross_audio_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
