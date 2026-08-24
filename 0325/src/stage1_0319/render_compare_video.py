from __future__ import annotations

import argparse
import os
import re
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2Model, Wav2Vec2Processor

from .config import load_config
from .infer import build_model, load_checkpoint_config, resolve_path, run_dir_from_checkpoint
from .render_videos import infer_coords
from .topology import MouthTopology

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_ID = "facebook/wav2vec2-base"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a side-by-side comparison video for one input mp4.")
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("/home/ser/Wav2vec2.0/old/test/data/P1_003.mp4"),
        help="Input video path.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("0319/runs/stage1_base/best.pt"),
        help="Checkpoint path.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("0319/configs/stage1_base.yaml"),
        help="Fallback config path.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Final comparison mp4 output path.")
    parser.add_argument("--work-dir", type=Path, default=None, help="Directory for temporary wav/feature/video artifacts.")
    parser.add_argument(
        "--panel-height",
        type=int,
        default=720,
        help="Output panel height.",
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=Path("data/processed/features_layer6"),
        help="Root directory of precomputed layer6 features.",
    )
    return parser.parse_args()


def extract_audio_to_wav(video_path: Path, wav_path: Path) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def extract_layer6_feature(wav_path: Path, feature_path: Path) -> np.ndarray:
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID, local_files_only=True)
    model = Wav2Vec2Model.from_pretrained(MODEL_ID, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    speech, sr = sf.read(wav_path)
    if sr != 16000:
        raise ValueError(f"Expected 16k wav, got {sr} for {wav_path}")
    if speech.ndim == 2:
        speech = speech.mean(axis=1)

    inputs = processor(speech, sampling_rate=sr, return_tensors="pt")
    with torch.no_grad():
        outputs = model(
            inputs.input_values.to(device),
            output_hidden_states=True,
            return_dict=True,
        )
        layer6 = outputs.hidden_states[6].squeeze(0).cpu().numpy().astype(np.float32)

    feature_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(feature_path, layer6)
    return layer6


def normalize_stem(stem: str) -> str:
    return re.sub(r"\d+", lambda m: str(int(m.group(0))), stem)


def find_matching_feature(video_path: Path, feature_root: Path) -> Path | None:
    stem = normalize_stem(video_path.stem)
    speaker = stem.split("_")[0]
    candidate = feature_root / f"{speaker}_16khz" / f"{stem}_c.npy"
    if candidate.exists():
        return candidate
    return None


def audio_duration_seconds(audio_path: Path) -> float:
    with wave.open(str(audio_path), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
    return float(frames) / float(rate)


def build_global_canvas_transform(
    seq: np.ndarray,
    canvas_size: int,
    margin: int = 56,
) -> tuple[np.ndarray, float]:
    min_xy = seq.reshape(-1, 2).min(axis=0)
    max_xy = seq.reshape(-1, 2).max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-6)
    scale = min((canvas_size - 2 * margin) / span[0], (canvas_size - 2 * margin) / span[1])
    center = (min_xy + max_xy) / 2.0
    return center.astype(np.float32), float(scale)


def transform_points_to_canvas(
    pts: np.ndarray,
    center: np.ndarray,
    scale: float,
    canvas_size: int,
) -> np.ndarray:
    transformed = (pts.astype(np.float32) - center) * scale
    transformed[:, 0] += canvas_size / 2.0
    transformed[:, 1] += canvas_size / 2.0
    return transformed


def draw_landmark_panel(
    pts: np.ndarray,
    topo: MouthTopology,
    center: np.ndarray,
    scale: float,
    canvas_size: int,
    frame_idx: int,
    total_frames: int,
) -> np.ndarray:
    img = np.full((canvas_size, canvas_size, 3), 248, dtype=np.uint8)
    pts_canvas = transform_points_to_canvas(pts, center=center, scale=scale, canvas_size=canvas_size)

    def draw_edges(edges: list[tuple[int, int]], color: tuple[int, int, int], thickness: int) -> None:
        for i, j in edges:
            p1 = tuple(np.round(pts_canvas[i]).astype(int))
            p2 = tuple(np.round(pts_canvas[j]).astype(int))
            cv2.line(img, p1, p2, color, thickness, lineType=cv2.LINE_AA)

    draw_edges(topo.outer_loop, (198, 119, 31), 2)
    draw_edges(topo.inner_loop, (44, 160, 44), 2)
    draw_edges(topo.cross_edges, (38, 38, 214), 1)

    for x, y in pts_canvas:
        cv2.circle(img, (int(round(x)), int(round(y))), 3, (18, 18, 18), thickness=-1, lineType=cv2.LINE_AA)

    cv2.putText(
        img,
        "Predicted Landmarks",
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (45, 45, 45),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"pred frame {frame_idx + 1}/{total_frames}",
        (18, canvas_size - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (70, 70, 70),
        2,
        cv2.LINE_AA,
    )
    return img


def merge_audio_video(silent_video_path: Path, audio_path: Path, output_video_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(silent_video_path),
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(output_video_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def render_comparison_video(
    video_path: Path,
    pred_coords: np.ndarray,
    output_path: Path,
    topo: MouthTopology,
    panel_height: int,
    video_to_audio_scale: float,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video {video_path}")

    input_fps = cap.get(cv2.CAP_PROP_FPS)
    if input_fps <= 0:
        input_fps = 30.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    input_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    input_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    left_width = max(1, int(round(input_width * (panel_height / max(input_height, 1)))))
    right_width = panel_height
    output_width = left_width + right_width

    center, scale = build_global_canvas_transform(pred_coords, canvas_size=panel_height)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        input_fps,
        (output_width, panel_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open writer for {output_path}")

    try:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (left_width, panel_height), interpolation=cv2.INTER_AREA)

            pred_idx = min(int(round(frame_idx * video_to_audio_scale)), pred_coords.shape[0] - 1)
            landmark_panel = draw_landmark_panel(
                pred_coords[pred_idx],
                topo=topo,
                center=center,
                scale=scale,
                canvas_size=panel_height,
                frame_idx=pred_idx,
                total_frames=pred_coords.shape[0],
            )

            canvas = np.full((panel_height, output_width, 3), 250, dtype=np.uint8)
            canvas[:, :left_width] = frame
            canvas[:, left_width:] = landmark_panel

            cv2.putText(
                canvas,
                "Original Video",
                (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"video frame {frame_idx + 1}/{total_video_frames}",
                (18, panel_height - 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(canvas)
            frame_idx += 1
    finally:
        writer.release()
        cap.release()


def main() -> None:
    args = parse_args()
    video_path = resolve_path(args.video)
    ckpt_path = resolve_path(args.checkpoint)
    cfg_path = resolve_path(args.config)
    feature_root = resolve_path(args.feature_root)
    run_dir = run_dir_from_checkpoint(ckpt_path)
    output_path = run_dir / "compare_single" / f"{video_path.stem}_compare.mp4" if args.output is None else (
        args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    )
    work_dir = run_dir / "compare_single_work" / video_path.stem if args.work_dir is None else (
        args.work_dir if args.work_dir.is_absolute() else PROJECT_ROOT / args.work_dir
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("MPLCONFIGDIR", str((work_dir / ".mplconfig").resolve()))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    wav_path = work_dir / f"{video_path.stem}.wav"
    fallback_feature_path = work_dir / f"{video_path.stem}_layer6.npy"
    silent_compare_path = work_dir / f"{video_path.stem}_compare_silent.mp4"

    extract_audio_to_wav(video_path, wav_path)
    feature_path = find_matching_feature(video_path, feature_root)
    if feature_path is None:
        feature_path = fallback_feature_path
        extract_layer6_feature(wav_path, feature_path)

    fallback_cfg = load_config(cfg_path)
    ckpt, cfg = load_checkpoint_config(ckpt_path, fallback_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    pred_coords, _ = infer_coords(model, cfg, feature_path, device)
    topo = MouthTopology()
    render_comparison_video(
        video_path=video_path,
        pred_coords=pred_coords,
        output_path=silent_compare_path,
        topo=topo,
        panel_height=args.panel_height,
        video_to_audio_scale=cfg.data.video_to_audio_scale,
    )
    merge_audio_video(silent_compare_path, wav_path, output_path)

    print(f"video_input={video_path}")
    print(f"audio_output={wav_path}")
    print(f"feature_output={feature_path}")
    print(f"frames_pred={pred_coords.shape[0]}")
    print(f"video_output={output_path}")


if __name__ == "__main__":
    main()
