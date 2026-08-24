from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEETH_SRC = PROJECT_ROOT / "0404_teeth" / "src"
LANDMARK_SRC = PROJECT_ROOT / "0404_landmark_teacherembed" / "src"
THIS_DIR = Path(__file__).resolve().parent
for path in [TEETH_SRC, LANDMARK_SRC, THIS_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from teeth_0404.models.teeth_classifier import TeethScoreClassifier
from stage1_0319.noise_hold import apply_hold_segments_to_sequence, load_noise_hold_segments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run audio -> 0404 landmark/teeth -> 0406 roionly inference.")
    parser.add_argument("--audio-feature", type=Path, required=True)
    parser.add_argument("--wav-path", type=Path, required=True)
    parser.add_argument("--video-id", type=str, required=True, help="Identity video id used for reference ROI.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--landmark-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "0404_landmark_teacherembed" / "runs" / "stage1_landmark_teacherembed__ctx2_win5_h512_lat256_g3_t2_bs64_lr2e-4" / "best.pt",
    )
    parser.add_argument(
        "--landmark-config",
        type=Path,
        default=PROJECT_ROOT / "0404_landmark_teacherembed" / "configs" / "stage1_base.yaml",
    )
    parser.add_argument(
        "--teeth-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "0404_teeth" / "runs" / "teeth_cls_0404__ctx2_win5_h512_lat256_bs64_lr2e-4" / "best.pt",
    )
    parser.add_argument(
        "--roionly-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "0409_roionly_quality_plus" / "checkpoints" / "roionly_81d_ref144_out144_scratch_v1" / "checkpoint_best.pth",
    )
    parser.add_argument(
        "--noise-marker-path",
        type=Path,
        default=PROJECT_ROOT / "0401_audio_analysis" / "noise_hold_markers_threshold_0p1.json",
    )
    parser.add_argument("--teeth-batch-size", type=int, default=256)
    parser.add_argument("--roionly-batch-size", type=int, default=128)
    parser.add_argument("--target-fps", type=float, default=29.97)
    parser.add_argument("--disable-noise-hold", action="store_true")
    return parser.parse_args()


def audio_duration_seconds(audio_path: Path) -> float:
    with wave.open(str(audio_path), "rb") as wav_file:
        return wav_file.getnframes() / float(wav_file.getframerate())


def build_audio_windows(audio_seq: np.ndarray, context_frames: int) -> np.ndarray:
    windows = []
    for center_idx in range(len(audio_seq)):
        frame_window = []
        for offset in range(-context_frames, context_frames + 1):
            idx = min(max(center_idx + offset, 0), len(audio_seq) - 1)
            frame_window.append(audio_seq[idx])
        windows.append(np.stack(frame_window, axis=0))
    return np.stack(windows, axis=0).astype(np.float32)


def run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print("RUN", " ".join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], cwd=str(cwd), check=True, env=env)


def build_teeth_model(checkpoint_path: Path, device: torch.device) -> tuple[TeethScoreClassifier, float]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = TeethScoreClassifier(
        feature_dim=cfg.data.feature_dim,
        geometry_dim=80,
        hidden_dim=cfg.model.hidden_dim,
        latent_dim=cfg.model.latent_dim,
        dropout=cfg.model.dropout,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    threshold = float(ckpt.get("val_threshold", ckpt.get("threshold", 0.5)))
    return model, threshold


def run_landmark_infer(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    output_dir = args.out_dir / "stage1_landmark_teacherembed"
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "stage1_0319.infer",
        "--checkpoint",
        args.landmark_checkpoint,
        "--config",
        args.landmark_config,
        "--audio",
        args.audio_feature,
        "--output-dir",
        output_dir,
    ]
    if not args.disable_noise_hold:
        cmd.extend(["--noise-marker-path", args.noise_marker_path])
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(LANDMARK_SRC) if not existing_pythonpath else f"{LANDMARK_SRC}:{existing_pythonpath}"
    run(cmd, cwd=PROJECT_ROOT / "0404_landmark_teacherembed", env=env)
    stem_dir = output_dir / args.audio_feature.stem
    return (
        stem_dir / "pred_coords.npy",
        stem_dir / "pred_teacher_embed_sequence.npy",
        stem_dir / "pred_geometry_sequence.npy",
    )


def maybe_apply_hold(seq: np.ndarray, marker_path: Path, wav_path: Path, enabled: bool) -> np.ndarray:
    if not enabled:
        return seq
    hold_segments = load_noise_hold_segments(marker_path, wav_path)
    return apply_hold_segments_to_sequence(seq, hold_segments)


def run_teeth_infer(args: argparse.Namespace, coords_path: Path) -> tuple[Path, Path]:
    output_dir = args.out_dir / "stage2_teeth"
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_seq = np.load(args.audio_feature).astype(np.float32)
    coords = np.load(coords_path).astype(np.float32)
    geometry80 = coords.reshape(coords.shape[0], -1).astype(np.float32)
    if geometry80.shape[0] != audio_seq.shape[0]:
        count = min(geometry80.shape[0], audio_seq.shape[0])
        geometry80 = geometry80[:count]
        audio_seq = audio_seq[:count]

    audio_windows = build_audio_windows(audio_seq, context_frames=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, threshold = build_teeth_model(args.teeth_checkpoint, device)

    probs_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(audio_windows), args.teeth_batch_size):
            end = start + args.teeth_batch_size
            audio_batch = torch.from_numpy(audio_windows[start:end]).to(device)
            geometry_batch = torch.from_numpy(geometry80[start:end]).to(device)
            outputs = model(audio_batch, geometry_batch)
            probs_chunks.append(outputs["probs"].detach().cpu().numpy().astype(np.float32))

    probs = np.concatenate(probs_chunks, axis=0).reshape(-1, 1)
    probs = maybe_apply_hold(probs, args.noise_marker_path, args.wav_path, enabled=not args.disable_noise_hold)
    binary = (probs >= threshold).astype(np.float32)
    teeth_prob_path = output_dir / "pred_teeth_prob_sequence.npy"
    teeth_binary_path = output_dir / "pred_teeth_binary_sequence.npy"
    np.save(teeth_prob_path, probs.astype(np.float32))
    np.save(teeth_binary_path, binary.astype(np.float32))
    print(f"teeth frames={len(probs)} threshold={threshold:.4f}")
    return teeth_prob_path, teeth_binary_path


def build_geometry81(coords_path: Path, teeth_prob_path: Path, out_path: Path) -> Path:
    coords = np.load(coords_path).astype(np.float32).reshape(-1, 80)
    teeth = np.load(teeth_prob_path).astype(np.float32).reshape(-1, 1)
    count = min(coords.shape[0], teeth.shape[0])
    geometry81 = np.concatenate([coords[:count], teeth[:count]], axis=1).astype(np.float32)
    np.save(out_path, geometry81)
    return out_path


def resample_sequence_length(seq: np.ndarray, target_length: int) -> np.ndarray:
    if target_length <= 0:
        raise ValueError(f"target_length must be positive, got {target_length}")
    if len(seq) == target_length:
        return seq.astype(np.float32, copy=False)
    if len(seq) == 1:
        return np.repeat(seq.astype(np.float32, copy=False), target_length, axis=0)
    src_idx = np.linspace(0, len(seq) - 1, num=target_length, dtype=np.float32)
    left = np.floor(src_idx).astype(np.int64)
    right = np.clip(left + 1, 0, len(seq) - 1)
    alpha = (src_idx - left).astype(np.float32)[:, None]
    return ((1.0 - alpha) * seq[left] + alpha * seq[right]).astype(np.float32)


def export_geometry_frames(video_id: str, geometry81_path: Path, out_root: Path) -> Path:
    geometry = np.load(geometry81_path).astype(np.float32)
    video_dir = out_root / video_id
    video_dir.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(geometry):
        np.save(video_dir / f"crop_f{idx}_p0_mask.npy", row.astype(np.float32))
    return video_dir


def run_roionly_infer(args: argparse.Namespace, fps: float) -> Path:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "0409_roionly_quality_plus" / "infer_roionly_gt.py"),
        "--checkpoint-path",
        args.roionly_checkpoint,
        "--video-id",
        args.video_id,
        "--landmark-root",
        args.out_dir / "predicted_geometry_root",
        "--out-dir",
        args.out_dir / "stage3_roionly",
        "--ref-image-size",
        "144",
        "--output-image-size",
        "144",
        "--batch-size",
        str(args.roionly_batch_size),
        "--frame-fps",
        str(fps),
        "--wav-path",
        args.wav_path,
    ]
    run(cmd, cwd=PROJECT_ROOT)
    return args.out_dir / "stage3_roionly" / f"{args.video_id}_roionly" / f"{args.video_id}_predroi_with_audio.mp4"


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    coords_path, teacher_path, geometry80_path = run_landmark_infer(args)
    teeth_prob_path, teeth_binary_path = run_teeth_infer(args, coords_path)
    geometry81_raw_path = build_geometry81(coords_path, teeth_prob_path, args.out_dir / "pred_geometry81_sequence_raw.npy")
    geometry81_raw = np.load(geometry81_raw_path).astype(np.float32)
    audio_sec = max(audio_duration_seconds(args.wav_path), 1e-6)
    target_frames = max(int(round(audio_sec * float(args.target_fps))), 1)
    geometry81 = resample_sequence_length(geometry81_raw, target_frames)
    geometry81_path = args.out_dir / "pred_geometry81_sequence.npy"
    np.save(geometry81_path, geometry81.astype(np.float32))
    geometry_export_dir = export_geometry_frames(args.video_id, geometry81_path, args.out_dir / "predicted_geometry_root")
    fps = float(args.target_fps)
    pred_audio_video_path = run_roionly_infer(args, fps)

    summary = {
        "audio_feature": str(args.audio_feature),
        "wav_path": str(args.wav_path),
        "video_id": args.video_id,
        "noise_marker_path": None if args.disable_noise_hold else str(args.noise_marker_path),
        "coords_path": str(coords_path),
        "teacher_path": str(teacher_path),
        "geometry80_path": str(geometry80_path),
        "teeth_prob_path": str(teeth_prob_path),
        "teeth_binary_path": str(teeth_binary_path),
        "geometry81_raw_path": str(geometry81_raw_path),
        "geometry81_path": str(geometry81_path),
        "geometry81_raw_frames": int(geometry81_raw.shape[0]),
        "geometry81_resampled_frames": int(geometry81.shape[0]),
        "geometry_export_dir": str(geometry_export_dir),
        "pred_audio_video_path": str(pred_audio_video_path),
        "fps": float(fps),
        "audio_duration_sec": float(audio_sec),
        "target_fps": float(args.target_fps),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
