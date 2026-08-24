import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.Mapping_network import AudioProjector, LipAE
from multimodal_embedding.roi_av_utils import LetterboxSquare, get_runtime_device_summary


PAT_ROI = re.compile(r"^(?P<video>P\d+_\d+)_f(?P<frame>\d+)$", re.IGNORECASE)


@dataclass
class Config:
    audio_feature_path: Path
    checkpoint_path: Path
    roi_root: Path = PROJECT_ROOT / "data/processed/Image"
    audio_root: Path = PROJECT_ROOT / "data/processed/audio"
    out_dir: Path = PROJECT_ROOT / "outputs/audio_to_rgb_infer"
    image_size: int = 96
    latent_dim: int = 768
    batch_size: int = 128
    video_to_audio_scale: float = 5.0 / 3.0
    include_all_audio_steps: bool = False
    frame_fps: float = 30.0
    audio_step_fps: float = 0.0
    write_video: bool = True
    mux_audio: bool = True
    audio_filename: str = "vocals.wav"
    wav_path: Optional[Path] = None
    ffmpeg_path: Optional[Path] = None


def resolve_video_id(audio_feature_path: Path) -> str:
    stem = audio_feature_path.stem
    if stem.endswith("_c"):
        stem = stem[:-2]
    return stem


def list_gt_roi_frames(roi_root: Path, video_id: str) -> List[Tuple[int, Path]]:
    subject = video_id.split("_")[0]
    folder = roi_root / f"{subject}_roi"
    if not folder.exists():
        return []
    items: List[Tuple[int, Path]] = []
    for path in folder.glob(f"{video_id}_f*.jpg"):
        match = PAT_ROI.match(path.stem)
        if match is None:
            continue
        items.append((int(match.group("frame")), path))
    return sorted(items, key=lambda x: x[0])


def resolve_dataset_audio_path(audio_root: Path, video_id: str, audio_filename: str) -> Optional[Path]:
    subject, clip_str = video_id.split("_", 1)
    candidates: List[Path] = []
    try:
        clip_idx = int(clip_str)
        candidates.append(audio_root / f"{subject}_{clip_idx:03d}" / audio_filename)
    except ValueError:
        pass
    candidates.append(audio_root / f"{subject}_{clip_str}" / audio_filename)
    candidates.append(audio_root / video_id / audio_filename)

    for path in candidates:
        if path.exists():
            return path
    return None


def resolve_ffmpeg_path(ffmpeg_path: Optional[Path]) -> Optional[Path]:
    if ffmpeg_path is not None:
        return ffmpeg_path if ffmpeg_path.exists() else None

    which = shutil.which("ffmpeg")
    if which:
        return Path(which)

    candidates = [
        PROJECT_ROOT / "tools/ffmpeg/bin/ffmpeg.exe",
        PROJECT_ROOT / "ffmpeg/bin/ffmpeg.exe",
        Path("C:/ffmpeg/bin/ffmpeg.exe"),
        Path("C:/Program Files/ffmpeg/bin/ffmpeg.exe"),
        Path("C:/Program Files (x86)/ffmpeg/bin/ffmpeg.exe"),
    ]
    for path in candidates:
        if path.exists():
            return path

    local_appdata = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
    if local_appdata.exists():
        matches = sorted(local_appdata.glob("Gyan.FFmpeg.Essentials_*/*/bin/ffmpeg.exe"))
        if matches:
            return matches[-1]
    return None


def mux_audio_to_mp4(ffmpeg_path: Path, video_path: Path, audio_path: Path, out_path: Path) -> None:
    command = [
        str(ffmpeg_path),
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        message = (result.stderr or result.stdout or "ffmpeg failed").strip()
        raise RuntimeError(f"ffmpeg mux failed for {video_path.name}: {message}")


def transcode_video_to_h264(ffmpeg_path: Path, input_path: Path, out_path: Path) -> None:
    command = [
        str(ffmpeg_path),
        "-y",
        "-i",
        str(input_path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        message = (result.stderr or result.stdout or "ffmpeg failed").strip()
        raise RuntimeError(f"ffmpeg H.264 transcode failed for {input_path.name}: {message}")


def load_checkpoint(checkpoint_path: Path, device: torch.device, latent_dim: int) -> Tuple[LipAE, AudioProjector]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    vis_state = ckpt.get("vis") or ckpt.get("vis_state_dict")
    aud_state = ckpt.get("aud") or ckpt.get("aud_state_dict")
    if vis_state is None or aud_state is None:
        raise KeyError(f"Unexpected checkpoint keys: {sorted(ckpt.keys())}")

    vis_model = LipAE(latent_dim).to(device)
    aud_projector = AudioProjector(latent_dim).to(device)
    vis_model.load_state_dict(vis_state)
    aud_projector.load_state_dict(aud_state)
    vis_model.eval()
    aud_projector.eval()
    return vis_model, aud_projector


def build_transform(image_size: int):
    return transforms.Compose(
        [
            LetterboxSquare(image_size, pad_value=0),
            transforms.ToTensor(),
        ]
    )


def reconstruct_from_audio_sequence(
    audio_seq: np.ndarray,
    aud_projector: AudioProjector,
    decoder,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    outputs: List[torch.Tensor] = []
    with torch.no_grad():
        for start in tqdm(range(0, len(audio_seq), batch_size), desc="Reconstructing", leave=False):
            chunk = torch.from_numpy(audio_seq[start : start + batch_size]).to(device)
            z_a = aud_projector(chunk)
            recon = decoder(z_a).clamp(0.0, 1.0)
            outputs.append(recon.cpu())
    return torch.cat(outputs, dim=0)


def save_side_by_side(pred: torch.Tensor, gt: torch.Tensor, out_path: Path) -> None:
    canvas = torch.cat([gt, pred], dim=2)
    save_image(canvas, out_path)


def tensor_to_bgr_frame(img: torch.Tensor) -> np.ndarray:
    img = img.detach().cpu().clamp(0.0, 1.0)
    if img.ndim != 3:
        raise ValueError(f"Expected CHW tensor, got shape={tuple(img.shape)}")
    arr = img.mul(255.0).byte().permute(1, 2, 0).numpy()
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def ensure_even_frame_size(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h == 0 and pad_w == 0:
        return frame
    return cv2.copyMakeBorder(frame, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def write_video(frames: List[np.ndarray], out_path: Path, fps: float) -> Path:
    if not frames:
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prepared = [ensure_even_frame_size(frame) for frame in frames]
    h, w = prepared[0].shape[:2]
    for frame in prepared[1:]:
        if frame.shape[:2] != (h, w):
            raise ValueError(f"Inconsistent frame size in video export: expected {(h, w)}, got {frame.shape[:2]}")

    raw_mp4 = out_path.with_name(f"{out_path.stem}__raw.mp4")
    raw_avi = out_path.with_name(f"{out_path.stem}__raw.avi")
    attempts = [
        (raw_mp4, "mp4v"),
        (raw_mp4, "avc1"),
        (raw_avi, "XVID"),
        (raw_avi, "MJPG"),
    ]
    last_error: Optional[str] = None
    raw_written_path: Optional[Path] = None
    for candidate_path, codec in attempts:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(candidate_path), fourcc, float(fps), (w, h))
        if not writer.isOpened():
            last_error = f"{codec}@{candidate_path}"
            continue
        try:
            for frame in prepared:
                writer.write(frame)
        finally:
            writer.release()
        raw_written_path = candidate_path
        break

    if raw_written_path is None:
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}. Last attempt: {last_error}")

    ffmpeg_path = resolve_ffmpeg_path(None)
    if ffmpeg_path is None:
        raise RuntimeError(
            f"ffmpeg executable not found. H.264 export requires ffmpeg for {out_path.name}."
        )
    try:
        transcode_video_to_h264(ffmpeg_path, raw_written_path, out_path)
    finally:
        if raw_written_path.exists():
            raw_written_path.unlink()
    return out_path


def print_runtime() -> None:
    device_name, vram_gb = get_runtime_device_summary()
    if vram_gb is None:
        print(f"Runtime device: {device_name}")
    else:
        print(f"Runtime device: {device_name} | VRAM={vram_gb:.1f} GB")


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Infer RGB ROI frames from dataset audio feature sequences.")
    parser.add_argument("--audio-feature-path", type=Path, required=True)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--roi-root", type=Path, default=Config.roi_root)
    parser.add_argument("--audio-root", type=Path, default=Config.audio_root)
    parser.add_argument("--out-dir", type=Path, default=Config.out_dir)
    parser.add_argument("--image-size", type=int, default=Config.image_size)
    parser.add_argument("--latent-dim", type=int, default=Config.latent_dim)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--video-to-audio-scale", type=float, default=Config.video_to_audio_scale)
    parser.add_argument("--include-all-audio-steps", action="store_true")
    parser.add_argument("--frame-fps", type=float, default=Config.frame_fps)
    parser.add_argument("--audio-step-fps", type=float, default=Config.audio_step_fps)
    parser.add_argument("--no-write-video", action="store_true")
    parser.add_argument("--no-mux-audio", action="store_true")
    parser.add_argument("--audio-filename", type=str, default=Config.audio_filename)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--ffmpeg-path", type=Path, default=None)
    args = parser.parse_args()

    return Config(
        audio_feature_path=args.audio_feature_path,
        checkpoint_path=args.checkpoint_path,
        roi_root=args.roi_root,
        audio_root=args.audio_root,
        out_dir=args.out_dir,
        image_size=args.image_size,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        video_to_audio_scale=args.video_to_audio_scale,
        include_all_audio_steps=args.include_all_audio_steps,
        frame_fps=args.frame_fps,
        audio_step_fps=args.audio_step_fps,
        write_video=not args.no_write_video,
        mux_audio=not args.no_mux_audio,
        audio_filename=args.audio_filename,
        wav_path=args.wav_path,
        ffmpeg_path=args.ffmpeg_path,
    )


def main() -> None:
    cfg = parse_args()
    print_runtime()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    video_id = resolve_video_id(cfg.audio_feature_path)
    audio_seq = np.load(cfg.audio_feature_path).astype(np.float32)
    if audio_seq.ndim != 2:
        raise ValueError(f"audio feature must be 2D [T, D], got shape={audio_seq.shape}")

    print(f"Video id: {video_id}")
    print(f"Audio feature shape: {audio_seq.shape}")

    vis_model, aud_projector = load_checkpoint(cfg.checkpoint_path, device, cfg.latent_dim)

    pred_all = reconstruct_from_audio_sequence(
        audio_seq=audio_seq,
        aud_projector=aud_projector,
        decoder=vis_model.decoder,
        batch_size=cfg.batch_size,
        device=device,
    )

    transform_gt = build_transform(cfg.image_size)
    gt_frames = list_gt_roi_frames(cfg.roi_root, video_id)

    pred_dir = cfg.out_dir / "pred_frames"
    gt_dir = cfg.out_dir / "gt_frames"
    cmp_dir = cfg.out_dir / "compare_frames"
    pred_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    cmp_dir.mkdir(parents=True, exist_ok=True)

    manifest: List[Dict[str, object]] = []
    pred_video_frames: List[np.ndarray] = []
    gt_video_frames: List[np.ndarray] = []
    cmp_video_frames: List[np.ndarray] = []

    if gt_frames:
        print(f"GT ROI frames found: {len(gt_frames)}")
        for frame_idx, gt_path in tqdm(gt_frames, desc="Saving frame-aligned outputs", leave=False):
            audio_idx = min(int(frame_idx * cfg.video_to_audio_scale), len(pred_all) - 1)
            pred = pred_all[audio_idx]
            gt = transform_gt(Image.open(gt_path).convert("RGB"))

            pred_path = pred_dir / f"{video_id}_f{frame_idx:04d}_pred.png"
            gt_out_path = gt_dir / f"{video_id}_f{frame_idx:04d}_gt.png"
            cmp_path = cmp_dir / f"{video_id}_f{frame_idx:04d}_compare.png"

            save_image(pred, pred_path)
            save_image(gt, gt_out_path)
            save_side_by_side(pred, gt, cmp_path)
            pred_video_frames.append(tensor_to_bgr_frame(pred))
            gt_video_frames.append(tensor_to_bgr_frame(gt))
            cmp_video_frames.append(tensor_to_bgr_frame(torch.cat([gt, pred], dim=2)))

            manifest.append(
                {
                    "frame_idx": frame_idx,
                    "audio_idx": audio_idx,
                    "gt_path": str(gt_path),
                    "pred_path": str(pred_path),
                    "compare_path": str(cmp_path),
                }
            )
    else:
        print("No GT ROI frames found for this clip. Saving audio-step predictions only.")

    if cfg.include_all_audio_steps or not gt_frames:
        all_dir = cfg.out_dir / "all_audio_steps"
        all_dir.mkdir(parents=True, exist_ok=True)
        all_audio_video_frames: List[np.ndarray] = []
        for audio_idx in tqdm(range(len(pred_all)), desc="Saving all audio-step predictions", leave=False):
            pred = pred_all[audio_idx]
            save_image(pred, all_dir / f"{video_id}_a{audio_idx:04d}.png")
            all_audio_video_frames.append(tensor_to_bgr_frame(pred))
    else:
        all_audio_video_frames = []

    video_outputs: Dict[str, Path] = {}
    if cfg.write_video:
        if gt_frames:
            pred_video_path = cfg.out_dir / f"{video_id}_pred.mp4"
            gt_video_path = cfg.out_dir / f"{video_id}_gt.mp4"
            cmp_video_path = cfg.out_dir / f"{video_id}_compare.mp4"
            pred_video_path = write_video(pred_video_frames, pred_video_path, cfg.frame_fps)
            gt_video_path = write_video(gt_video_frames, gt_video_path, cfg.frame_fps)
            cmp_video_path = write_video(cmp_video_frames, cmp_video_path, cfg.frame_fps)
            video_outputs.update(
                {
                    "pred_video_mp4": pred_video_path,
                    "gt_video_mp4": gt_video_path,
                    "compare_video_mp4": cmp_video_path,
                }
            )
        if all_audio_video_frames:
            audio_step_fps = cfg.audio_step_fps if cfg.audio_step_fps > 0 else cfg.frame_fps * cfg.video_to_audio_scale
            all_audio_video_path = cfg.out_dir / f"{video_id}_all_audio_steps.mp4"
            all_audio_video_path = write_video(all_audio_video_frames, all_audio_video_path, audio_step_fps)
            video_outputs["all_audio_steps_video_mp4"] = all_audio_video_path

    muxed_outputs: Dict[str, Path] = {}
    resolved_wav_path = cfg.wav_path if cfg.wav_path is not None else resolve_dataset_audio_path(cfg.audio_root, video_id, cfg.audio_filename)
    resolved_ffmpeg_path = resolve_ffmpeg_path(cfg.ffmpeg_path)
    if cfg.mux_audio and video_outputs:
        if resolved_wav_path is None:
            print(f"Audio mux skipped: could not find {cfg.audio_filename} for {video_id} under {cfg.audio_root}")
        elif resolved_ffmpeg_path is None:
            print("Audio mux skipped: ffmpeg executable not found. Use --ffmpeg-path to specify it explicitly.")
        else:
            for key, video_path in video_outputs.items():
                muxed_path = video_path.with_name(f"{video_path.stem}_with_audio.mp4")
                mux_audio_to_mp4(resolved_ffmpeg_path, video_path, resolved_wav_path, muxed_path)
                muxed_outputs[f"{key}_with_audio"] = muxed_path

    np.save(cfg.out_dir / "pred_sequence.npy", pred_all.numpy().astype(np.float32))
    summary = {
        "video_id": video_id,
        "audio_feature_path": str(cfg.audio_feature_path),
        "checkpoint_path": str(cfg.checkpoint_path),
        "audio_root": str(cfg.audio_root),
        "resolved_wav_path": str(resolved_wav_path) if resolved_wav_path is not None else None,
        "resolved_ffmpeg_path": str(resolved_ffmpeg_path) if resolved_ffmpeg_path is not None else None,
        "audio_shape": list(audio_seq.shape),
        "gt_frames_found": len(gt_frames),
        "pred_sequence_npy": str(cfg.out_dir / "pred_sequence.npy"),
        "include_all_audio_steps": cfg.include_all_audio_steps,
        "manifest_count": len(manifest),
        "write_video": cfg.write_video,
        "mux_audio": cfg.mux_audio,
        "frame_fps": cfg.frame_fps,
        "audio_step_fps": cfg.audio_step_fps if cfg.audio_step_fps > 0 else cfg.frame_fps * cfg.video_to_audio_scale,
        **{k: str(v) for k, v in video_outputs.items()},
        **{k: str(v) for k, v in muxed_outputs.items()},
    }
    (cfg.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (cfg.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Saved outputs:")
    print(f"  pred npy   : {cfg.out_dir / 'pred_sequence.npy'}")
    print(f"  summary    : {cfg.out_dir / 'summary.json'}")
    print(f"  manifest   : {cfg.out_dir / 'manifest.json'}")
    if gt_frames:
        print(f"  pred frames : {pred_dir}")
        print(f"  gt frames   : {gt_dir}")
        print(f"  compare     : {cmp_dir}")
    if cfg.include_all_audio_steps or not gt_frames:
        print(f"  all audio-step frames : {cfg.out_dir / 'all_audio_steps'}")
    for key, value in video_outputs.items():
        print(f"  {key:<24}: {value}")
    for key, value in muxed_outputs.items():
        print(f"  {key:<20}: {value}")


if __name__ == "__main__":
    main()
