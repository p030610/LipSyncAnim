from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multimodal_embedding.fullface_compositor_models import FullFaceCompositorUNet, compose_refined_image
from multimodal_embedding.fullface_compositor_utils import (
    apply_letterbox_mask,
    apply_letterbox_rgb,
    build_boundary_band,
    compose_roi_patch_into_face,
    compute_letterbox_meta,
    extract_largest_dark_hole_mask,
    load_rgb,
    parse_masked_frame_idx,
    resolve_clean_image_path,
    undo_letterbox_rgb,
)
from multimodal_embedding.infer_audio_to_rgb_roi import mux_audio_to_mp4, resolve_ffmpeg_path, write_video


@dataclass
class Config:
    checkpoint_path: Path
    roi_sequence_path: Path
    out_dir: Path
    masked_root: Path = PROJECT_ROOT / "data/processed/masked_landmark_out"
    clean_root: Path = PROJECT_ROOT / "data/processed/facial"
    masked_subdir: str = "masked"
    clean_subdir: str = "crops"
    static_masked_face_path: Optional[Path] = None
    static_clean_face_path: Optional[Path] = None
    video_id: Optional[str] = None
    batch_size: int = 32
    frame_fps: float = 30.0
    boundary_radius: int = 8
    wav_path: Optional[Path] = None
    ffmpeg_path: Optional[Path] = None
    save_compare: bool = True


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def tensor_to_rgb_uint8(x: torch.Tensor) -> np.ndarray:
    x = torch.clamp(x.detach().cpu(), 0.0, 1.0)
    return (x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def load_model(checkpoint_path: Path, device: torch.device) -> Tuple[FullFaceCompositorUNet, Dict[str, object]]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    base_channels = int(cfg.get("base_channels", 32))
    model = FullFaceCompositorUNet(in_channels=8, base_channels=base_channels).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def list_video_face_paths(cfg: Config, video_id: str) -> Tuple[List[Path], List[Optional[Path]]]:
    masked_dir = cfg.masked_root / video_id / cfg.masked_subdir if cfg.masked_subdir else cfg.masked_root / video_id
    if not masked_dir.exists():
        raise FileNotFoundError(f"masked face dir not found: {masked_dir}")
    masked_paths = sorted(
        masked_dir.glob("*.jpg"),
        key=lambda p: (parse_masked_frame_idx(p.name) if parse_masked_frame_idx(p.name) is not None else 10**9, p.name),
    )
    clean_paths: List[Optional[Path]] = []
    for masked_path in masked_paths:
        clean_path = resolve_clean_image_path(cfg.clean_root, video_id, masked_path.name, clean_subdir=cfg.clean_subdir)
        clean_paths.append(clean_path if clean_path.exists() else None)
    return masked_paths, clean_paths


def build_face_path_lists(cfg: Config, num_frames: int) -> Tuple[List[Path], List[Optional[Path]], str]:
    if cfg.static_masked_face_path is not None:
        masked_paths = [cfg.static_masked_face_path] * num_frames
        clean_paths = [cfg.static_clean_face_path] * num_frames
        label = cfg.static_masked_face_path.stem
        return masked_paths, clean_paths, label
    if not cfg.video_id:
        raise ValueError("Provide either --static-masked-face-path or --video-id")
    masked_paths, clean_paths = list_video_face_paths(cfg, cfg.video_id)
    if not masked_paths:
        raise FileNotFoundError(f"No masked faces found for {cfg.video_id}")
    if len(masked_paths) >= num_frames:
        return masked_paths[:num_frames], clean_paths[:num_frames], cfg.video_id
    last_masked = masked_paths[-1]
    last_clean = clean_paths[-1]
    masked_paths = masked_paths + [last_masked] * (num_frames - len(masked_paths))
    clean_paths = clean_paths + [last_clean] * (num_frames - len(clean_paths))
    return masked_paths, clean_paths, cfg.video_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer Stage 3 full-face compositor outputs from Stage 2 ROI predictions.")
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--roi-sequence-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--masked-root", type=Path, default=Config.masked_root)
    parser.add_argument("--clean-root", type=Path, default=Config.clean_root)
    parser.add_argument("--masked-subdir", type=str, default=Config.masked_subdir)
    parser.add_argument("--clean-subdir", type=str, default=Config.clean_subdir)
    parser.add_argument("--static-masked-face-path", type=Path, default=None)
    parser.add_argument("--static-clean-face-path", type=Path, default=None)
    parser.add_argument("--video-id", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--frame-fps", type=float, default=Config.frame_fps)
    parser.add_argument("--boundary-radius", type=int, default=Config.boundary_radius)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--ffmpeg-path", type=Path, default=None)
    parser.add_argument("--no-save-compare", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        checkpoint_path=args.checkpoint_path,
        roi_sequence_path=args.roi_sequence_path,
        out_dir=args.out_dir,
        masked_root=args.masked_root,
        clean_root=args.clean_root,
        masked_subdir=args.masked_subdir,
        clean_subdir=args.clean_subdir,
        static_masked_face_path=args.static_masked_face_path,
        static_clean_face_path=args.static_clean_face_path,
        video_id=args.video_id,
        batch_size=args.batch_size,
        frame_fps=args.frame_fps,
        boundary_radius=args.boundary_radius,
        wav_path=args.wav_path,
        ffmpeg_path=args.ffmpeg_path,
        save_compare=not args.no_save_compare,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    device = detect_device()
    print(f"Runtime device: {device}")
    model, train_cfg = load_model(cfg.checkpoint_path, device)
    image_size = int(train_cfg.get("image_size", 320))
    boundary_radius = int(train_cfg.get("boundary_radius", cfg.boundary_radius))

    roi_seq = np.load(cfg.roi_sequence_path).astype(np.float32)
    if roi_seq.ndim != 4 or roi_seq.shape[1] != 3:
        raise ValueError(f"Unexpected ROI sequence shape: {roi_seq.shape}")
    num_frames = int(roi_seq.shape[0])
    masked_paths, clean_paths, sequence_label = build_face_path_lists(cfg, num_frames)

    prepared: List[Dict[str, object]] = []
    for frame_idx in range(num_frames):
        masked_rgb = load_rgb(masked_paths[frame_idx])
        clean_rgb = load_rgb(clean_paths[frame_idx]) if clean_paths[frame_idx] is not None and Path(clean_paths[frame_idx]).exists() else None
        hole_mask = extract_largest_dark_hole_mask(masked_rgb)
        boundary_mask = build_boundary_band(hole_mask, radius=boundary_radius)
        roi_rgb = np.clip(roi_seq[frame_idx].transpose(1, 2, 0), 0.0, 1.0)
        roi_rgb = (roi_rgb * 255.0).round().astype(np.uint8)
        pasted_rgb = compose_roi_patch_into_face(masked_rgb, roi_rgb, hole_mask)
        meta = compute_letterbox_meta(masked_rgb.shape[0], masked_rgb.shape[1], image_size)
        prepared.append(
            {
                "meta": meta,
                "masked_rgb": masked_rgb,
                "clean_rgb": clean_rgb,
                "masked_t": torch.from_numpy(apply_letterbox_rgb(masked_rgb, meta).transpose(2, 0, 1).copy()).float().div_(255.0),
                "pasted_t": torch.from_numpy(apply_letterbox_rgb(pasted_rgb, meta).transpose(2, 0, 1).copy()).float().div_(255.0),
                "mouth_t": torch.from_numpy(apply_letterbox_mask(hole_mask, meta)[None, ...].copy()).float(),
                "boundary_t": torch.from_numpy(apply_letterbox_mask(boundary_mask, meta)[None, ...].copy()).float(),
            }
        )

    pred_frames_bgr: List[np.ndarray] = []
    compare_frames_bgr: List[np.ndarray] = []
    frame_dir = cfg.out_dir / "frames"
    compare_dir = cfg.out_dir / "compare_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_compare:
        compare_dir.mkdir(parents=True, exist_ok=True)
    output_h = int(prepared[0]["masked_rgb"].shape[0])
    output_w = int(prepared[0]["masked_rgb"].shape[1])

    with torch.inference_mode():
        for start in tqdm(range(0, len(prepared), cfg.batch_size), desc="Stage3 compositing", leave=False):
            chunk = prepared[start : start + cfg.batch_size]
            masked = torch.stack([item["masked_t"] for item in chunk], dim=0).to(device)
            pasted = torch.stack([item["pasted_t"] for item in chunk], dim=0).to(device)
            mouth = torch.stack([item["mouth_t"] for item in chunk], dim=0).to(device)
            boundary = torch.stack([item["boundary_t"] for item in chunk], dim=0).to(device)
            blend = torch.clamp(mouth + boundary, 0.0, 1.0)
            x = torch.cat([masked, pasted, mouth, boundary], dim=1)
            residual, alpha = model(x)
            pred = compose_refined_image(pasted, residual, alpha, blend)
            pred_cpu = pred.detach().cpu()
            for local_idx, item in enumerate(chunk):
                pred_canvas = tensor_to_rgb_uint8(pred_cpu[local_idx])
                pred_rgb = undo_letterbox_rgb(pred_canvas, item["meta"])
                if pred_rgb.shape[0] != output_h or pred_rgb.shape[1] != output_w:
                    pred_rgb = cv2.resize(pred_rgb, (output_w, output_h), interpolation=cv2.INTER_LINEAR)
                pred_bgr = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)
                global_idx = start + local_idx
                frame_path = frame_dir / f"frame_{global_idx:04d}.jpg"
                cv2.imwrite(str(frame_path), pred_bgr)
                pred_frames_bgr.append(pred_bgr)
                clean_rgb = item["clean_rgb"]
                if cfg.save_compare and clean_rgb is not None:
                    if clean_rgb.shape[0] != output_h or clean_rgb.shape[1] != output_w:
                        clean_rgb = cv2.resize(clean_rgb, (output_w, output_h), interpolation=cv2.INTER_LINEAR)
                    clean_bgr = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2BGR)
                    compare = np.concatenate([clean_bgr, pred_bgr], axis=1)
                    compare_path = compare_dir / f"frame_{global_idx:04d}.jpg"
                    cv2.imwrite(str(compare_path), compare)
                    compare_frames_bgr.append(compare)

    pred_video = write_video(pred_frames_bgr, cfg.out_dir / f"{sequence_label}_stage3.mp4", cfg.frame_fps)
    compare_video: Optional[Path] = None
    if cfg.save_compare and compare_frames_bgr:
        compare_video = write_video(compare_frames_bgr, cfg.out_dir / f"{sequence_label}_stage3_compare.mp4", cfg.frame_fps)

    ffmpeg_path = resolve_ffmpeg_path(cfg.ffmpeg_path) if cfg.wav_path is not None else None
    pred_video_with_audio: Optional[Path] = None
    compare_video_with_audio: Optional[Path] = None
    if cfg.wav_path is not None and ffmpeg_path is not None and cfg.wav_path.exists():
        pred_video_with_audio = cfg.out_dir / f"{sequence_label}_stage3_with_audio.mp4"
        mux_audio_to_mp4(ffmpeg_path, pred_video, cfg.wav_path, pred_video_with_audio)
        if compare_video is not None:
            compare_video_with_audio = cfg.out_dir / f"{sequence_label}_stage3_compare_with_audio.mp4"
            mux_audio_to_mp4(ffmpeg_path, compare_video, cfg.wav_path, compare_video_with_audio)

    summary = {
        "checkpoint_path": str(cfg.checkpoint_path),
        "roi_sequence_path": str(cfg.roi_sequence_path),
        "sequence_label": sequence_label,
        "num_frames": num_frames,
        "image_size": image_size,
        "frame_fps": cfg.frame_fps,
        "pred_video": str(pred_video),
        "pred_video_with_audio": None if pred_video_with_audio is None else str(pred_video_with_audio),
        "compare_video": None if compare_video is None else str(compare_video),
        "compare_video_with_audio": None if compare_video_with_audio is None else str(compare_video_with_audio),
        "static_masked_face_path": None if cfg.static_masked_face_path is None else str(cfg.static_masked_face_path),
        "static_clean_face_path": None if cfg.static_clean_face_path is None else str(cfg.static_clean_face_path),
        "video_id": cfg.video_id,
        "wav_path": None if cfg.wav_path is None else str(cfg.wav_path),
    }
    (cfg.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
