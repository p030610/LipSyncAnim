from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

STAGE2_RENDER_ROOT = PROJECT_ROOT / "0401_stage2"
if str(STAGE2_RENDER_ROOT) not in sys.path:
    sys.path.append(str(STAGE2_RENDER_ROOT))

STAGE1_SRC_ROOT = PROJECT_ROOT / "0404_landmark_teacherembed" / "src"
if str(STAGE1_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE1_SRC_ROOT))

from models import Stage2RoiRenderer, load_legacy_ae_checkpoint
from render_utils import (
    load_reference_tensor,
    mux_audio,
    predict_roi_sequence,
    write_silent_video,
)
from multimodal_embedding.infer_audio_to_rgb_roi import list_gt_roi_frames
from multimodal_embedding.roi_av_utils import get_runtime_device_summary
PAT_FRAME = re.compile(r"crop_f(?P<frame>\d+)_p\d+_mask$", re.IGNORECASE)


@dataclass
class Config:
    checkpoint_path: Path
    video_id: str
    landmark_root: Path = PROJECT_ROOT / "frontalized_facial81_with_only_trainsets"
    roi_root: Path = PROJECT_ROOT / "data/processed/Image"
    roi_ae_checkpoint: Path = PROJECT_ROOT / "0401_stage2/checkpoints/stage2_roi_v1/checkpoint_best.pth"
    out_dir: Path = PROJECT_ROOT / "0406_roionly/inference_gt"
    image_size: int = 96
    panel_size: int = 384
    batch_size: int = 128
    frame_fps: float = 30.0
    wav_path: Optional[Path] = None
    reference_roi_path: Optional[Path] = None


def print_runtime() -> None:
    device_name, vram_gb = get_runtime_device_summary()
    if vram_gb is None:
        print(f"Runtime device: {device_name}")
    else:
        print(f"Runtime device: {device_name} | VRAM={vram_gb:.1f} GB")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def choose_reference_roi(cfg: Config) -> Path:
    if cfg.reference_roi_path is not None:
        if not cfg.reference_roi_path.exists():
            raise FileNotFoundError(f"reference ROI not found: {cfg.reference_roi_path}")
        return cfg.reference_roi_path
    roi_frames = list_gt_roi_frames(cfg.roi_root, cfg.video_id)
    if not roi_frames:
        raise FileNotFoundError(f"No ROI frames found for {cfg.video_id} under {cfg.roi_root}")
    return roi_frames[len(roi_frames) // 2][1]


def load_geometry_sequence(landmark_root: Path, video_id: str, geometry_dim: int) -> Tuple[np.ndarray, List[int]]:
    video_dir = landmark_root / video_id
    if not video_dir.exists():
        raise FileNotFoundError(f"landmark directory not found: {video_dir}")
    items: List[Tuple[int, Path]] = []
    for path in video_dir.glob("crop_f*_p*_mask.npy"):
        match = PAT_FRAME.match(path.stem)
        if match is None:
            continue
        items.append((int(match.group("frame")), path))
    if not items:
        raise FileNotFoundError(f"No geometry npy files found for {video_id} under {video_dir}")
    items.sort(key=lambda x: x[0])
    frames = [frame_idx for frame_idx, _ in items]
    geometry = []
    for _, path in items:
        arr = np.load(path).astype(np.float32).reshape(-1)
        if arr.shape[0] < geometry_dim:
            raise ValueError(f"Geometry dim too small for {path}: got {arr.shape[0]}, need {geometry_dim}")
        geometry.append(arr[:geometry_dim])
    return np.stack(geometry, axis=0).astype(np.float32), frames


def load_model(cfg: Config, device: torch.device) -> tuple[Stage2RoiRenderer, np.ndarray, np.ndarray]:
    config_path = cfg.checkpoint_path.parent / "config.json"
    train_cfg = load_json(config_path)
    geometry_dim = int(train_cfg["geometry_dim"])
    latent_dim = int(train_cfg["latent_dim"])
    hidden_dim = int(train_cfg["hidden_dim"])
    dropout = float(train_cfg["dropout"])
    geometry_mean = np.asarray(train_cfg["geometry_mean"], dtype=np.float32)
    geometry_std = np.asarray(train_cfg["geometry_std"], dtype=np.float32)

    model = Stage2RoiRenderer(
        geometry_dim=geometry_dim,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)
    load_legacy_ae_checkpoint(model.ae, str(cfg.roi_ae_checkpoint))
    ckpt = torch.load(cfg.checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, geometry_mean, geometry_std


def run_inference(cfg: Config) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_runtime()
    model, geometry_mean, geometry_std = load_model(cfg, device)
    geometry_seq, frame_indices = load_geometry_sequence(cfg.landmark_root, cfg.video_id, geometry_dim=len(geometry_mean))
    reference_roi_path = choose_reference_roi(cfg)
    reference = load_reference_tensor(reference_roi_path, cfg.image_size, device)
    out_dir = cfg.out_dir / f"{cfg.video_id}_roionly"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_roi_npy = predict_roi_sequence(model, geometry_seq, geometry_mean, geometry_std, reference, cfg.batch_size)
    np.save(out_dir / "pred_roi.npy", pred_roi_npy)

    silent_mp4 = out_dir / f"{cfg.video_id}_predroi_silent.mp4"
    compare_mp4 = out_dir / f"{cfg.video_id}_landmark_vs_predroi.mp4"
    output_mp4 = out_dir / f"{cfg.video_id}_predroi_with_audio.mp4"
    write_silent_video(pred_roi_npy, geometry_seq, silent_mp4, cfg.frame_fps, cfg.panel_size)
    write_silent_video(pred_roi_npy, geometry_seq, compare_mp4, cfg.frame_fps, cfg.panel_size)
    if cfg.wav_path is not None:
        mux_audio(silent_mp4, cfg.wav_path, output_mp4)

    summary = {
        "video_id": cfg.video_id,
        "checkpoint_path": str(cfg.checkpoint_path),
        "reference_roi_path": str(reference_roi_path),
        "geometry_frames": len(frame_indices),
        "frame_indices": frame_indices,
        "pred_roi_npy": str(out_dir / "pred_roi.npy"),
        "silent_mp4": str(silent_mp4),
        "compare_mp4": str(compare_mp4),
        "output_mp4": str(output_mp4) if cfg.wav_path is not None else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output_mp4 if cfg.wav_path is not None else silent_mp4


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Infer 0406 ROI-only video from GT landmark80+teeth1 geometry.")
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--video-id", type=str, required=True)
    parser.add_argument("--landmark-root", type=Path, default=Config.landmark_root)
    parser.add_argument("--roi-root", type=Path, default=Config.roi_root)
    parser.add_argument("--roi-ae-checkpoint", type=Path, default=Config.roi_ae_checkpoint)
    parser.add_argument("--out-dir", type=Path, default=Config.out_dir)
    parser.add_argument("--image-size", type=int, default=Config.image_size)
    parser.add_argument("--panel-size", type=int, default=Config.panel_size)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--frame-fps", type=float, default=Config.frame_fps)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--reference-roi-path", type=Path, default=None)
    args = parser.parse_args()
    return Config(
        checkpoint_path=args.checkpoint_path,
        video_id=args.video_id,
        landmark_root=args.landmark_root,
        roi_root=args.roi_root,
        roi_ae_checkpoint=args.roi_ae_checkpoint,
        out_dir=args.out_dir,
        image_size=args.image_size,
        panel_size=args.panel_size,
        batch_size=args.batch_size,
        frame_fps=args.frame_fps,
        wav_path=args.wav_path,
        reference_roi_path=args.reference_roi_path,
    )


def main() -> None:
    cfg = parse_args()
    output_path = run_inference(cfg)
    print(f"Saved video: {output_path}")


if __name__ == "__main__":
    main()
