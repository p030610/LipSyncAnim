import argparse
import cv2
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, read_image
from torchvision.utils import save_image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.Mapping_network import LipAE
from multimodal_embedding.geometry_roi_models import AudioGeometryRegressor, AudioGeometrySequenceRegressor, GeometryRefToLatent
from multimodal_embedding.infer_audio_to_rgb_roi import (
    list_gt_roi_frames,
    mux_audio_to_mp4,
    resolve_dataset_audio_path,
    resolve_ffmpeg_path,
    resolve_video_id,
    tensor_to_bgr_frame,
    transcode_video_to_h264,
    write_video,
)
from multimodal_embedding.roi_av_utils import build_pose_map, get_runtime_device_summary, letterbox_tensor


@dataclass
class Config:
    audio_feature_path: Path
    geometry_checkpoint_path: Optional[Path]
    roi_checkpoint_path: Path
    reference_roi_path: Optional[Path] = None
    roi_root: Path = PROJECT_ROOT / "data/processed/Image"
    landmark_root: Path = PROJECT_ROOT / "data/processed/landmarks_final_fix"
    pose_root: Path = PROJECT_ROOT / "data/processed/pose"
    gt_video_root: Path = PROJECT_ROOT / "gt_videoclip"
    audio_root: Path = PROJECT_ROOT / "data/processed/audio"
    out_dir: Path = PROJECT_ROOT / "outputs/audio_landmark_ref_to_rgb_infer"
    image_size: int = 96
    batch_size: int = 128
    video_to_audio_scale: float = 5.0 / 3.0
    geometry_smooth_window: int = 1
    include_all_audio_steps: bool = False
    frame_fps: float = 30.0
    audio_step_fps: float = 0.0
    write_video: bool = True
    mux_audio: bool = True
    audio_filename: str = "vocals.wav"
    wav_path: Optional[Path] = None
    ffmpeg_path: Optional[Path] = None
    use_gt_video_compare: bool = True
    use_gt_geometry: bool = False


PAT_GT_VIDEO_STEM = re.compile(r"^(?P<subject>P\d+)_(?P<clip>\d{3})$", re.IGNORECASE)
MEDIAPIPE_OUTER_CONTOUR_IDXS = list(range(20))
MEDIAPIPE_INNER_CONTOUR_IDXS = list(range(20, 40))
MANUAL_OUTER_CONTOUR_IDXS = [0, 22, 23, 24, 38, 25, 35, 33, 37, 30, 3, 12, 19, 15, 17, 7, 20, 6, 5, 4]
MANUAL_INNER_CONTOUR_IDXS = [1, 29, 28, 27, 39, 26, 34, 32, 36, 31, 2, 13, 18, 14, 16, 8, 21, 9, 10, 11]


def print_runtime() -> None:
    device_name, vram_gb = get_runtime_device_summary()
    if vram_gb is None:
        print(f"Runtime device: {device_name}")
    else:
        print(f"Runtime device: {device_name} | VRAM={vram_gb:.1f} GB")


@lru_cache(maxsize=1)
def load_legacy40_to_mediapipe_permutation() -> Optional[np.ndarray]:
    processed_root = PROJECT_ROOT / "data/processed"
    preferred_candidates = [
        processed_root / "actual_views_cdefghi_v5(epoch=500)" / "mediapipe_to_legacy40_permutation.npy",
        processed_root / "actual_views_cdefghi_v4(epoch=300)" / "mediapipe_to_legacy40_permutation.npy",
        processed_root / "actual_views_cdefghi_v3(max_frames=20)" / "mediapipe_to_legacy40_permutation.npy",
        processed_root / "actual_views_cdefghi_v2(k=64)" / "mediapipe_to_legacy40_permutation.npy",
    ]
    candidates = [p for p in preferred_candidates if p.exists()]
    if not candidates and processed_root.exists():
        candidates = sorted(processed_root.rglob("mediapipe_to_legacy40_permutation.npy"))

    for path in candidates:
        try:
            perm = np.load(path).astype(np.int32).reshape(-1)
        except Exception:
            continue
        if perm.size != 40 or len(set(perm.tolist())) != 40:
            continue
        inv = np.empty_like(perm)
        inv[perm] = np.arange(perm.size, dtype=np.int32)
        return inv
    return None


def reorder_points_to_mediapipe_order(pts: np.ndarray) -> np.ndarray:
    inv_perm = load_legacy40_to_mediapipe_permutation()
    if inv_perm is None or pts.shape[0] != 40:
        return pts
    return pts[inv_perm]


def render_geometry_tensor(geometry: np.ndarray, canvas_size: int, title: str = "Geometry") -> torch.Tensor:
    pts = np.asarray(geometry[:80], dtype=np.float32).reshape(40, 2)
    teeth = float(geometry[80]) if geometry.shape[0] > 80 else 0.0
    finite = np.isfinite(pts).all(axis=1)
    canvas = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
    top_margin = max(24, canvas_size // 8)
    cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    if finite.any():
        pts = pts[finite]
        min_xy = pts.min(axis=0)
        max_xy = pts.max(axis=0)
        span = np.maximum(max_xy - min_xy, 1.0)
        draw_h = max(32, canvas_size - top_margin - 20)
        draw_w = max(32, canvas_size - 20)
        scale = 0.72 * min(draw_w, draw_h) / float(max(span))
        offset = np.array([canvas_size * 0.14, float(top_margin) + 6.0], dtype=np.float32)
        pts_scaled = (pts - min_xy) * scale + offset
        pts_scaled = np.round(pts_scaled).astype(np.int32)
        outer_ok = np.isfinite(pts_scaled[MANUAL_OUTER_CONTOUR_IDXS]).all()
        inner_ok = np.isfinite(pts_scaled[MANUAL_INNER_CONTOUR_IDXS]).all()
        if outer_ok:
            outer = pts_scaled[MANUAL_OUTER_CONTOUR_IDXS].reshape(-1, 1, 2)
            cv2.polylines(canvas, [outer], True, (0, 220, 220), 2, cv2.LINE_AA)
        if inner_ok:
            inner = pts_scaled[MANUAL_INNER_CONTOUR_IDXS].reshape(-1, 1, 2)
            cv2.polylines(canvas, [inner], True, (0, 220, 0), 2, cv2.LINE_AA)
        for point in pts_scaled:
            cv2.circle(canvas, tuple(int(v) for v in point), 2, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, f"teeth={teeth:.2f}", (8, canvas_size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    return torch.from_numpy(canvas[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0


def render_geometry_placeholder_tensor(canvas_size: int, message: str, title: str = "Geometry") -> torch.Tensor:
    canvas = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
    cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    top_margin = max(24, canvas_size // 8)
    cv2.putText(canvas, message, (8, top_margin + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
    return torch.from_numpy(canvas[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0


def resize_vis_tensor(img: torch.Tensor, target_size: int) -> torch.Tensor:
    if img.shape[-2:] == (target_size, target_size):
        return img
    return F.interpolate(img.unsqueeze(0), size=(target_size, target_size), mode="bilinear", align_corners=False)[0]


def decode_geometry_target_np(target_norm: np.ndarray, stats: Dict[str, np.ndarray | int | str]) -> np.ndarray:
    target_norm = np.asarray(target_norm, dtype=np.float32)
    target = target_norm * np.asarray(stats["target_std"], dtype=np.float32) + np.asarray(stats["target_mean"], dtype=np.float32)
    if str(stats.get("mode", "raw")) == "pca":
        return (target @ np.asarray(stats["pca_components"], dtype=np.float32) + np.asarray(stats["raw_mean"], dtype=np.float32)).astype(np.float32)
    return target.astype(np.float32)


def frame_to_audio_index(frame_idx: int, scale: float, offset: int, max_len: int) -> int:
    return min(max(int(round(frame_idx * float(scale) + int(offset))), 0), max_len - 1)


def resolve_gt_landmark_path(landmark_root: Path, video_id: str, frame_idx: int) -> Optional[Path]:
    video_dir = landmark_root / video_id
    if not video_dir.exists():
        return None
    direct = video_dir / f"crop_f{frame_idx}_p1_mask.npy"
    if direct.exists():
        return direct
    matches = sorted(video_dir.glob(f"crop_f{frame_idx}_p*_mask.npy"))
    if matches:
        return matches[0]
    return None


def resolve_gt_pose_path(pose_root: Path, video_id: str, frame_idx: int) -> Optional[Path]:
    video_dir = pose_root / video_id
    if not video_dir.exists():
        return None
    direct = video_dir / f"crop_f{frame_idx}_p1_mask.npy"
    if direct.exists():
        return direct
    matches = sorted(video_dir.glob(f"crop_f{frame_idx}_p*_mask.npy"))
    if matches:
        return matches[0]
    return None


def load_gt_pose_sequence_for_frames(
    pose_root: Path,
    video_id: str,
    frame_indices: List[int],
    pose_dim: int,
) -> tuple[np.ndarray, List[Optional[Path]], List[int]]:
    pose_seq: List[np.ndarray] = []
    paths: List[Optional[Path]] = []
    kept_positions: List[int] = []
    for pos, frame_idx in enumerate(frame_indices):
        pose_path = resolve_gt_pose_path(pose_root, video_id, frame_idx)
        if pose_path is None or not pose_path.exists():
            continue
        pose = np.load(pose_path).astype(np.float32).reshape(-1)
        if pose.shape[0] != pose_dim:
            continue
        pose_seq.append(pose)
        paths.append(pose_path)
        kept_positions.append(pos)
    if not pose_seq:
        raise FileNotFoundError(f"No GT pose files found for {video_id} under {pose_root}")
    return np.stack(pose_seq, axis=0).astype(np.float32), paths, kept_positions


def audio_to_frame_index(audio_idx: int, scale: float, offset: int) -> int:
    return int(round((float(audio_idx) - float(offset)) / float(scale)))


def build_audio_step_pose_sequence(
    pose_root: Path,
    video_id: str,
    audio_length: int,
    video_to_audio_scale: float,
    audio_offset: int,
    pose_dim: int,
) -> tuple[np.ndarray, List[Optional[Path]]]:
    pose_map = build_pose_map(pose_root)
    video_pose_items = sorted(
        [(frame_idx, path) for (vid, frame_idx), path in pose_map.items() if vid == video_id],
        key=lambda x: x[0],
    )
    if not video_pose_items:
        raise FileNotFoundError(f"No pose entries found for {video_id} under {pose_root}")
    frame_indices = np.asarray([frame_idx for frame_idx, _ in video_pose_items], dtype=np.int32)
    pose_values = [np.load(path).astype(np.float32).reshape(-1) for _, path in video_pose_items]
    for pose in pose_values:
        if pose.shape[0] != pose_dim:
            raise ValueError(f"Unexpected pose dim for {video_id}: expected {pose_dim}, got {pose.shape[0]}")
    pose_stack = np.stack(pose_values, axis=0).astype(np.float32)
    pose_paths = [path for _, path in video_pose_items]

    seq: List[np.ndarray] = []
    used_paths: List[Optional[Path]] = []
    for audio_idx in range(audio_length):
        target_frame = audio_to_frame_index(audio_idx, video_to_audio_scale, audio_offset)
        nearest = int(np.argmin(np.abs(frame_indices - target_frame)))
        seq.append(pose_stack[nearest])
        used_paths.append(pose_paths[nearest])
    return np.stack(seq, axis=0).astype(np.float32), used_paths


def load_gt_geometry_sequence_for_frames(
    landmark_root: Path, video_id: str, frame_indices: List[int]
) -> tuple[np.ndarray, List[Optional[Path]], List[int]]:
    geometry: List[np.ndarray] = []
    paths: List[Optional[Path]] = []
    kept_positions: List[int] = []
    for pos, frame_idx in enumerate(frame_indices):
        landmark_path = resolve_gt_landmark_path(landmark_root, video_id, frame_idx)
        if landmark_path is None or not landmark_path.exists():
            continue
        geometry.append(np.load(landmark_path).astype(np.float32))
        paths.append(landmark_path)
        kept_positions.append(pos)
    if not geometry:
        raise FileNotFoundError(f"No GT landmark files found for {video_id} under {landmark_root}")
    return np.stack(geometry, axis=0).astype(np.float32), paths, kept_positions


def resolve_gt_video_path(gt_video_root: Path, video_id: str) -> Optional[Path]:
    subject, clip_str = video_id.split("_", 1)
    candidates: List[Path] = []
    try:
        clip_idx = int(clip_str)
        candidates.append(gt_video_root / f"{subject}_{clip_idx:03d}.mp4")
        candidates.append(gt_video_root / f"{subject}_{clip_idx:03d}.avi")
        candidates.append(gt_video_root / f"{subject}_{clip_idx:03d}.mov")
        candidates.append(gt_video_root / f"{subject}_{clip_idx:03d}.mkv")
    except ValueError:
        pass
    candidates.extend(
        [
            gt_video_root / f"{video_id}.mp4",
            gt_video_root / f"{video_id}.avi",
            gt_video_root / f"{video_id}.mov",
            gt_video_root / f"{video_id}.mkv",
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    return None


def open_video_writer_with_fallback(out_path: Path, fps: float, width: int, height: int) -> tuple[cv2.VideoWriter, Path]:
    raw_mp4 = out_path.with_name(f"{out_path.stem}__raw.mp4")
    raw_avi = out_path.with_name(f"{out_path.stem}__raw.avi")
    attempts = [
        (raw_mp4, "mp4v"),
        (raw_mp4, "avc1"),
        (raw_avi, "XVID"),
        (raw_avi, "MJPG"),
    ]
    for candidate_path, codec in attempts:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(candidate_path), fourcc, float(fps), (width, height))
        if writer.isOpened():
            return writer, candidate_path
    raise RuntimeError(f"Failed to open VideoWriter for {out_path}")


def build_fullframe_compare_frame(gt_frame_bgr: np.ndarray, pred_rgb: torch.Tensor, panel_width: int) -> np.ndarray:
    gt_h, gt_w = gt_frame_bgr.shape[:2]
    pred_bgr = tensor_to_bgr_frame(pred_rgb)
    target_size = min(panel_width - 32, gt_h - 64)
    target_size = max(96, target_size)
    pred_resized = cv2.resize(pred_bgr, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    panel = np.zeros((gt_h, panel_width, 3), dtype=np.uint8)
    y0 = (gt_h - target_size) // 2
    x0 = (panel_width - target_size) // 2
    panel[y0 : y0 + target_size, x0 : x0 + target_size] = pred_resized
    cv2.putText(panel, "Pred ROI", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (220, 220, 220), 2, cv2.LINE_AA)
    cv2.putText(gt_frame_bgr, "GT Video", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (220, 220, 220), 2, cv2.LINE_AA)
    return np.concatenate([gt_frame_bgr, panel], axis=1)


def write_gt_video_compare_stream(
    gt_video_path: Path,
    pred_all: torch.Tensor,
    out_path: Path,
    video_to_audio_scale: float,
    audio_offset: int,
    forced_fps: float,
) -> tuple[Path, int, float]:
    cap = cv2.VideoCapture(str(gt_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open GT video: {gt_video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1e-6:
        fps = forced_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    panel_width = max(384, height // 2)
    writer, resolved_out_path = open_video_writer_with_fallback(out_path, fps, width + panel_width, height)
    frame_count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            audio_idx = frame_to_audio_index(frame_count, video_to_audio_scale, audio_offset, len(pred_all))
            compare = build_fullframe_compare_frame(frame.copy(), pred_all[audio_idx], panel_width=panel_width)
            writer.write(compare)
            frame_count += 1
    finally:
        cap.release()
        writer.release()
    ffmpeg_path = resolve_ffmpeg_path(None)
    if ffmpeg_path is None:
        raise RuntimeError(
            f"ffmpeg executable not found. H.264 export requires ffmpeg for {out_path.name}."
        )
    try:
        transcode_video_to_h264(ffmpeg_path, resolved_out_path, out_path)
    finally:
        if resolved_out_path.exists():
            resolved_out_path.unlink()
    return out_path, frame_count, fps


def mux_media_audio_to_mp4(ffmpeg_path: Path, video_path: Path, media_path: Path, out_path: Path) -> None:
    command = [
        str(ffmpeg_path),
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(media_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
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


def load_geometry_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, Dict[str, np.ndarray | int | str], int, Dict[str, int]]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    context_frames = int(config.get("context_frames", 2))
    model_kind = str(config.get("model_kind", "frame_mlp"))
    geometry_target_dim = int(ckpt.get("geometry_target_dim", config.get("geometry_target_dim", config.get("geometry_dim", 81))))
    teacher_embed_dim = int(config.get("teacher_embed_dim", 0))
    if teacher_embed_dim <= 0 and any(str(k).startswith("teacher_embed_head.") for k in ckpt.get("model", {}).keys()):
        head_weight = ckpt["model"].get("teacher_embed_head.weight")
        if head_weight is not None:
            teacher_embed_dim = int(head_weight.shape[0])
    if model_kind == "sequence_gru":
        model = AudioGeometrySequenceRegressor(
            feature_dim=int(config.get("feature_dim", 768)),
            context_frames=context_frames,
            hidden_dim=int(config.get("hidden_dim", 1024)),
            latent_dim=int(config.get("latent_dim", 768)),
            geometry_dim=geometry_target_dim,
            teacher_embed_dim=teacher_embed_dim,
            num_viseme_classes=int(config.get("num_viseme_classes", 64)),
            temporal_layers=int(config.get("temporal_layers", 2)),
            dropout=float(config.get("dropout", 0.1)),
        ).to(device)
    else:
        model = AudioGeometryRegressor(
            feature_dim=int(config.get("feature_dim", 768)),
            context_frames=context_frames,
            hidden_dim=int(config.get("hidden_dim", 1024)),
            latent_dim=int(config.get("latent_dim", 768)),
            geometry_dim=int(config.get("geometry_dim", 81)),
            teacher_embed_dim=teacher_embed_dim,
            dropout=float(config.get("dropout", 0.1)),
        ).to(device)
    state = ckpt.get("model")
    if state is None:
        raise KeyError(f"Unexpected geometry checkpoint keys: {sorted(ckpt.keys())}")
    model.load_state_dict(state)
    model.eval()
    target_stats = {
        "mode": str(ckpt.get("geometry_target_mode", config.get("geometry_target_mode", "raw"))),
        "target_mean": np.asarray(ckpt.get("target_mean", ckpt["geometry_mean"]), dtype=np.float32),
        "target_std": np.asarray(ckpt.get("target_std", ckpt["geometry_std"]), dtype=np.float32),
        "raw_mean": np.asarray(ckpt.get("pca_raw_mean", ckpt.get("raw_geometry_mean", ckpt["geometry_mean"])), dtype=np.float32),
        "raw_std": np.asarray(ckpt.get("raw_geometry_std", ckpt["geometry_std"]), dtype=np.float32),
        "target_dim": int(ckpt.get("geometry_target_dim", geometry_target_dim)),
    }
    if "pca_components" in ckpt:
        target_stats["pca_components"] = np.asarray(ckpt["pca_components"], dtype=np.float32)
    clip_audio_offsets = {str(k): int(v) for k, v in ckpt.get("clip_audio_offsets", {}).items()}
    return model, target_stats, context_frames, clip_audio_offsets


def load_roi_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[LipAE, GeometryRefToLatent, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    latent_dim = int(config.get("latent_dim", 768))
    geometry_dim = int(config.get("geometry_dim", 81))
    pose_dim = int(config.get("pose_dim", 0))
    hidden_dim = int(config.get("hidden_dim", 1024))
    dropout = float(config.get("dropout", 0.1))

    image_size = int(config.get("image_size", 96))
    vis_model = LipAE(latent_dim, output_size=image_size).to(device)
    fuser = GeometryRefToLatent(
        geometry_dim=geometry_dim,
        pose_dim=pose_dim,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)
    vis_state = ckpt.get("vis")
    fuser_state = ckpt.get("fuser")
    if vis_state is None or fuser_state is None:
        raise KeyError(f"Unexpected ROI checkpoint keys: {sorted(ckpt.keys())}")
    vis_model.load_state_dict(vis_state)
    fuser.load_state_dict(fuser_state)
    vis_model.eval()
    fuser.eval()
    geometry_mean = np.asarray(ckpt["geometry_mean"], dtype=np.float32)
    geometry_std = np.asarray(ckpt["geometry_std"], dtype=np.float32)
    pose_mean = np.asarray(ckpt.get("pose_mean", np.zeros((pose_dim,), dtype=np.float32)), dtype=np.float32)
    pose_std = np.asarray(ckpt.get("pose_std", np.ones((pose_dim,), dtype=np.float32)), dtype=np.float32)
    return vis_model, fuser, geometry_mean, geometry_std, pose_mean, pose_std, pose_dim


def make_audio_windows(audio_seq: np.ndarray, context_frames: int) -> np.ndarray:
    windows = []
    for center_idx in range(len(audio_seq)):
        rows = []
        for offset in range(-context_frames, context_frames + 1):
            idx = min(max(center_idx + offset, 0), len(audio_seq) - 1)
            rows.append(audio_seq[idx])
        windows.append(np.concatenate(rows, axis=0))
    return np.asarray(windows, dtype=np.float32)


def predict_geometry_sequence(
    audio_seq: np.ndarray,
    model: torch.nn.Module,
    batch_size: int,
    device: torch.device,
    target_stats: Dict[str, np.ndarray | int | str],
    context_frames: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    windows = make_audio_windows(audio_seq, context_frames)
    with torch.inference_mode():
        if isinstance(model, AudioGeometrySequenceRegressor):
            seq = torch.from_numpy(windows).unsqueeze(0).to(device)
            _, target_norm, pred_teacher_embed, pred_viseme_logits = model(seq)
            teacher_np = None if pred_teacher_embed is None else pred_teacher_embed[0].cpu().numpy().astype(np.float32)
            logits_np = None if pred_viseme_logits is None else pred_viseme_logits[0].cpu().numpy().astype(np.float32)
            return decode_geometry_target_np(target_norm[0].cpu().numpy(), target_stats), teacher_np, logits_np
        outputs: List[np.ndarray] = []
        teacher_outputs: List[np.ndarray] = []
        for start in tqdm(range(0, len(windows), batch_size), desc="Predicting geometry", leave=False):
            chunk = torch.from_numpy(windows[start : start + batch_size]).to(device)
            _, target_norm, pred_teacher = model(chunk)
            outputs.append(decode_geometry_target_np(target_norm.cpu().numpy(), target_stats))
            if pred_teacher is not None:
                teacher_outputs.append(pred_teacher.cpu().numpy().astype(np.float32))
        teacher_np = None if not teacher_outputs else np.concatenate(teacher_outputs, axis=0)
        return np.concatenate(outputs, axis=0), teacher_np, None


def smooth_geometry_sequence(geometry_seq: np.ndarray, window: int) -> np.ndarray:
    window = int(window)
    if window <= 1 or len(geometry_seq) <= 2:
        return geometry_seq
    radius = window // 2
    padded = np.pad(geometry_seq, ((radius, radius), (0, 0)), mode="edge")
    kernel = np.ones((window,), dtype=np.float32) / float(window)
    smoothed = []
    for idx in range(len(geometry_seq)):
        chunk = padded[idx : idx + window]
        smoothed.append((chunk * kernel[:, None]).sum(axis=0))
    return np.asarray(smoothed, dtype=np.float32)


def encode_reference_roi(reference_roi_path: Path, vis_model: LipAE, image_size: int, device: torch.device) -> torch.Tensor:
    ref = read_image(str(reference_roi_path), mode=ImageReadMode.RGB)
    ref = letterbox_tensor(ref, image_size, pad_value=0).unsqueeze(0).to(device)
    with torch.inference_mode():
        return vis_model.encoder(ref)


def reconstruct_from_geometry_sequence(
    geometry_seq_raw: np.ndarray,
    pose_seq_raw: np.ndarray | None,
    z_ref: torch.Tensor,
    vis_model: LipAE,
    fuser: GeometryRefToLatent,
    batch_size: int,
    device: torch.device,
    geometry_mean: np.ndarray,
    geometry_std: np.ndarray,
    pose_mean: np.ndarray,
    pose_std: np.ndarray,
) -> torch.Tensor:
    mean_t = torch.from_numpy(geometry_mean).to(device)
    std_t = torch.from_numpy(geometry_std).to(device)
    pose_mean_t = torch.from_numpy(pose_mean).to(device)
    pose_std_t = torch.from_numpy(pose_std).to(device)
    outputs: List[torch.Tensor] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(geometry_seq_raw), batch_size), desc="Reconstructing RGB", leave=False):
            geom_raw = torch.from_numpy(geometry_seq_raw[start : start + batch_size]).to(device)
            geom_norm = (geom_raw - mean_t) / std_t
            pose_norm = None
            if pose_seq_raw is not None and pose_seq_raw.shape[-1] > 0:
                pose_raw = torch.from_numpy(pose_seq_raw[start : start + batch_size]).to(device)
                pose_norm = (pose_raw - pose_mean_t) / pose_std_t
            z_ref_batch = z_ref.expand(len(geom_raw), -1)
            z_pred, _ = fuser(z_ref_batch, geom_norm, pose_norm)
            recon = vis_model.decoder(z_pred).clamp(0.0, 1.0)
            outputs.append(recon.cpu())
    return torch.cat(outputs, dim=0)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Infer RGB ROI via audio -> landmark/teeth -> landmark+ref ROI pipeline.")
    parser.add_argument("--audio-feature-path", type=Path, required=True)
    parser.add_argument("--geometry-checkpoint-path", type=Path, default=None)
    parser.add_argument("--roi-checkpoint-path", type=Path, required=True)
    parser.add_argument("--reference-roi-path", type=Path, default=None)
    parser.add_argument("--roi-root", type=Path, default=Config.roi_root)
    parser.add_argument("--landmark-root", type=Path, default=Config.landmark_root)
    parser.add_argument("--pose-root", type=Path, default=Config.pose_root)
    parser.add_argument("--gt-video-root", type=Path, default=Config.gt_video_root)
    parser.add_argument("--audio-root", type=Path, default=Config.audio_root)
    parser.add_argument("--out-dir", type=Path, default=Config.out_dir)
    parser.add_argument("--image-size", type=int, default=Config.image_size)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--video-to-audio-scale", type=float, default=Config.video_to_audio_scale)
    parser.add_argument("--geometry-smooth-window", type=int, default=Config.geometry_smooth_window)
    parser.add_argument("--include-all-audio-steps", action="store_true")
    parser.add_argument("--frame-fps", type=float, default=Config.frame_fps)
    parser.add_argument("--audio-step-fps", type=float, default=Config.audio_step_fps)
    parser.add_argument("--no-write-video", action="store_true")
    parser.add_argument("--no-mux-audio", action="store_true")
    parser.add_argument("--audio-filename", type=str, default=Config.audio_filename)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--ffmpeg-path", type=Path, default=None)
    parser.add_argument("--no-use-gt-video-compare", action="store_true")
    parser.add_argument("--use-gt-geometry", action="store_true")
    args = parser.parse_args()

    if not args.use_gt_geometry and args.geometry_checkpoint_path is None:
        parser.error("--geometry-checkpoint-path is required unless --use-gt-geometry is set")

    return Config(
        audio_feature_path=args.audio_feature_path,
        geometry_checkpoint_path=args.geometry_checkpoint_path,
        roi_checkpoint_path=args.roi_checkpoint_path,
        reference_roi_path=args.reference_roi_path,
        roi_root=args.roi_root,
        landmark_root=args.landmark_root,
        pose_root=args.pose_root,
        gt_video_root=args.gt_video_root,
        audio_root=args.audio_root,
        out_dir=args.out_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        video_to_audio_scale=args.video_to_audio_scale,
        geometry_smooth_window=args.geometry_smooth_window,
        include_all_audio_steps=args.include_all_audio_steps,
        frame_fps=args.frame_fps,
        audio_step_fps=args.audio_step_fps,
        write_video=not args.no_write_video,
        mux_audio=not args.no_mux_audio,
        audio_filename=args.audio_filename,
        wav_path=args.wav_path,
        ffmpeg_path=args.ffmpeg_path,
        use_gt_video_compare=not args.no_use_gt_video_compare,
        use_gt_geometry=args.use_gt_geometry,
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
    expected_frame_count_from_audio = int(round(len(audio_seq) / cfg.video_to_audio_scale))

    gt_frames = list_gt_roi_frames(cfg.roi_root, video_id)
    gt_source_video_path = resolve_gt_video_path(cfg.gt_video_root, video_id) if cfg.use_gt_video_compare else None
    if cfg.reference_roi_path is None:
        if not gt_frames:
            raise FileNotFoundError("No GT ROI frames found for this clip. Provide --reference-roi-path explicitly.")
        reference_roi_path = gt_frames[0][1]
    else:
        reference_roi_path = cfg.reference_roi_path
    if not reference_roi_path.exists():
        raise FileNotFoundError(f"reference ROI not found: {reference_roi_path}")
    print(f"Reference ROI: {reference_roi_path}")

    vis_model, fuser, roi_geom_mean, roi_geom_std, roi_pose_mean, roi_pose_std, roi_pose_dim = load_roi_model(cfg.roi_checkpoint_path, device)
    cfg.image_size = int(getattr(vis_model, "output_size", cfg.image_size))
    gt_frame_indices = [frame_idx for frame_idx, _ in gt_frames]
    pose_seq: np.ndarray | None = None
    gt_pose_paths: List[Optional[Path]] = []
    if cfg.use_gt_geometry:
        if not gt_frames:
            raise FileNotFoundError("GT ROI frames are required when --use-gt-geometry is set.")
        geometry_seq, gt_geometry_paths, kept_positions = load_gt_geometry_sequence_for_frames(cfg.landmark_root, video_id, gt_frame_indices)
        gt_frames = [gt_frames[pos] for pos in kept_positions]
        gt_frame_indices = [frame_idx for frame_idx, _ in gt_frames]
        if roi_pose_dim > 0:
            pose_seq, gt_pose_paths, pose_kept_positions = load_gt_pose_sequence_for_frames(cfg.pose_root, video_id, gt_frame_indices, roi_pose_dim)
            if pose_kept_positions != list(range(len(gt_frames))):
                geometry_seq = geometry_seq[pose_kept_positions]
                gt_geometry_paths = [gt_geometry_paths[pos] for pos in pose_kept_positions]
                gt_frames = [gt_frames[pos] for pos in pose_kept_positions]
                gt_frame_indices = [frame_idx for frame_idx, _ in gt_frames]
        clip_audio_offset = 0
        geometry_source = "gt"
        print("Geometry source: GT landmarks")
    else:
        geom_model, geom_target_stats, context_frames, clip_audio_offsets = load_geometry_model(cfg.geometry_checkpoint_path, device)
        clip_audio_offset = int(clip_audio_offsets.get(video_id, 0))
        print(f"Geometry audio offset: {clip_audio_offset}")
        geometry_seq, pred_teacher_embed, pred_viseme_logits = predict_geometry_sequence(
            audio_seq=audio_seq,
            model=geom_model,
            batch_size=cfg.batch_size,
            device=device,
            target_stats=geom_target_stats,
            context_frames=context_frames,
        )
        geometry_seq = smooth_geometry_sequence(geometry_seq, cfg.geometry_smooth_window)
        gt_geometry_paths = [resolve_gt_landmark_path(cfg.landmark_root, video_id, frame_idx) for frame_idx in gt_frame_indices]
        if roi_pose_dim > 0:
            pose_seq, gt_pose_paths = build_audio_step_pose_sequence(
                pose_root=cfg.pose_root,
                video_id=video_id,
                audio_length=len(geometry_seq),
                video_to_audio_scale=cfg.video_to_audio_scale,
                audio_offset=clip_audio_offset,
                pose_dim=roi_pose_dim,
            )
        geometry_source = "pred"
    pred_teacher_embed_path: Path | None = None
    pred_viseme_logits_path: Path | None = None
    np.save(cfg.out_dir / "pred_geometry_sequence.npy", geometry_seq.astype(np.float32))
    if not cfg.use_gt_geometry and pred_teacher_embed is not None:
        pred_teacher_embed_path = cfg.out_dir / "pred_teacher_embed_sequence.npy"
        np.save(pred_teacher_embed_path, pred_teacher_embed.astype(np.float32))
    if not cfg.use_gt_geometry and pred_viseme_logits is not None:
        pred_viseme_logits_path = cfg.out_dir / "pred_viseme_logits.npy"
        np.save(pred_viseme_logits_path, pred_viseme_logits.astype(np.float32))
    if pose_seq is not None:
        np.save(cfg.out_dir / "input_pose_sequence.npy", pose_seq.astype(np.float32))

    z_ref = encode_reference_roi(reference_roi_path, vis_model, cfg.image_size, device)
    pred_all = reconstruct_from_geometry_sequence(
        geometry_seq_raw=geometry_seq,
        pose_seq_raw=pose_seq,
        z_ref=z_ref,
        vis_model=vis_model,
        fuser=fuser,
        batch_size=cfg.batch_size,
        device=device,
        geometry_mean=roi_geom_mean,
        geometry_std=roi_geom_std,
        pose_mean=roi_pose_mean,
        pose_std=roi_pose_std,
    )

    reference_out = cfg.out_dir / "reference_roi.png"
    save_image(letterbox_tensor(read_image(str(reference_roi_path), mode=ImageReadMode.RGB), cfg.image_size), reference_out)

    pred_dir = cfg.out_dir / "pred_frames"
    gt_dir = cfg.out_dir / "gt_frames"
    cmp_dir = cfg.out_dir / "compare_frames"
    geom_dir = cfg.out_dir / "geometry_frames"
    gt_geom_dir = cfg.out_dir / "gt_geometry_frames"
    gt_vs_pred_geom_dir = cfg.out_dir / "gt_vs_pred_geometry_frames"
    geom_pred_dir = cfg.out_dir / "geometry_plus_pred_frames"
    pred_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    cmp_dir.mkdir(parents=True, exist_ok=True)
    geom_dir.mkdir(parents=True, exist_ok=True)
    gt_geom_dir.mkdir(parents=True, exist_ok=True)
    gt_vs_pred_geom_dir.mkdir(parents=True, exist_ok=True)
    geom_pred_dir.mkdir(parents=True, exist_ok=True)

    manifest: List[Dict[str, object]] = []
    pred_video_frames: List[np.ndarray] = []
    gt_video_frames: List[np.ndarray] = []
    cmp_video_frames: List[np.ndarray] = []
    geom_video_frames: List[np.ndarray] = []
    gt_geom_video_frames: List[np.ndarray] = []
    gt_vs_pred_geom_video_frames: List[np.ndarray] = []
    geom_pred_video_frames: List[np.ndarray] = []
    geometry_canvas_size = cfg.image_size * 3

    if gt_frames:
        print(f"GT ROI frames found: {len(gt_frames)}")
        for gt_geom_seq_idx, (frame_idx, gt_path) in enumerate(tqdm(gt_frames, desc="Saving frame-aligned outputs", leave=False)):
            if cfg.use_gt_geometry:
                seq_idx = gt_geom_seq_idx
                pred = pred_all[seq_idx]
                geom_raw = geometry_seq[seq_idx]
                gt_landmark_path = gt_geometry_paths[seq_idx] if seq_idx < len(gt_geometry_paths) else None
                gt_pose_path = gt_pose_paths[seq_idx] if seq_idx < len(gt_pose_paths) else None
                gt_geom_seq_idx += 1
            else:
                seq_idx = frame_to_audio_index(frame_idx, cfg.video_to_audio_scale, clip_audio_offset, len(pred_all))
                pred = pred_all[seq_idx]
                geom_raw = geometry_seq[seq_idx]
                gt_landmark_path = resolve_gt_landmark_path(cfg.landmark_root, video_id, frame_idx)
                gt_pose_path = resolve_gt_pose_path(cfg.pose_root, video_id, frame_idx) if roi_pose_dim > 0 else None
            gt = letterbox_tensor(read_image(str(gt_path), mode=ImageReadMode.RGB), cfg.image_size)
            geom_title = "Input GT" if cfg.use_gt_geometry else "Pred"
            geom = render_geometry_tensor(geom_raw, geometry_canvas_size, title=geom_title)
            if gt_landmark_path is not None and gt_landmark_path.exists():
                gt_geometry_raw = np.load(gt_landmark_path).astype(np.float32)
                gt_geom = render_geometry_tensor(gt_geometry_raw, geometry_canvas_size, title="GT")
                gt_geometry_found = True
            else:
                gt_geom = render_geometry_placeholder_tensor(geometry_canvas_size, "missing gt geom", title="GT")
                gt_geometry_found = False
            pred_vis = resize_vis_tensor(pred, geometry_canvas_size)
            pred_path = pred_dir / f"{video_id}_f{frame_idx:04d}_pred.png"
            gt_out_path = gt_dir / f"{video_id}_f{frame_idx:04d}_gt.png"
            cmp_path = cmp_dir / f"{video_id}_f{frame_idx:04d}_compare.png"
            geom_path = geom_dir / f"{video_id}_f{frame_idx:04d}_geometry.png"
            gt_geom_path = gt_geom_dir / f"{video_id}_f{frame_idx:04d}_gt_geometry.png"
            gt_vs_pred_geom_path = gt_vs_pred_geom_dir / f"{video_id}_f{frame_idx:04d}_gt_vs_pred_geometry.png"
            geom_pred_path = geom_pred_dir / f"{video_id}_f{frame_idx:04d}_geometry_plus_pred.png"
            save_image(pred, pred_path)
            save_image(gt, gt_out_path)
            save_image(torch.cat([gt, pred], dim=2), cmp_path)
            save_image(geom, geom_path)
            save_image(gt_geom, gt_geom_path)
            save_image(torch.cat([gt_geom, geom], dim=2), gt_vs_pred_geom_path)
            save_image(torch.cat([geom, pred_vis], dim=2), geom_pred_path)
            pred_video_frames.append(tensor_to_bgr_frame(pred))
            gt_video_frames.append(tensor_to_bgr_frame(gt))
            cmp_video_frames.append(tensor_to_bgr_frame(torch.cat([gt, pred], dim=2)))
            geom_video_frames.append(tensor_to_bgr_frame(geom))
            gt_geom_video_frames.append(tensor_to_bgr_frame(gt_geom))
            gt_vs_pred_geom_video_frames.append(tensor_to_bgr_frame(torch.cat([gt_geom, geom], dim=2)))
            geom_pred_video_frames.append(tensor_to_bgr_frame(torch.cat([geom, pred_vis], dim=2)))
            manifest.append(
                {
                    "frame_idx": frame_idx,
                    "audio_idx": None if cfg.use_gt_geometry else seq_idx,
                    "geometry_seq_idx": seq_idx,
                    "gt_path": str(gt_path),
                    "gt_landmark_path": str(gt_landmark_path) if gt_landmark_path is not None and gt_geometry_found else None,
                    "gt_pose_path": str(gt_pose_path) if gt_pose_path is not None else None,
                    "pred_path": str(pred_path),
                    "compare_path": str(cmp_path),
                    "geometry_path": str(geom_path),
                    "gt_geometry_path": str(gt_geom_path),
                    "gt_vs_pred_geometry_path": str(gt_vs_pred_geom_path),
                    "geometry_plus_pred_path": str(geom_pred_path),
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
            pred_video_path = write_video(pred_video_frames, cfg.out_dir / f"{video_id}_pred.mp4", cfg.frame_fps)
            gt_video_path = write_video(gt_video_frames, cfg.out_dir / f"{video_id}_gt.mp4", cfg.frame_fps)
            cmp_video_path = write_video(cmp_video_frames, cfg.out_dir / f"{video_id}_compare.mp4", cfg.frame_fps)
            video_outputs.update(
                {
                    "pred_video_mp4": pred_video_path,
                    "gt_video_mp4": gt_video_path,
                    "compare_video_mp4": cmp_video_path,
                }
            )
            if geom_video_frames:
                geometry_video_path = write_video(geom_video_frames, cfg.out_dir / f"{video_id}_geometry.mp4", cfg.frame_fps)
                video_outputs["geometry_video_mp4"] = geometry_video_path
            if gt_geom_video_frames:
                gt_geometry_video_path = write_video(gt_geom_video_frames, cfg.out_dir / f"{video_id}_gt_geometry.mp4", cfg.frame_fps)
                video_outputs["gt_geometry_video_mp4"] = gt_geometry_video_path
            if gt_vs_pred_geom_video_frames:
                gt_vs_pred_geometry_video_path = write_video(
                    gt_vs_pred_geom_video_frames,
                    cfg.out_dir / f"{video_id}_gt_vs_pred_geometry.mp4",
                    cfg.frame_fps,
                )
                video_outputs["gt_vs_pred_geometry_video_mp4"] = gt_vs_pred_geometry_video_path
            if geom_pred_video_frames:
                geometry_pred_video_path = write_video(
                    geom_pred_video_frames,
                    cfg.out_dir / f"{video_id}_geometry_plus_pred.mp4",
                    cfg.frame_fps,
                )
                video_outputs["geometry_plus_pred_video_mp4"] = geometry_pred_video_path
        if all_audio_video_frames:
            audio_step_fps = cfg.audio_step_fps if cfg.audio_step_fps > 0 else cfg.frame_fps * cfg.video_to_audio_scale
            all_audio_video_path = write_video(all_audio_video_frames, cfg.out_dir / f"{video_id}_all_audio_steps.mp4", audio_step_fps)
            video_outputs["all_audio_steps_video_mp4"] = all_audio_video_path
        if gt_source_video_path is not None and not cfg.use_gt_geometry:
            full_compare_path, gt_video_frame_count, gt_video_fps = write_gt_video_compare_stream(
                gt_video_path=gt_source_video_path,
                pred_all=pred_all,
                out_path=cfg.out_dir / f"{video_id}_gt_full_compare.mp4",
                video_to_audio_scale=cfg.video_to_audio_scale,
                audio_offset=clip_audio_offset,
                forced_fps=cfg.frame_fps,
            )
            video_outputs["gt_full_compare_video_mp4"] = full_compare_path
        elif gt_source_video_path is not None and cfg.use_gt_geometry:
            gt_video_frame_count = 0
            gt_video_fps = cfg.frame_fps
            print("GT full compare skipped in --use-gt-geometry mode because predictions are frame-aligned, not audio-step aligned.")
        else:
            gt_video_frame_count = 0
            gt_video_fps = cfg.frame_fps
    else:
        gt_video_frame_count = 0
        gt_video_fps = cfg.frame_fps

    if gt_video_frame_count > 0 and gt_frames:
        if len(gt_frames) != gt_video_frame_count:
            print(
                f"Warning: ROI GT frame count ({len(gt_frames)}) does not match GT video frame count ({gt_video_frame_count}). "
                "ROI-based compare videos are not reliable for sync evaluation; use gt_full_compare instead."
            )
    elif gt_frames and abs(len(gt_frames) - expected_frame_count_from_audio) > 1:
        print(
            f"Warning: ROI GT frame count ({len(gt_frames)}) does not match expected frame count from audio "
            f"({expected_frame_count_from_audio}). ROI-based compare videos may be unreliable for sync evaluation."
        )

    muxed_outputs: Dict[str, Path] = {}
    resolved_wav_path = cfg.wav_path if cfg.wav_path is not None else resolve_dataset_audio_path(cfg.audio_root, video_id, cfg.audio_filename)
    resolved_ffmpeg_path = resolve_ffmpeg_path(cfg.ffmpeg_path)
    audio_source_path = gt_source_video_path if gt_source_video_path is not None else resolved_wav_path
    audio_source_kind = "gt_video" if gt_source_video_path is not None else "wav"
    if cfg.mux_audio and video_outputs:
        if audio_source_path is None:
            print(f"Audio mux skipped: could not find GT video or {cfg.audio_filename} for {video_id}.")
        elif resolved_ffmpeg_path is None:
            print("Audio mux skipped: ffmpeg executable not found.")
        else:
            for key, video_path in video_outputs.items():
                muxed_path = video_path.with_name(f"{video_path.stem}_with_audio.mp4")
                if audio_source_kind == "gt_video":
                    mux_media_audio_to_mp4(resolved_ffmpeg_path, video_path, audio_source_path, muxed_path)
                else:
                    mux_audio_to_mp4(resolved_ffmpeg_path, video_path, audio_source_path, muxed_path)
                muxed_outputs[f"{key}_with_audio"] = muxed_path

    np.save(cfg.out_dir / "pred_sequence.npy", pred_all.numpy().astype(np.float32))
    summary = {
        "video_id": video_id,
        "audio_feature_path": str(cfg.audio_feature_path),
        "geometry_checkpoint_path": str(cfg.geometry_checkpoint_path) if cfg.geometry_checkpoint_path is not None else None,
        "roi_checkpoint_path": str(cfg.roi_checkpoint_path),
        "pose_root": str(cfg.pose_root),
        "roi_pose_dim": roi_pose_dim,
        "geometry_source": geometry_source,
        "reference_roi_path": str(reference_roi_path),
        "gt_source_video_path": str(gt_source_video_path) if gt_source_video_path is not None else None,
        "gt_video_frame_count": gt_video_frame_count,
        "gt_video_fps": gt_video_fps,
        "audio_shape": list(audio_seq.shape),
        "clip_audio_offset": clip_audio_offset,
        "gt_frames_found": len(gt_frames),
        "expected_frame_count_from_audio": expected_frame_count_from_audio,
        "pred_sequence_npy": str(cfg.out_dir / "pred_sequence.npy"),
        "pred_geometry_sequence_npy": str(cfg.out_dir / "pred_geometry_sequence.npy"),
        "pred_teacher_embed_sequence_npy": None if pred_teacher_embed_path is None else str(pred_teacher_embed_path),
        "pred_viseme_logits_npy": None if pred_viseme_logits_path is None else str(pred_viseme_logits_path),
        "input_pose_sequence_npy": str(cfg.out_dir / "input_pose_sequence.npy") if pose_seq is not None else None,
        "geometry_frames_dir": str(geom_dir),
        "gt_geometry_frames_dir": str(gt_geom_dir),
        "gt_vs_pred_geometry_frames_dir": str(gt_vs_pred_geom_dir),
        "geometry_plus_pred_frames_dir": str(geom_pred_dir),
        "resolved_wav_path": str(resolved_wav_path) if resolved_wav_path is not None else None,
        "resolved_audio_source_path": str(audio_source_path) if audio_source_path is not None else None,
        "resolved_audio_source_kind": audio_source_kind if audio_source_path is not None else None,
        "resolved_ffmpeg_path": str(resolved_ffmpeg_path) if resolved_ffmpeg_path is not None else None,
        "frame_fps": cfg.frame_fps,
        "geometry_smooth_window": cfg.geometry_smooth_window,
        "audio_step_fps": cfg.audio_step_fps if cfg.audio_step_fps > 0 else cfg.frame_fps * cfg.video_to_audio_scale,
        **{k: str(v) for k, v in video_outputs.items()},
        **{k: str(v) for k, v in muxed_outputs.items()},
    }
    (cfg.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (cfg.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Saved outputs:")
    print(f"  pred npy   : {cfg.out_dir / 'pred_sequence.npy'}")
    print(f"  pred geom  : {cfg.out_dir / 'pred_geometry_sequence.npy'}")
    if pred_teacher_embed_path is not None:
        print(f"  pred teach : {pred_teacher_embed_path}")
    if pred_viseme_logits_path is not None:
        print(f"  pred vis   : {pred_viseme_logits_path}")
    print(f"  summary    : {cfg.out_dir / 'summary.json'}")
    print(f"  manifest   : {cfg.out_dir / 'manifest.json'}")
    for key, value in video_outputs.items():
        print(f"  {key:<24}: {value}")
    for key, value in muxed_outputs.items():
        print(f"  {key:<24}: {value}")


if __name__ == "__main__":
    main()
