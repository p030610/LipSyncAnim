from __future__ import annotations

import argparse
import hashlib
import json
import re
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

from multimodal_embedding.fullface_compositor_utils import (
    apply_letterbox_mask,
    apply_letterbox_rgb,
    build_boundary_band,
    compute_letterbox_meta,
    extract_largest_dark_hole_mask,
    load_rgb,
    parse_masked_frame_idx,
    resolve_clean_image_path,
    undo_letterbox_rgb,
)
from multimodal_embedding.fullface_condition_models import (
    MANUAL_INNER_CONTOUR_IDXS,
    MANUAL_OUTER_CONTOUR_IDXS,
    MaskedFaceConditionedUNet,
    build_expanded_blend_mask,
    build_geometry_condition_vector,
    crop_batch_with_boxes,
    compose_generated_face,
    extract_angular_features,
    paste_batch_with_boxes,
    render_geometry_as_maps,
    square_boxes_from_masks_torch,
)
from multimodal_embedding.infer_audio_to_rgb_roi import mux_audio_to_mp4, resolve_ffmpeg_path, write_video
from multimodal_embedding.roi_av_utils import parse_teacher_key

def detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def tensor_to_rgb_uint8(x: torch.Tensor) -> np.ndarray:
    x = torch.clamp(x.detach().cpu(), 0.0, 1.0)
    return (x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def apply_letterbox_multichannel(array: np.ndarray, meta) -> np.ndarray:
    channels = [apply_letterbox_mask(array[..., ch], meta) for ch in range(array.shape[2])]
    return np.stack(channels, axis=2)


def multichannel_uint8_to_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array.transpose(2, 0, 1).copy()).float().div_(255.0)


def geometry_render_to_rgb(render: np.ndarray) -> np.ndarray:
    render = np.asarray(render, dtype=np.uint8)
    h, w = render.shape[:2]
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    if render.ndim != 3 or render.shape[2] == 0:
        return rgb.astype(np.uint8)

    if render.shape[2] > 2:
        rgb[..., 2] += render[..., 2].astype(np.float32) * 0.55
    if render.shape[2] > 0:
        rgb[..., 1] += render[..., 0].astype(np.float32) * 0.95
    if render.shape[2] > 1:
        rgb[..., 0] += render[..., 1].astype(np.float32) * 0.90
        rgb[..., 1] += render[..., 1].astype(np.float32) * 0.35
    if render.shape[2] > 3:
        rgb[..., 1] += render[..., 3].astype(np.float32) * 0.70
        rgb[..., 2] += render[..., 3].astype(np.float32) * 0.70
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def blend_geometry_overlay(masked_rgb: np.ndarray, geometry_render_rgb: np.ndarray, alpha: float = 0.62) -> np.ndarray:
    base = masked_rgb.astype(np.float32)
    render = geometry_render_rgb.astype(np.float32)
    blended = cv2.addWeighted(base, 1.0 - float(alpha), render, float(alpha), 0.0)
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def render_geometry_vector_to_rgb(geometry: np.ndarray, canvas_size: int = 192) -> np.ndarray:
    canvas_size = max(64, int(canvas_size))
    rgb = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
    geometry = np.asarray(geometry, dtype=np.float32).reshape(-1)
    if geometry.size < 80:
        return rgb
    pts = geometry[:80].reshape(40, 2)
    teeth = float(geometry[80]) if geometry.size > 80 else 0.0
    valid = np.isfinite(pts).all(axis=1)
    if not bool(np.any(valid)):
        return rgb
    pts_valid = pts[valid]
    min_xy = pts_valid.min(axis=0)
    max_xy = pts_valid.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-3)
    pad = float(canvas_size) * 0.16
    scale = min((float(canvas_size) - pad * 2.0) / float(span[0]), (float(canvas_size) - pad * 2.0) / float(span[1]))
    center_src = (min_xy + max_xy) * 0.5
    center_dst = np.array([float(canvas_size) * 0.5, float(canvas_size) * 0.5], dtype=np.float32)
    pts_norm = (pts - center_src[None, :]) * float(scale) + center_dst[None, :]
    pts_norm[:, 0] = np.clip(pts_norm[:, 0], 0.0, float(canvas_size - 1))
    pts_norm[:, 1] = np.clip(pts_norm[:, 1], 0.0, float(canvas_size - 1))
    pts_int = np.round(pts_norm).astype(np.int32)

    outer = pts_int[MANUAL_OUTER_CONTOUR_IDXS].reshape(-1, 1, 2)
    inner = pts_int[MANUAL_INNER_CONTOUR_IDXS].reshape(-1, 1, 2)
    thickness = max(1, int(round(canvas_size / 128.0)))

    outer_fill = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    inner_fill = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    cv2.fillPoly(outer_fill, [outer], 255, cv2.LINE_AA)
    cv2.fillPoly(inner_fill, [inner], int(round(255.0 * np.clip(teeth, 0.0, 1.0))), cv2.LINE_AA)

    rgb[..., 2] = np.maximum(rgb[..., 2], (outer_fill.astype(np.float32) * 0.55).astype(np.uint8))
    rgb[..., 1] = np.maximum(rgb[..., 1], (inner_fill.astype(np.float32) * 0.75).astype(np.uint8))
    rgb[..., 2] = np.maximum(rgb[..., 2], (inner_fill.astype(np.float32) * 0.75).astype(np.uint8))
    cv2.polylines(rgb, [outer], True, (0, 255, 128), thickness, cv2.LINE_AA)
    cv2.polylines(rgb, [inner], True, (255, 160, 64), thickness, cv2.LINE_AA)
    return rgb


def load_model(checkpoint_path: Path, device: torch.device) -> Tuple[MaskedFaceConditionedUNet, Dict[str, object]]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = dict(ckpt.get("config", {}))
    config_path = checkpoint_path.parent / "config.json"
    if config_path.exists():
        try:
            disk_cfg = json.loads(config_path.read_text(encoding="utf-8"))
            for key, value in disk_cfg.items():
                if key not in cfg:
                    cfg[key] = value
        except Exception:
            pass
    geometry_condition_dim = int(cfg.get("geometry_condition_dim", cfg.get("geometry_dim", 81)))
    model = MaskedFaceConditionedUNet(
        image_channels=3 + 1 + 1 + int(cfg.get("geometry_render_channels", 4)),
        cond_dim=int(cfg.get("condition_dim", 768)),
        geometry_dim=geometry_condition_dim,
        angular_dim=int(cfg.get("angular_dim", 4)),
        viseme_dim=int(cfg.get("viseme_dim", 0)) if bool(cfg.get("use_viseme_condition", False)) else 0,
        base_channels=int(cfg.get("base_channels", 24)),
        geometry_render_channels=int(cfg.get("geometry_render_channels", 4)),
        skip_mouth_scale=float(cfg.get("skip_mouth_scale", 0.12)),
        temporal_enabled=bool(cfg.get("temporal_enabled", True)),
        temporal_layers=int(cfg.get("temporal_layers", 1)),
        use_absolute_compositor=bool(cfg.get("use_absolute_compositor", False)),
        use_roi_refiner=bool(cfg.get("use_roi_refiner", False)),
        roi_refine_size=int(cfg.get("roi_refine_size", 96)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def load_teacher_embed_map(path: Path) -> Dict[Tuple[str, int], np.ndarray]:
    if not path.exists():
        return {}
    raw = np.load(path, allow_pickle=True).item()
    out: Dict[Tuple[str, int], np.ndarray] = {}
    for file_key, embed in raw.items():
        parsed = parse_teacher_key(str(file_key))
        if parsed is None:
            continue
        out[parsed] = np.asarray(embed, dtype=np.float32)
    return out


def load_teacher_label_map(path: Path) -> Dict[Tuple[str, int], int]:
    if not path.exists():
        return {}
    raw = np.load(path, allow_pickle=True).item()
    out: Dict[Tuple[str, int], int] = {}
    for file_key, label in raw.items():
        parsed = parse_teacher_key(str(file_key))
        if parsed is None:
            continue
        out[parsed] = int(label)
    return out


@dataclass
class Config:
    checkpoint_path: Path
    out_dir: Path
    masked_root: Path = PROJECT_ROOT / "data/processed/masked_landmark_out"
    pose_masked_root: Path = PROJECT_ROOT / "data/processed/masked_landmark_out_stabilized_v1"
    clean_root: Path = PROJECT_ROOT / "data/processed/facial"
    geometry_root: Path = PROJECT_ROOT / "data/processed/frontalized_facial81_with_only_trainsets"
    pose_root: Path = PROJECT_ROOT / "data/processed/pose"
    masked_subdir: str = "masked"
    clean_subdir: str = "crops"
    video_id: Optional[str] = None
    pose_video_id: Optional[str] = None
    condition_seq_path: Optional[Path] = None
    viseme_seq_path: Optional[Path] = None
    geometry_seq_path: Optional[Path] = None
    static_masked_face_path: Optional[Path] = None
    static_clean_face_path: Optional[Path] = None
    teacher_embed_path: Path = PROJECT_ROOT / "data/processed/moco_landmark_out_teeth_overfit_k_64/final_all_embeds.npy"
    teacher_label_path: Path = PROJECT_ROOT / "data/processed/moco_landmark_out_teeth_overfit_k_64/final_all_labels.npy"
    batch_size: int = 32
    frame_fps: float = 30.0
    boundary_radius: int = 8
    angular_source: str = "auto"
    use_view_geometry: bool = True
    wav_path: Optional[Path] = None
    ffmpeg_path: Optional[Path] = None
    save_compare: bool = True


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


def image_sha1(image: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(image).tobytes()).hexdigest()


def build_condition_sequence(cfg: Config, video_id: str, filenames: List[str], condition_kind: str, condition_dim: int, num_viseme_classes: int) -> Tuple[np.ndarray, int]:
    if cfg.condition_seq_path is not None:
        cond = np.load(cfg.condition_seq_path).astype(np.float32)
        if cond.ndim == 1:
            if condition_kind != "logits":
                raise ValueError(f"Expected 2D condition sequence for condition_kind={condition_kind}, got shape={cond.shape}")
            onehot = np.zeros((cond.shape[0], num_viseme_classes), dtype=np.float32)
            for idx, label in enumerate(cond.astype(np.int64)):
                if 0 <= int(label) < num_viseme_classes:
                    onehot[idx, int(label)] = 1.0
            cond = onehot
        return cond, 0

    missing = 0
    if condition_kind == "embed":
        cond_map = load_teacher_embed_map(cfg.teacher_embed_path)
        out = np.zeros((len(filenames), condition_dim), dtype=np.float32)
        for idx, filename in enumerate(filenames):
            frame_idx = parse_masked_frame_idx(filename)
            value = None if frame_idx is None else cond_map.get((video_id, int(frame_idx)))
            if value is None:
                missing += 1
                continue
            out[idx] = np.asarray(value, dtype=np.float32).reshape(-1)[:condition_dim]
        return out, missing

    label_map = load_teacher_label_map(cfg.teacher_label_path)
    out = np.zeros((len(filenames), num_viseme_classes), dtype=np.float32)
    for idx, filename in enumerate(filenames):
        frame_idx = parse_masked_frame_idx(filename)
        label = None if frame_idx is None else label_map.get((video_id, int(frame_idx)))
        if label is None:
            missing += 1
            continue
        if 0 <= int(label) < num_viseme_classes:
            out[idx, int(label)] = 1.0
    return out, missing


def build_geometry_sequence(cfg: Config, video_id: str, filenames: List[str], geometry_dim: int) -> Tuple[np.ndarray, int]:
    if cfg.geometry_seq_path is not None:
        geom = np.load(cfg.geometry_seq_path).astype(np.float32)
        if geom.ndim != 2:
            raise ValueError(f"Expected geometry sequence with shape [T, D], got {geom.shape}")
        if geom.shape[1] != int(geometry_dim):
            raise ValueError(f"Expected geometry_dim={geometry_dim}, got sequence shape={geom.shape}")
        return geom, 0

    out = np.zeros((len(filenames), geometry_dim), dtype=np.float32)
    missing = 0
    for idx, filename in enumerate(filenames):
        geometry_name = Path(filename).with_suffix(".npy").name
        geometry_path = cfg.geometry_root / video_id / geometry_name
        if not geometry_path.exists():
            missing += 1
            continue
        value = np.load(geometry_path).astype(np.float32).reshape(-1)
        if value.shape[0] != geometry_dim:
            missing += 1
            continue
        out[idx] = value
    return out, missing


def build_viseme_sequence(cfg: Config, video_id: str, filenames: List[str], num_viseme_classes: int) -> Tuple[np.ndarray, int]:
    if cfg.viseme_seq_path is not None:
        vis = np.load(cfg.viseme_seq_path).astype(np.float32)
        if vis.ndim == 1:
            onehot = np.zeros((vis.shape[0], num_viseme_classes), dtype=np.float32)
            for idx, label in enumerate(vis.astype(np.int64)):
                if 0 <= int(label) < num_viseme_classes:
                    onehot[idx, int(label)] = 1.0
            vis = onehot
        return vis, 0

    label_map = load_teacher_label_map(cfg.teacher_label_path)
    out = np.zeros((len(filenames), num_viseme_classes), dtype=np.float32)
    missing = 0
    for idx, filename in enumerate(filenames):
        frame_idx = parse_masked_frame_idx(filename)
        label = None if frame_idx is None else label_map.get((video_id, int(frame_idx)))
        if label is None:
            missing += 1
            continue
        if 0 <= int(label) < num_viseme_classes:
            out[idx, int(label)] = 1.0
    return out, missing


def build_pose_lookup(cfg: Config, pose_video_id: str) -> Tuple[Dict[int, np.ndarray], List[int]]:
    pose_dir = cfg.pose_root / pose_video_id
    pose_lookup: Dict[int, np.ndarray] = {}
    if pose_dir.exists():
        for pose_path in pose_dir.glob("*.npy"):
            frame_idx = parse_masked_frame_idx(pose_path.name)
            if frame_idx is None:
                continue
            pose_vec = np.load(pose_path).astype(np.float32).reshape(-1)
            if pose_vec.shape[0] < 6:
                continue
            pose_lookup[int(frame_idx)] = pose_vec[:6].astype(np.float32)
    return pose_lookup, sorted(pose_lookup.keys())


def build_pose_hash_lookup(
    cfg: Config,
    pose_video_id: str,
) -> Dict[str, int]:
    source_masked_dir = cfg.pose_masked_root / pose_video_id / cfg.masked_subdir if cfg.masked_subdir else cfg.pose_masked_root / pose_video_id
    hash_lookup: Dict[str, int] = {}
    if not source_masked_dir.exists():
        return hash_lookup
    for masked_path in sorted(source_masked_dir.glob("*.jpg")):
        frame_idx = parse_masked_frame_idx(masked_path.name)
        if frame_idx is None:
            continue
        image = cv2.imread(str(masked_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        hash_lookup[image_sha1(image)] = int(frame_idx)
    return hash_lookup


def load_pose_vector(
    filename: str,
    masked_rgb: np.ndarray,
    pose_lookup: Dict[int, np.ndarray],
    pose_frame_ids: List[int],
    pose_hash_lookup: Dict[str, int],
) -> Optional[np.ndarray]:
    frame_idx = parse_masked_frame_idx(filename)
    if not pose_frame_ids:
        return None
    if frame_idx is not None:
        exact = pose_lookup.get(int(frame_idx))
        if exact is not None:
            return exact.astype(np.float32)
    if masked_rgb is not None and pose_hash_lookup:
        matched_frame_idx = pose_hash_lookup.get(image_sha1(masked_rgb))
        if matched_frame_idx is not None:
            matched = pose_lookup.get(int(matched_frame_idx))
            if matched is not None:
                return matched.astype(np.float32)
    if frame_idx is None:
        return None
    nearest_frame_idx = min(pose_frame_ids, key=lambda idx: abs(int(idx) - int(frame_idx)))
    matched = pose_lookup.get(int(nearest_frame_idx))
    return None if matched is None else matched.astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer clean full-face frames from masked faces and viseme embeddings/logits.")
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--masked-root", type=Path, default=Config.masked_root)
    parser.add_argument("--pose-masked-root", type=Path, default=Config.pose_masked_root)
    parser.add_argument("--clean-root", type=Path, default=Config.clean_root)
    parser.add_argument("--geometry-root", type=Path, default=Config.geometry_root)
    parser.add_argument("--pose-root", type=Path, default=Config.pose_root)
    parser.add_argument("--masked-subdir", type=str, default=Config.masked_subdir)
    parser.add_argument("--clean-subdir", type=str, default=Config.clean_subdir)
    parser.add_argument("--video-id", type=str, required=True)
    parser.add_argument("--pose-video-id", type=str, default=None)
    parser.add_argument("--condition-seq-path", type=Path, default=None)
    parser.add_argument("--viseme-seq-path", type=Path, default=None)
    parser.add_argument("--geometry-seq-path", type=Path, default=None)
    parser.add_argument("--teacher-embed-path", type=Path, default=Config.teacher_embed_path)
    parser.add_argument("--teacher-label-path", type=Path, default=Config.teacher_label_path)
    parser.add_argument("--static-masked-face-path", type=Path, default=None)
    parser.add_argument("--static-clean-face-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--frame-fps", type=float, default=Config.frame_fps)
    parser.add_argument("--boundary-radius", type=int, default=Config.boundary_radius)
    parser.add_argument("--angular-source", type=str, choices=["auto", "pose", "mask"], default=Config.angular_source)
    parser.add_argument("--disable-view-geometry", action="store_true")
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--ffmpeg-path", type=Path, default=None)
    parser.add_argument("--no-save-compare", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        checkpoint_path=args.checkpoint_path,
        out_dir=args.out_dir,
        masked_root=args.masked_root,
        pose_masked_root=args.pose_masked_root,
        clean_root=args.clean_root,
        geometry_root=args.geometry_root,
        pose_root=args.pose_root,
        masked_subdir=args.masked_subdir,
        clean_subdir=args.clean_subdir,
        video_id=args.video_id,
        pose_video_id=args.pose_video_id,
        condition_seq_path=args.condition_seq_path,
        viseme_seq_path=args.viseme_seq_path,
        geometry_seq_path=args.geometry_seq_path,
        teacher_embed_path=args.teacher_embed_path,
        teacher_label_path=args.teacher_label_path,
        static_masked_face_path=args.static_masked_face_path,
        static_clean_face_path=args.static_clean_face_path,
        batch_size=args.batch_size,
        frame_fps=args.frame_fps,
        boundary_radius=args.boundary_radius,
        angular_source=args.angular_source,
        use_view_geometry=not args.disable_view_geometry,
        wav_path=args.wav_path,
        ffmpeg_path=args.ffmpeg_path,
        save_compare=not args.no_save_compare,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    device = detect_device()
    print(f"Runtime device: {device}")
    model, train_cfg = load_model(cfg.checkpoint_path, device)
    image_size = int(train_cfg.get("image_size", 192))
    boundary_radius = int(train_cfg.get("boundary_radius", cfg.boundary_radius))
    condition_kind = str(train_cfg.get("condition_kind", "embed"))
    condition_dim = int(train_cfg.get("condition_dim", 768))
    num_viseme_classes = int(train_cfg.get("num_viseme_classes", 64))
    viseme_dim = int(train_cfg.get("viseme_dim", 0)) if bool(train_cfg.get("use_viseme_condition", False)) else 0
    source_geometry_dim = int(train_cfg.get("source_geometry_dim", train_cfg.get("geometry_dim", 0)))
    geometry_condition_dim = int(train_cfg.get("geometry_condition_dim", source_geometry_dim))
    angular_dim = int(train_cfg.get("angular_dim", 4))
    geometry_render_channels = int(train_cfg.get("geometry_render_channels", 4))
    temporal_enabled = bool(train_cfg.get("temporal_enabled", True))
    angular_source = str(train_cfg.get("angular_source", cfg.angular_source))
    use_view_geometry = bool(train_cfg.get("use_view_geometry", cfg.use_view_geometry))
    pose_video_id = cfg.pose_video_id if cfg.pose_video_id is not None else cfg.video_id
    pose_lookup, pose_frame_ids = build_pose_lookup(cfg, pose_video_id)
    pose_hash_lookup = build_pose_hash_lookup(cfg, pose_video_id)

    if cfg.static_masked_face_path is not None:
        if cfg.condition_seq_path is None or (source_geometry_dim > 0 and cfg.geometry_seq_path is None):
            raise ValueError("static masked face mode requires --condition-seq-path and --geometry-seq-path")
        cond_seq, missing_conditions = build_condition_sequence(cfg, cfg.video_id, [], condition_kind, condition_dim, num_viseme_classes)
        viseme_seq = np.zeros((int(cond_seq.shape[0]), viseme_dim), dtype=np.float32)
        missing_visemes = 0
        if viseme_dim > 0 and cfg.viseme_seq_path is not None:
            viseme_seq, missing_visemes = build_viseme_sequence(cfg, cfg.video_id, [], viseme_dim)
        geom_seq, missing_geometries = build_geometry_sequence(cfg, cfg.video_id, [], source_geometry_dim) if source_geometry_dim > 0 else (np.zeros((int(cond_seq.shape[0]), 0), dtype=np.float32), 0)
        num_frames = min(int(cond_seq.shape[0]), int(geom_seq.shape[0]) if geom_seq.ndim == 2 else int(cond_seq.shape[0]), int(viseme_seq.shape[0]) if viseme_seq.ndim == 2 else int(cond_seq.shape[0]))
        masked_paths = [cfg.static_masked_face_path for _ in range(num_frames)]
        clean_paths = [cfg.static_clean_face_path for _ in range(num_frames)]
        cond_seq = cond_seq[:num_frames]
        viseme_seq = viseme_seq[:num_frames]
        geom_seq = geom_seq[:num_frames]
    else:
        masked_paths, clean_paths = list_video_face_paths(cfg, cfg.video_id)
        filenames = [path.name for path in masked_paths]
        cond_seq, missing_conditions = build_condition_sequence(cfg, cfg.video_id, filenames, condition_kind, condition_dim, num_viseme_classes)
        viseme_seq = np.zeros((len(filenames), viseme_dim), dtype=np.float32)
        missing_visemes = 0
        if viseme_dim > 0:
            viseme_seq, missing_visemes = build_viseme_sequence(cfg, cfg.video_id, filenames, viseme_dim)
        geom_seq, missing_geometries = build_geometry_sequence(cfg, cfg.video_id, filenames, source_geometry_dim) if source_geometry_dim > 0 else (np.zeros((len(filenames), 0), dtype=np.float32), 0)
        num_frames = min(len(masked_paths), int(cond_seq.shape[0]), int(geom_seq.shape[0]) if geom_seq.ndim == 2 else len(masked_paths), int(viseme_seq.shape[0]) if viseme_seq.ndim == 2 else len(masked_paths))
        masked_paths = masked_paths[:num_frames]
        clean_paths = clean_paths[:num_frames]
        cond_seq = cond_seq[:num_frames]
        viseme_seq = viseme_seq[:num_frames]
        geom_seq = geom_seq[:num_frames]

    prepared: List[Dict[str, object]] = []
    missing_poses = 0
    for frame_idx in range(num_frames):
        masked_rgb = load_rgb(masked_paths[frame_idx])
        clean_rgb = load_rgb(clean_paths[frame_idx]) if clean_paths[frame_idx] is not None and Path(clean_paths[frame_idx]).exists() else None
        hole_mask = extract_largest_dark_hole_mask(masked_rgb)
        boundary_mask = build_boundary_band(hole_mask, radius=boundary_radius)
        meta = compute_letterbox_meta(masked_rgb.shape[0], masked_rgb.shape[1], image_size)
        geometry_front = np.asarray(geom_seq[frame_idx], dtype=np.float32)
        pose_vec = load_pose_vector(masked_paths[frame_idx].name, masked_rgb, pose_lookup, pose_frame_ids, pose_hash_lookup)
        if pose_vec is None:
            missing_poses += 1
        geometry_condition_vec, geometry_view = build_geometry_condition_vector(
            geometry_front,
            pose_vec=pose_vec,
            include_view_geometry=bool(use_view_geometry),
        )
        angular_vec = extract_angular_features(
            hole_mask,
            angular_dim=angular_dim,
            pose_vec=pose_vec,
            angular_source=angular_source,
        )
        geometry_render = render_geometry_as_maps(
            geometry=geometry_view,
            hole_mask=hole_mask,
            geometry_render_channels=geometry_render_channels,
            pose_vec=None,
        )
        prepared.append(
            {
                "meta": meta,
                "masked_rgb": masked_rgb,
                "clean_rgb": clean_rgb,
                "masked_t": torch.from_numpy(apply_letterbox_rgb(masked_rgb, meta).transpose(2, 0, 1).copy()).float().div_(255.0),
                "mouth_t": torch.from_numpy(apply_letterbox_mask(hole_mask, meta)[None, ...].copy()).float(),
                "boundary_t": torch.from_numpy(apply_letterbox_mask(boundary_mask, meta)[None, ...].copy()).float(),
                "cond_t": torch.from_numpy(np.asarray(cond_seq[frame_idx], dtype=np.float32)),
                "viseme_t": torch.from_numpy(np.asarray(viseme_seq[frame_idx], dtype=np.float32)),
                "geometry_t": torch.from_numpy(geometry_condition_vec),
                "angular_t": torch.from_numpy(np.asarray(angular_vec, dtype=np.float32)),
                "geometry_front": geometry_front.astype(np.float32),
                "geometry_view": geometry_view.astype(np.float32),
                "pose_vec": pose_vec,
                "geometry_render_t": multichannel_uint8_to_tensor(apply_letterbox_multichannel(geometry_render, meta)),
            }
        )

    with torch.inference_mode():
        cond_full = torch.stack([item["cond_t"] for item in prepared], dim=0).to(device)
        viseme_full = torch.stack([item["viseme_t"] for item in prepared], dim=0).to(device)
        geometry_full = torch.stack([item["geometry_t"] for item in prepared], dim=0).to(device)
        angular_full = torch.stack([item["angular_t"] for item in prepared], dim=0).to(device)
        fused_cond_full = model.fuse_condition(cond_full, geometry_full, angular_full, viseme_vec=viseme_full)
        if temporal_enabled and fused_cond_full.shape[0] > 1:
            fused_cond_full, _ = model.temporalize_condition(fused_cond_full.unsqueeze(0))
            fused_cond_full = fused_cond_full.squeeze(0)

    output_h = int(prepared[0]["masked_rgb"].shape[0])
    output_w = int(prepared[0]["masked_rgb"].shape[1])
    pred_frames_bgr: List[np.ndarray] = []
    compare_frames_bgr: List[np.ndarray] = []
    geometry_frames_bgr: List[np.ndarray] = []
    geometry_overlay_frames_bgr: List[np.ndarray] = []
    spatial_debug_frames_bgr: List[np.ndarray] = []
    geometry_front_frames_bgr: List[np.ndarray] = []
    geometry_view_frames_bgr: List[np.ndarray] = []
    geometry_frontview_frames_bgr: List[np.ndarray] = []
    frame_dir = cfg.out_dir / "frames"
    compare_dir = cfg.out_dir / "compare_frames"
    geometry_dir = cfg.out_dir / "geometry_frames"
    geometry_overlay_dir = cfg.out_dir / "geometry_overlay_frames"
    spatial_debug_dir = cfg.out_dir / "spatial_debug_frames"
    geometry_front_dir = cfg.out_dir / "geometry_front_frames"
    geometry_view_dir = cfg.out_dir / "geometry_view_frames"
    geometry_frontview_dir = cfg.out_dir / "geometry_frontview_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    geometry_dir.mkdir(parents=True, exist_ok=True)
    geometry_overlay_dir.mkdir(parents=True, exist_ok=True)
    spatial_debug_dir.mkdir(parents=True, exist_ok=True)
    geometry_front_dir.mkdir(parents=True, exist_ok=True)
    geometry_view_dir.mkdir(parents=True, exist_ok=True)
    geometry_frontview_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_compare:
        compare_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for start in tqdm(range(0, len(prepared), cfg.batch_size), desc="Fullface condition infer", leave=False):
            chunk = prepared[start : start + cfg.batch_size]
            masked = torch.stack([item["masked_t"] for item in chunk], dim=0).to(device)
            mouth = torch.stack([item["mouth_t"] for item in chunk], dim=0).to(device)
            boundary = torch.stack([item["boundary_t"] for item in chunk], dim=0).to(device)
            cond = torch.stack([item["cond_t"] for item in chunk], dim=0).to(device)
            viseme = torch.stack([item["viseme_t"] for item in chunk], dim=0).to(device)
            geometry = torch.stack([item["geometry_t"] for item in chunk], dim=0).to(device)
            angular = torch.stack([item["angular_t"] for item in chunk], dim=0).to(device)
            geometry_render = torch.stack([item["geometry_render_t"] for item in chunk], dim=0).to(device)
            fused_cond = fused_cond_full[start : start + len(chunk)]
            blend = torch.clamp(mouth + boundary, 0.0, 1.0)
            generated, alpha = model(masked, mouth, boundary, cond, geometry, geometry_render, angular_vec=angular, viseme_vec=viseme, fused_cond=fused_cond)
            pred = compose_generated_face(
                masked,
                generated,
                alpha,
                blend,
                absolute_rgb=bool(train_cfg.get("use_absolute_compositor", False)),
                feather_radius=int(train_cfg.get("blend_feather_radius", 0)),
                expand_radius=int(train_cfg.get("blend_expand_radius", 0)),
            )
            if bool(train_cfg.get("use_roi_refiner", False)) and model.roi_refiner is not None:
                boxes = square_boxes_from_masks_torch(blend, margin=int(train_cfg.get("roi_margin", 12)))
                crop_size = int(train_cfg.get("roi_refine_size", 96))
                masked_crop = crop_batch_with_boxes(masked, boxes, crop_size)
                pred_crop = crop_batch_with_boxes(pred, boxes, crop_size)
                mouth_crop = crop_batch_with_boxes(mouth, boxes, crop_size)
                boundary_crop = crop_batch_with_boxes(boundary, boxes, crop_size)
                geometry_render_crop = crop_batch_with_boxes(geometry_render, boxes, crop_size)
                roi_rgb, roi_alpha = model.refine_roi(masked_crop, pred_crop, mouth_crop, boundary_crop, geometry_render_crop, fused_cond)
                roi_base_blend = torch.clamp(mouth_crop + boundary_crop, 0.0, 1.0)
                roi_blend = build_expanded_blend_mask(
                    roi_base_blend,
                    expand_radius=int(train_cfg.get("roi_context_radius", 0)),
                    feather_radius=int(train_cfg.get("roi_blend_feather_radius", 0)),
                )
                refined_crop = compose_generated_face(
                    pred_crop,
                    roi_rgb,
                    roi_alpha,
                    roi_base_blend,
                    absolute_rgb=True,
                    feather_radius=int(train_cfg.get("roi_blend_feather_radius", 0)),
                    expand_radius=int(train_cfg.get("roi_context_radius", 0)),
                )
                pred = paste_batch_with_boxes(
                    pred,
                    refined_crop,
                    boxes,
                    blend_masks=roi_blend,
                    feather_radius=0,
                )
            pred = pred.detach().cpu()
            for local_idx, item in enumerate(chunk):
                pred_canvas = tensor_to_rgb_uint8(pred[local_idx])
                pred_rgb = undo_letterbox_rgb(pred_canvas, item["meta"])
                if pred_rgb.shape[0] != output_h or pred_rgb.shape[1] != output_w:
                    pred_rgb = cv2.resize(pred_rgb, (output_w, output_h), interpolation=cv2.INTER_LINEAR)
                pred_bgr = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR)
                global_idx = start + local_idx
                cv2.imwrite(str(frame_dir / f"frame_{global_idx:04d}.jpg"), pred_bgr)
                pred_frames_bgr.append(pred_bgr)

                geometry_render_letterboxed = (torch.clamp(item["geometry_render_t"], 0.0, 1.0).cpu().numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
                geometry_render_rgb = geometry_render_to_rgb(undo_letterbox_rgb(geometry_render_letterboxed, item["meta"]))
                if geometry_render_rgb.shape[0] != output_h or geometry_render_rgb.shape[1] != output_w:
                    geometry_render_rgb = cv2.resize(geometry_render_rgb, (output_w, output_h), interpolation=cv2.INTER_LINEAR)
                geometry_overlay_rgb = blend_geometry_overlay(item["masked_rgb"], geometry_render_rgb)
                geometry_front_rgb = render_geometry_vector_to_rgb(item["geometry_front"], canvas_size=output_h)
                geometry_view_rgb = render_geometry_vector_to_rgb(item["geometry_view"], canvas_size=output_h)
                geometry_bgr = cv2.cvtColor(geometry_render_rgb, cv2.COLOR_RGB2BGR)
                geometry_overlay_bgr = cv2.cvtColor(geometry_overlay_rgb, cv2.COLOR_RGB2BGR)
                geometry_front_bgr = cv2.cvtColor(geometry_front_rgb, cv2.COLOR_RGB2BGR)
                geometry_view_bgr = cv2.cvtColor(geometry_view_rgb, cv2.COLOR_RGB2BGR)
                spatial_debug = np.concatenate([geometry_overlay_bgr, geometry_bgr, pred_bgr], axis=1)
                frontview_debug = np.concatenate([geometry_front_bgr, geometry_view_bgr, geometry_overlay_bgr, pred_bgr], axis=1)
                cv2.imwrite(str(geometry_dir / f"frame_{global_idx:04d}.jpg"), geometry_bgr)
                cv2.imwrite(str(geometry_overlay_dir / f"frame_{global_idx:04d}.jpg"), geometry_overlay_bgr)
                cv2.imwrite(str(spatial_debug_dir / f"frame_{global_idx:04d}.jpg"), spatial_debug)
                cv2.imwrite(str(geometry_front_dir / f"frame_{global_idx:04d}.jpg"), geometry_front_bgr)
                cv2.imwrite(str(geometry_view_dir / f"frame_{global_idx:04d}.jpg"), geometry_view_bgr)
                cv2.imwrite(str(geometry_frontview_dir / f"frame_{global_idx:04d}.jpg"), frontview_debug)
                geometry_frames_bgr.append(geometry_bgr)
                geometry_overlay_frames_bgr.append(geometry_overlay_bgr)
                spatial_debug_frames_bgr.append(spatial_debug)
                geometry_front_frames_bgr.append(geometry_front_bgr)
                geometry_view_frames_bgr.append(geometry_view_bgr)
                geometry_frontview_frames_bgr.append(frontview_debug)

                clean_rgb = item["clean_rgb"]
                if cfg.save_compare and clean_rgb is not None:
                    if clean_rgb.shape[0] != output_h or clean_rgb.shape[1] != output_w:
                        clean_rgb = cv2.resize(clean_rgb, (output_w, output_h), interpolation=cv2.INTER_LINEAR)
                    compare = np.concatenate([cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2BGR), pred_bgr], axis=1)
                    cv2.imwrite(str(compare_dir / f"frame_{global_idx:04d}.jpg"), compare)
                    compare_frames_bgr.append(compare)

    pred_video = write_video(pred_frames_bgr, cfg.out_dir / f"{cfg.video_id}_fullface.mp4", cfg.frame_fps)
    geometry_video = write_video(geometry_frames_bgr, cfg.out_dir / f"{cfg.video_id}_geometry_render.mp4", cfg.frame_fps)
    geometry_overlay_video = write_video(geometry_overlay_frames_bgr, cfg.out_dir / f"{cfg.video_id}_geometry_overlay.mp4", cfg.frame_fps)
    spatial_debug_video = write_video(spatial_debug_frames_bgr, cfg.out_dir / f"{cfg.video_id}_spatial_debug.mp4", cfg.frame_fps)
    geometry_front_video = write_video(geometry_front_frames_bgr, cfg.out_dir / f"{cfg.video_id}_geometry_front.mp4", cfg.frame_fps)
    geometry_view_video = write_video(geometry_view_frames_bgr, cfg.out_dir / f"{cfg.video_id}_geometry_view.mp4", cfg.frame_fps)
    geometry_frontview_video = write_video(geometry_frontview_frames_bgr, cfg.out_dir / f"{cfg.video_id}_geometry_frontview_debug.mp4", cfg.frame_fps)
    compare_video = None if not compare_frames_bgr else write_video(compare_frames_bgr, cfg.out_dir / f"{cfg.video_id}_fullface_compare.mp4", cfg.frame_fps)

    ffmpeg_path = resolve_ffmpeg_path(cfg.ffmpeg_path) if cfg.wav_path is not None else None
    pred_video_with_audio = None
    compare_video_with_audio = None
    geometry_video_with_audio = None
    geometry_overlay_video_with_audio = None
    spatial_debug_video_with_audio = None
    geometry_front_video_with_audio = None
    geometry_view_video_with_audio = None
    geometry_frontview_video_with_audio = None
    if cfg.wav_path is not None and ffmpeg_path is not None and cfg.wav_path.exists():
        pred_video_with_audio = cfg.out_dir / f"{cfg.video_id}_fullface_with_audio.mp4"
        mux_audio_to_mp4(ffmpeg_path, pred_video, cfg.wav_path, pred_video_with_audio)
        geometry_video_with_audio = cfg.out_dir / f"{cfg.video_id}_geometry_render_with_audio.mp4"
        mux_audio_to_mp4(ffmpeg_path, geometry_video, cfg.wav_path, geometry_video_with_audio)
        geometry_overlay_video_with_audio = cfg.out_dir / f"{cfg.video_id}_geometry_overlay_with_audio.mp4"
        mux_audio_to_mp4(ffmpeg_path, geometry_overlay_video, cfg.wav_path, geometry_overlay_video_with_audio)
        spatial_debug_video_with_audio = cfg.out_dir / f"{cfg.video_id}_spatial_debug_with_audio.mp4"
        mux_audio_to_mp4(ffmpeg_path, spatial_debug_video, cfg.wav_path, spatial_debug_video_with_audio)
        geometry_front_video_with_audio = cfg.out_dir / f"{cfg.video_id}_geometry_front_with_audio.mp4"
        mux_audio_to_mp4(ffmpeg_path, geometry_front_video, cfg.wav_path, geometry_front_video_with_audio)
        geometry_view_video_with_audio = cfg.out_dir / f"{cfg.video_id}_geometry_view_with_audio.mp4"
        mux_audio_to_mp4(ffmpeg_path, geometry_view_video, cfg.wav_path, geometry_view_video_with_audio)
        geometry_frontview_video_with_audio = cfg.out_dir / f"{cfg.video_id}_geometry_frontview_debug_with_audio.mp4"
        mux_audio_to_mp4(ffmpeg_path, geometry_frontview_video, cfg.wav_path, geometry_frontview_video_with_audio)
        if compare_video is not None:
            compare_video_with_audio = cfg.out_dir / f"{cfg.video_id}_fullface_compare_with_audio.mp4"
            mux_audio_to_mp4(ffmpeg_path, compare_video, cfg.wav_path, compare_video_with_audio)

    summary = {
        "checkpoint_path": str(cfg.checkpoint_path),
        "video_id": cfg.video_id,
        "num_frames": num_frames,
        "image_size": image_size,
        "condition_kind": condition_kind,
        "condition_dim": condition_dim,
        "missing_conditions": int(missing_conditions),
        "viseme_dim": int(viseme_dim),
        "missing_visemes": int(missing_visemes),
        "viseme_seq_path": None if cfg.viseme_seq_path is None else str(cfg.viseme_seq_path),
        "source_geometry_dim": source_geometry_dim,
        "geometry_condition_dim": geometry_condition_dim,
        "angular_dim": angular_dim,
        "angular_source": angular_source,
        "use_view_geometry": bool(use_view_geometry),
        "use_absolute_compositor": bool(train_cfg.get("use_absolute_compositor", False)),
        "use_roi_refiner": bool(train_cfg.get("use_roi_refiner", False)),
        "pose_root": str(cfg.pose_root),
        "pose_masked_root": str(cfg.pose_masked_root),
        "pose_video_id": pose_video_id,
        "geometry_render_channels": geometry_render_channels,
        "temporal_enabled": temporal_enabled,
        "missing_geometries": int(missing_geometries),
        "missing_poses": int(missing_poses),
        "pred_video": str(pred_video),
        "geometry_front_video": str(geometry_front_video),
        "geometry_view_video": str(geometry_view_video),
        "geometry_frontview_video": str(geometry_frontview_video),
        "geometry_video": str(geometry_video),
        "geometry_overlay_video": str(geometry_overlay_video),
        "spatial_debug_video": str(spatial_debug_video),
        "compare_video": None if compare_video is None else str(compare_video),
        "pred_video_with_audio": None if pred_video_with_audio is None else str(pred_video_with_audio),
        "geometry_front_video_with_audio": None if geometry_front_video_with_audio is None else str(geometry_front_video_with_audio),
        "geometry_view_video_with_audio": None if geometry_view_video_with_audio is None else str(geometry_view_video_with_audio),
        "geometry_frontview_video_with_audio": None if geometry_frontview_video_with_audio is None else str(geometry_frontview_video_with_audio),
        "geometry_video_with_audio": None if geometry_video_with_audio is None else str(geometry_video_with_audio),
        "geometry_overlay_video_with_audio": None if geometry_overlay_video_with_audio is None else str(geometry_overlay_video_with_audio),
        "spatial_debug_video_with_audio": None if spatial_debug_video_with_audio is None else str(spatial_debug_video_with_audio),
        "compare_video_with_audio": None if compare_video_with_audio is None else str(compare_video_with_audio),
    }
    (cfg.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
