import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multimodal_embedding.geometry_roi_models import AudioGeometrySequenceRegressor
from multimodal_embedding.roi_av_utils import (
    build_audio_map,
    build_landmark_map,
    build_roi_map,
    clip_membership,
    get_runtime_device_summary,
    load_or_create_clip_split,
    make_loader,
    parse_teacher_key,
    resolve_default_teacher_artifact_path,
    seed_everything,
)

MANUAL_OUTER_CONTOUR_IDXS = [0, 22, 23, 24, 38, 25, 35, 33, 37, 30, 3, 12, 19, 15, 17, 7, 20, 6, 5, 4]
MANUAL_INNER_CONTOUR_IDXS = [1, 29, 28, 27, 39, 26, 34, 32, 36, 31, 2, 13, 18, 14, 16, 8, 21, 9, 10, 11]


def cosine_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    return 1.0 - (x * y).sum(dim=-1).mean()


def masked_mean(value: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if mask.shape != value.shape:
        mask = mask.expand_as(value)
    return (value * mask).sum() / mask.sum().clamp_min(eps)


def masked_smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean(F.smooth_l1_loss(pred, target, reduction="none"), mask)


def weighted_masked_smooth_l1_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    loss = F.smooth_l1_loss(pred, target, reduction="none")
    if mask.shape != loss.shape:
        mask = mask.expand_as(loss)
    if weight.shape != loss.shape:
        weight = weight.expand_as(loss)
    combined = mask * weight
    return (loss * combined).sum() / combined.sum().clamp_min(1e-6)


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean((pred - target).pow(2), mask)


def masked_cosine_distance(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    per_step = 1.0 - (x * y).sum(dim=-1)
    return masked_mean(per_step, mask)


def masked_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    return masked_mean(ce, mask)


def masked_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return masked_mean(bce, mask)


def smooth_1d_signal(values: np.ndarray, window: int) -> np.ndarray:
    window = int(window)
    if window <= 1 or len(values) <= 2:
        return values.astype(np.float32, copy=False)
    if window % 2 == 0:
        window += 1
    radius = window // 2
    padded = np.pad(values.astype(np.float32), (radius, radius), mode="edge")
    kernel = np.ones((window,), dtype=np.float32) / float(window)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def smooth_geometry_sequence_np(geometry_seq: np.ndarray, coord_window: int, teeth_window: int) -> np.ndarray:
    out = np.asarray(geometry_seq, dtype=np.float32).copy()
    if out.ndim != 2 or out.shape[0] <= 1:
        return out
    coord_dims = min(80, out.shape[1])
    for dim_idx in range(coord_dims):
        out[:, dim_idx] = smooth_1d_signal(out[:, dim_idx], coord_window)
    if out.shape[1] > 80:
        out[:, 80] = smooth_1d_signal(out[:, 80], teeth_window)
    return out.astype(np.float32)


def fit_geometry_pca(raw_geometry: np.ndarray, target_dim: int) -> Dict[str, np.ndarray | int | float | str]:
    raw_geometry = np.asarray(raw_geometry, dtype=np.float32)
    raw_mean = raw_geometry.mean(axis=0).astype(np.float32)
    centered = raw_geometry - raw_mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    actual_dim = max(1, min(int(target_dim), vt.shape[0], raw_geometry.shape[1]))
    components = vt[:actual_dim].astype(np.float32)
    codes = centered @ components.T
    target_mean = codes.mean(axis=0).astype(np.float32)
    target_std = codes.std(axis=0).astype(np.float32)
    target_std = np.where(target_std < 1e-6, 1.0, target_std).astype(np.float32)
    total_var = float(np.var(centered, axis=0).sum())
    explained_var = float(np.var(codes, axis=0).sum())
    explained_ratio = explained_var / total_var if total_var > 1e-8 else 1.0
    return {
        "mode": "pca",
        "raw_mean": raw_mean,
        "target_mean": target_mean,
        "target_std": target_std,
        "pca_components": components,
        "target_dim": int(actual_dim),
        "explained_ratio": float(explained_ratio),
    }


def encode_geometry_target_np(raw_geometry: np.ndarray, stats: Dict[str, np.ndarray | int | float | str]) -> np.ndarray:
    raw_geometry = np.asarray(raw_geometry, dtype=np.float32)
    mode = str(stats.get("mode", "raw"))
    if mode == "pca":
        centered = raw_geometry - np.asarray(stats["raw_mean"], dtype=np.float32)
        code = centered @ np.asarray(stats["pca_components"], dtype=np.float32).T
        return ((code - np.asarray(stats["target_mean"], dtype=np.float32)) / np.asarray(stats["target_std"], dtype=np.float32)).astype(np.float32)
    return ((raw_geometry - np.asarray(stats["target_mean"], dtype=np.float32)) / np.asarray(stats["target_std"], dtype=np.float32)).astype(np.float32)


def decode_geometry_target_torch(target_norm: torch.Tensor, stats: Dict[str, np.ndarray | int | float | str], device: torch.device) -> torch.Tensor:
    mode = str(stats.get("mode", "raw"))
    target_mean = torch.from_numpy(np.asarray(stats["target_mean"], dtype=np.float32)).to(device)
    target_std = torch.from_numpy(np.asarray(stats["target_std"], dtype=np.float32)).to(device)
    target = target_norm * target_std + target_mean
    if mode == "pca":
        raw_mean = torch.from_numpy(np.asarray(stats["raw_mean"], dtype=np.float32)).to(device)
        components = torch.from_numpy(np.asarray(stats["pca_components"], dtype=np.float32)).to(device)
        return torch.matmul(target, components) + raw_mean
    return target


def _safe_corrcoef(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4 or len(y) < 4:
        return 0.0
    if float(np.std(x)) < 1e-6 or float(np.std(y)) < 1e-6:
        return 0.0
    corr = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(corr):
        return 0.0
    return corr


def estimate_clip_audio_offset(
    frame_indices: np.ndarray,
    geometry_seq: np.ndarray,
    audio_seq: np.ndarray,
    video_to_audio_scale: float,
    search_radius: int,
    smooth_window: int,
) -> int:
    if len(frame_indices) < 6 or len(audio_seq) < 8:
        return 0
    aperture = geometry_seq[:, :80].reshape(-1, 40, 2)[:, MANUAL_INNER_CONTOUR_IDXS, 1]
    geom_signal = aperture.max(axis=1) - aperture.min(axis=1)
    if geometry_seq.shape[1] > 80:
        geom_signal = geom_signal + 0.15 * geometry_seq[:, 80]
    geom_signal = smooth_1d_signal(np.asarray(geom_signal, dtype=np.float32), smooth_window)

    audio_signal = np.linalg.norm(audio_seq.astype(np.float32), axis=1)
    audio_signal = smooth_1d_signal(audio_signal, smooth_window)
    best_offset = 0
    best_score = -1e9
    base_positions = np.round(frame_indices.astype(np.float32) * float(video_to_audio_scale)).astype(np.int32)
    for offset in range(-int(search_radius), int(search_radius) + 1):
        positions = np.clip(base_positions + offset, 0, len(audio_signal) - 1)
        sampled = audio_signal[positions]
        corr_main = _safe_corrcoef(geom_signal, sampled)
        corr_delta = _safe_corrcoef(np.diff(geom_signal), np.diff(sampled))
        score = corr_main + 0.35 * corr_delta
        if score > best_score:
            best_score = score
            best_offset = int(offset)
    return best_offset


def compute_mouth_aperture(geometry: torch.Tensor) -> torch.Tensor:
    pts = geometry[..., :80].reshape(*geometry.shape[:-1], 40, 2)
    inner_y = pts[..., MANUAL_INNER_CONTOUR_IDXS, 1]
    return inner_y.amax(dim=-1) - inner_y.amin(dim=-1)


def compute_mouth_width(geometry: torch.Tensor) -> torch.Tensor:
    pts = geometry[..., :80].reshape(*geometry.shape[:-1], 40, 2)
    outer_x = pts[..., MANUAL_OUTER_CONTOUR_IDXS, 0]
    return outer_x.amax(dim=-1) - outer_x.amin(dim=-1)


def compute_outer_lip_roundness(geometry: torch.Tensor) -> torch.Tensor:
    pts = geometry[..., :80].reshape(*geometry.shape[:-1], 40, 2)
    outer = pts[..., MANUAL_OUTER_CONTOUR_IDXS, :]
    outer_w = outer[..., 0].amax(dim=-1) - outer[..., 0].amin(dim=-1)
    outer_h = outer[..., 1].amax(dim=-1) - outer[..., 1].amin(dim=-1)
    return outer_h / outer_w.clamp_min(1e-4)


def compute_lip_pair_contact_gaps(geometry: torch.Tensor) -> torch.Tensor:
    pts = geometry[..., :80].reshape(*geometry.shape[:-1], 40, 2)
    inner = pts[..., MANUAL_INNER_CONTOUR_IDXS, :]

    # Split inner lip points into upper/lower halves by y-order, then align by x-order.
    y_order = torch.argsort(inner[..., 1], dim=-1)
    inner_by_y = torch.gather(inner, -2, y_order.unsqueeze(-1).expand(*y_order.shape, 2))
    upper = inner_by_y[..., :10, :]
    lower = inner_by_y[..., 10:, :]

    upper_x_order = torch.argsort(upper[..., 0], dim=-1)
    lower_x_order = torch.argsort(lower[..., 0], dim=-1)
    upper = torch.gather(upper, -2, upper_x_order.unsqueeze(-1).expand(*upper_x_order.shape, 2))
    lower = torch.gather(lower, -2, lower_x_order.unsqueeze(-1).expand(*lower_x_order.shape, 2))

    pair_dist = torch.linalg.norm(upper - lower, dim=-1)
    return pair_dist


def compute_contour_velocity(geometry: torch.Tensor) -> torch.Tensor:
    return geometry[:, 1:, :80] - geometry[:, :-1, :80]


def compute_contour_acceleration(geometry: torch.Tensor) -> torch.Tensor:
    return geometry[:, 2:, :80] - 2.0 * geometry[:, 1:-1, :80] + geometry[:, :-2, :80]


def compute_contour_edge_vectors(geometry: torch.Tensor, contour_indices: List[int]) -> torch.Tensor:
    pts = geometry[..., :80].reshape(*geometry.shape[:-1], 40, 2)
    contour = pts[..., contour_indices, :]
    contour_next = torch.roll(contour, shifts=-1, dims=-2)
    return contour_next - contour


def normalize_sequence_signal(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    valid = valid_mask > 0

    inf = torch.full_like(values, float("inf"))
    neg_inf = torch.full_like(values, float("-inf"))
    min_v = torch.where(valid, values, inf).amin(dim=1, keepdim=True)
    max_v = torch.where(valid, values, neg_inf).amax(dim=1, keepdim=True)

    min_v = torch.where(torch.isfinite(min_v), min_v, torch.zeros_like(min_v))
    max_v = torch.where(torch.isfinite(max_v), max_v, min_v)
    denom = (max_v - min_v).clamp_min(1e-4)
    return ((values - min_v) / denom).clamp(0.0, 1.0)


def build_extreme_frame_weights_from_gt(
    aperture_gt: torch.Tensor,
    valid_mask: torch.Tensor,
    alpha: float = 1.0,
    gamma: float = 2.0,
) -> torch.Tensor:
    a_norm = normalize_sequence_signal(aperture_gt, valid_mask)
    extreme = torch.abs(2.0 * a_norm - 1.0).pow(gamma)
    return 1.0 + alpha * extreme


def build_closed_frame_weights_from_gt(
    aperture_gt: torch.Tensor,
    valid_mask: torch.Tensor,
    alpha: float = 1.0,
    gamma: float = 2.0,
) -> torch.Tensor:
    a_norm = normalize_sequence_signal(aperture_gt, valid_mask)
    closedness = (1.0 - a_norm).pow(gamma)
    return 1.0 + alpha * closedness


def build_narrow_frame_weights_from_gt(
    width_gt: torch.Tensor,
    valid_mask: torch.Tensor,
    alpha: float = 1.0,
    gamma: float = 2.0,
) -> torch.Tensor:
    w_norm = normalize_sequence_signal(width_gt, valid_mask)
    narrowness = (1.0 - w_norm).pow(gamma)
    return 1.0 + alpha * narrowness


def build_rounded_frame_weights_from_gt(
    width_gt: torch.Tensor,
    roundness_gt: torch.Tensor,
    aperture_gt: torch.Tensor,
    valid_mask: torch.Tensor,
    alpha: float = 1.5,
    gamma: float = 2.0,
) -> torch.Tensor:
    w_norm = normalize_sequence_signal(width_gt, valid_mask)
    r_norm = normalize_sequence_signal(roundness_gt, valid_mask)
    a_norm = normalize_sequence_signal(aperture_gt, valid_mask)
    # Rounded frames tend to be relatively narrow, relatively round, and not fully closed.
    roundedness = ((1.0 - w_norm) * r_norm * a_norm.sqrt()).clamp(0.0, 1.0).pow(gamma)
    return 1.0 + alpha * roundedness


def build_point_radial_weights_from_gt(
    geometry_gt: torch.Tensor,
    alpha: float = 0.5,
    gamma: float = 1.5,
) -> torch.Tensor:
    pts = geometry_gt[..., :80].reshape(*geometry_gt.shape[:-1], 40, 2)
    center = pts.mean(dim=-2, keepdim=True)
    radial = torch.linalg.norm(pts - center, dim=-1)
    radial_norm = radial / radial.amax(dim=-1, keepdim=True).clamp_min(1e-4)
    point_weight = 1.0 + alpha * radial_norm.pow(gamma)
    return point_weight.unsqueeze(-1).expand(*point_weight.shape, 2).reshape(*geometry_gt.shape[:-1], 80)


def build_outer_corner_coordinate_weights_from_gt(
    geometry_gt: torch.Tensor,
    alpha: float = 1.0,
    gamma: float = 1.5,
) -> torch.Tensor:
    pts = geometry_gt[..., :80].reshape(*geometry_gt.shape[:-1], 40, 2)
    outer = pts[..., MANUAL_OUTER_CONTOUR_IDXS, :]
    center_x = outer[..., 0].mean(dim=-1, keepdim=True)
    span_x = (outer[..., 0].amax(dim=-1, keepdim=True) - outer[..., 0].amin(dim=-1, keepdim=True)).clamp_min(1e-4)
    x_dist = ((outer[..., 0] - center_x).abs() / span_x).clamp(0.0, 1.0)
    corner_weight = x_dist.pow(gamma)
    weights = torch.ones_like(outer)
    # Horizontal corner motion is the main proxy we have for rounded / narrowed lips.
    weights[..., 0] = 1.0 + alpha * corner_weight
    weights[..., 1] = 1.0 + 0.25 * alpha * corner_weight
    return weights


def compute_aperture_delta(aperture: torch.Tensor) -> torch.Tensor:
    return aperture[:, 1:] - aperture[:, :-1]


def build_aperture_event_targets(
    aperture: torch.Tensor, valid_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pair_mask = valid_mask[:, 1:] * valid_mask[:, :-1]
    aperture_delta = compute_aperture_delta(aperture)
    dynamic_range = (aperture.amax(dim=1) - aperture.amin(dim=1)).unsqueeze(-1)
    threshold = (0.08 * dynamic_range).clamp_min(5e-3)
    temperature = (0.5 * threshold).clamp_min(1e-2)
    opening_target = torch.sigmoid((aperture_delta - threshold) / temperature).detach()
    closing_target = torch.sigmoid((-aperture_delta - threshold) / temperature).detach()
    return aperture_delta, pair_mask, threshold, temperature, opening_target, closing_target


def render_geometry_panel(geometry: np.ndarray, canvas_size: int = 256) -> torch.Tensor:
    pts = np.asarray(geometry[:80], dtype=np.float32).reshape(40, 2)
    teeth = float(geometry[80]) if geometry.shape[0] > 80 else 0.0
    finite = np.isfinite(pts).all(axis=1)
    canvas = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
    if finite.any():
        pts = pts[finite]
        min_xy = pts.min(axis=0)
        max_xy = pts.max(axis=0)
        span = np.maximum(max_xy - min_xy, 1.0)
        scale = 0.75 * canvas_size / float(max(span))
        offset = np.array([canvas_size * 0.125, canvas_size * 0.125], dtype=np.float32)
        pts_scaled = (pts - min_xy) * scale + offset
        pts_scaled = np.round(pts_scaled).astype(np.int32)
        outer = pts_scaled[MANUAL_OUTER_CONTOUR_IDXS].reshape(-1, 1, 2)
        inner = pts_scaled[MANUAL_INNER_CONTOUR_IDXS].reshape(-1, 1, 2)
        cv2.polylines(canvas, [outer], True, (0, 220, 220), 2, cv2.LINE_AA)
        cv2.polylines(canvas, [inner], True, (0, 220, 0), 2, cv2.LINE_AA)
        for point in pts_scaled:
            cv2.circle(canvas, tuple(int(v) for v in point), 2, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, f"teeth={teeth:.2f}", (8, canvas_size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    tensor = torch.from_numpy(canvas[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0
    return tensor


@dataclass
class Config:
    root_dir: Path = PROJECT_ROOT
    roi_root: Path = PROJECT_ROOT / "data/processed/Image"
    landmark_root: Path = PROJECT_ROOT / "data/processed/landmarks_final_fix"
    aud_root: Path = PROJECT_ROOT / "data/processed/features_layer6"
    teacher_embed_path: Path = resolve_default_teacher_artifact_path("final_all_embeds.npy")
    teacher_label_path: Path = resolve_default_teacher_artifact_path("final_all_labels.npy")
    split_path: Path = PROJECT_ROOT / "data/splits/roi_av_clip_split_v1.json"
    ckpt_dir: Path = PROJECT_ROOT / "checkpoints/audio_to_landmark_teeth_v2_temporal"
    preview_dir: Path = PROJECT_ROOT / "outputs/audio_to_landmark_teeth_v2_temporal"
    model_kind: str = "sequence_gru"
    feature_dim: int = 768
    geometry_dim: int = 81
    geometry_target_mode: str = "pca"
    geometry_pca_dim: int = 32
    context_frames: int = 2
    sequence_length: int = 5
    sequence_stride: int = 1
    hidden_dim: int = 1024
    latent_dim: int = 768
    teacher_embed_dim: int = 768
    temporal_layers: int = 2
    num_viseme_classes: int = 64
    dropout: float = 0.1
    batch_size: int = 96
    num_workers: int = -1
    prefetch_factor: int = 4
    epochs: int = 100
    lr: float = 2e-4
    weight_decay: float = 0.01
    seed: int = 42
    val_ratio: float = 0.1
    test_ratio: float = 0.15
    overwrite_split: bool = False
    max_train_samples: int = 0
    max_val_samples: int = 0
    max_test_samples: int = 0
    video_to_audio_scale: float = 5.0 / 3.0
    geometry_smooth_window: int = 3
    teeth_smooth_window: int = 5
    offset_search_radius: int = 6
    offset_smooth_window: int = 3
    lambda_target: float = 1.0
    lambda_coord: float = 1.0
    lambda_outer_coord: float = 0.35
    lambda_teeth: float = 0.2
    lambda_teacher: float = 0.05
    lambda_viseme: float = 0.05
    lambda_aperture: float = 0.25
    lambda_width: float = 0.08
    lambda_roundness: float = 0.18
    lambda_aperture_delta: float = 0.15
    lambda_open_event: float = 0.08
    lambda_close_event: float = 0.08
    lambda_closure: float = 0.18
    closure_topk: int = 3
    lambda_bilabial_bce: float = 0.10
    lambda_velocity: float = 0.15
    lambda_accel: float = 0.02
    lambda_topology_inner: float = 0.0
    lambda_topology_outer: float = 0.0
    rounded_frame_alpha: float = 1.5
    rounded_frame_gamma: float = 2.0
    narrow_frame_alpha: float = 1.0
    outer_corner_alpha: float = 1.0
    pad_short_runs: bool = False
    preview_count: int = 6
    save_every: int = 10


class AudioLandmarkDataset(torch.utils.data.Dataset):
    def __init__(self, cfg: Config, split_name: str, split: Dict[str, object], target_stats: Optional[Dict[str, np.ndarray | int | float | str]] = None):
        self.cfg = cfg
        self.split_name = split_name
        self.clip_set = clip_membership(split, split_name)
        self.audio_map = build_audio_map(cfg.aud_root)
        self.landmark_map = build_landmark_map(cfg.landmark_root)
        self.roi_map = build_roi_map(cfg.roi_root)
        self.teacher_embeds = self._load_teacher_embed_map(cfg.teacher_embed_path)
        self.teacher_labels = self._load_teacher_label_map(cfg.teacher_label_path)
        self.audio_offsets: Dict[str, int] = {}
        self.skipped_short_runs = 0
        self.total_runs = 0

        print(
            f"[{split_name}] landmark entries: {len(self.landmark_map)} | "
            f"audio feature files: {len(self.audio_map)} | roi entries: {len(self.roi_map)}"
        )

        matched_by_video_raw: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for (video_id, frame_idx), landmark_path in self.landmark_map.items():
            if video_id not in self.clip_set:
                continue
            if (video_id, frame_idx) not in self.roi_map:
                continue
            audio_path = self.audio_map.get(video_id) or self.audio_map.get(f"{video_id}_c")
            if audio_path is None:
                continue
            geometry = np.load(landmark_path).astype(np.float32)
            if geometry.shape[0] != cfg.geometry_dim:
                continue
            matched_by_video_raw[video_id].append(
                {
                    "video_id": video_id,
                    "audio_path": audio_path,
                    "frame_idx": int(frame_idx),
                    "geometry": geometry,
                    "teacher_embed": self.teacher_embeds.get((video_id, int(frame_idx))),
                    "teacher_label": self.teacher_labels.get((video_id, int(frame_idx))),
                }
            )

        if not matched_by_video_raw:
            raise RuntimeError(f"No audio/landmark samples matched for split={split_name}.")

        matched_by_video: Dict[str, List[Dict[str, object]]] = {}
        raw_geom_list: List[np.ndarray] = []
        for video_id, entries in matched_by_video_raw.items():
            entries_sorted = sorted(entries, key=lambda x: int(x["frame_idx"]))
            runs = self._split_contiguous_runs(entries_sorted)
            self.total_runs += len(runs)
            processed_entries: List[Dict[str, object]] = []
            run_offsets: List[int] = []
            run_lengths: List[int] = []
            for run_idx, run in enumerate(runs):
                smoothed_run = self._smooth_run_entries(run)
                audio_seq = np.load(smoothed_run[0]["audio_path"]).astype(np.float32)
                offset = estimate_clip_audio_offset(
                    frame_indices=np.asarray([int(x["frame_idx"]) for x in smoothed_run], dtype=np.int32),
                    geometry_seq=np.stack([np.asarray(x["geometry"], dtype=np.float32) for x in smoothed_run], axis=0),
                    audio_seq=audio_seq,
                    video_to_audio_scale=self.cfg.video_to_audio_scale,
                    search_radius=self.cfg.offset_search_radius,
                    smooth_window=self.cfg.offset_smooth_window,
                )
                run_offsets.append(int(offset))
                run_lengths.append(len(smoothed_run))
                for entry in smoothed_run:
                    entry["audio_offset"] = int(offset)
                    entry["run_id"] = int(run_idx)
                    processed_entries.append(entry)
                    raw_geom_list.append(np.asarray(entry["geometry"], dtype=np.float32))
            if run_offsets:
                weights = np.asarray(run_lengths, dtype=np.float32)
                agg_offset = int(round(float(np.average(np.asarray(run_offsets, dtype=np.float32), weights=weights))))
            else:
                agg_offset = 0
            self.audio_offsets[video_id] = agg_offset
            matched_by_video[video_id] = processed_entries

        raw_geom = np.stack(raw_geom_list, axis=0).astype(np.float32)
        if target_stats is None:
            raw_mean = raw_geom.mean(axis=0).astype(np.float32)
            raw_std = raw_geom.std(axis=0).astype(np.float32)
            raw_std = np.where(raw_std < 1e-6, 1.0, raw_std).astype(np.float32)
            if cfg.geometry_target_mode == "pca":
                target_stats = fit_geometry_pca(raw_geom, cfg.geometry_pca_dim)
            else:
                target_stats = {
                    "mode": "raw",
                    "raw_mean": raw_mean,
                    "target_mean": raw_mean,
                    "target_std": raw_std,
                    "target_dim": int(cfg.geometry_dim),
                    "explained_ratio": 1.0,
                }
            target_stats["raw_std"] = raw_std
        else:
            target_stats = {
                k: (np.asarray(v, dtype=np.float32) if isinstance(v, np.ndarray) else v)
                for k, v in target_stats.items()
            }

        self.target_stats = target_stats
        self.geometry_mean = np.asarray(self.target_stats["raw_mean"], dtype=np.float32)
        self.geometry_std = np.asarray(self.target_stats["raw_std"], dtype=np.float32)
        self.target_mean = np.asarray(self.target_stats["target_mean"], dtype=np.float32)
        self.target_std = np.asarray(self.target_stats["target_std"], dtype=np.float32)
        self.target_dim = int(self.target_stats["target_dim"])
        self.items = self._build_sequence_items(matched_by_video)

        max_samples = {
            "train": cfg.max_train_samples,
            "val": cfg.max_val_samples,
            "test": cfg.max_test_samples,
        }[split_name]
        if max_samples > 0 and len(self.items) > max_samples:
            rng = np.random.default_rng(cfg.seed + {"train": 0, "val": 1, "test": 2}[split_name])
            idx = np.sort(rng.choice(len(self.items), size=max_samples, replace=False))
            self.items = [self.items[int(i)] for i in idx]

        self.audio_cache = {
            path: np.load(path).astype(np.float32)
            for path in sorted({Path(item["audio_path"]) for item in self.items})
        }
        print(
            f"[{split_name}] Matched sequences: {len(self.items)} | videos: {len(matched_by_video)} | "
            f"runs={self.total_runs} | skipped_short_runs={self.skipped_short_runs} | "
            f"sequence_length={cfg.sequence_length} | target_mode={self.target_stats['mode']} | "
            f"target_dim={self.target_dim}"
        )

    def _split_contiguous_runs(self, entries: List[Dict[str, object]]) -> List[List[Dict[str, object]]]:
        entries = sorted(entries, key=lambda x: int(x["frame_idx"]))
        runs: List[List[Dict[str, object]]] = []
        current_run: List[Dict[str, object]] = []
        prev_idx: Optional[int] = None
        for entry in entries:
            frame_idx = int(entry["frame_idx"])
            if prev_idx is None or frame_idx == prev_idx + 1:
                current_run.append(dict(entry))
            else:
                runs.append(current_run)
                current_run = [dict(entry)]
            prev_idx = frame_idx
        if current_run:
            runs.append(current_run)
        return runs

    def _smooth_run_entries(self, run: List[Dict[str, object]]) -> List[Dict[str, object]]:
        run = [dict(x) for x in run]
        geom_seq = np.stack([np.asarray(x["geometry"], dtype=np.float32) for x in run], axis=0)
        geom_seq = smooth_geometry_sequence_np(geom_seq, self.cfg.geometry_smooth_window, self.cfg.teeth_smooth_window)
        for entry, geom in zip(run, geom_seq):
            entry["geometry"] = geom.astype(np.float32)
        return run

    def export_target_stats(self) -> Dict[str, np.ndarray | int | float | str]:
        out: Dict[str, np.ndarray | int | float | str] = {}
        for key, value in self.target_stats.items():
            if isinstance(value, np.ndarray):
                out[key] = value.astype(np.float32)
            else:
                out[key] = value
        return out

    def _load_teacher_embed_map(self, path: Path) -> Dict[Tuple[str, int], np.ndarray]:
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

    def _load_teacher_label_map(self, path: Path) -> Dict[Tuple[str, int], int]:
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

    def _build_sequence_items(self, matched_by_video: Dict[str, List[Dict[str, object]]]) -> List[Dict[str, object]]:
        items: List[Dict[str, object]] = []
        for video_id, entries in matched_by_video.items():
            entries = sorted(entries, key=lambda x: (int(x.get("run_id", 0)), int(x["frame_idx"])))
            runs = self._split_contiguous_runs(entries)

            for run in runs:
                if len(run) >= self.cfg.sequence_length:
                    max_start = len(run) - self.cfg.sequence_length
                    for start in range(0, max_start + 1, max(1, self.cfg.sequence_stride)):
                        items.append(self._pack_window(run[start : start + self.cfg.sequence_length]))
                elif run and self.cfg.pad_short_runs:
                    padded = list(run) + [None] * (self.cfg.sequence_length - len(run))
                    items.append(self._pack_window(padded, valid_count=len(run)))
                elif run:
                    self.skipped_short_runs += 1
        return items

    def _pack_window(self, window: List[Optional[Dict[str, object]]], valid_count: Optional[int] = None) -> Dict[str, object]:
        base_entry = next((x for x in window if x is not None), None)
        if base_entry is None:
            raise RuntimeError("Window contains no valid entries.")
        if valid_count is None:
            valid_count = sum(1 for x in window if x is not None)
        valid_mask = np.zeros((self.cfg.sequence_length,), dtype=np.float32)
        valid_mask[:valid_count] = 1.0
        teacher_embed_seq = []
        teacher_valid_seq = []
        viseme_label_seq = []
        viseme_valid_seq = []
        geometry_seq = []
        frame_indices: List[int] = []
        for entry in window:
            if entry is None:
                teacher_embed_seq.append(np.zeros((self.cfg.teacher_embed_dim,), dtype=np.float32))
                teacher_valid_seq.append(0.0)
                viseme_label_seq.append(0)
                viseme_valid_seq.append(0.0)
                geometry_seq.append(np.zeros((self.cfg.geometry_dim,), dtype=np.float32))
                frame_indices.append(-1)
                continue
            teacher_embed = entry["teacher_embed"]
            if teacher_embed is None:
                teacher_embed_seq.append(np.zeros((self.cfg.teacher_embed_dim,), dtype=np.float32))
                teacher_valid_seq.append(0.0)
            else:
                teacher_embed_arr = np.asarray(teacher_embed, dtype=np.float32).reshape(-1)
                if teacher_embed_arr.shape[0] != int(self.cfg.teacher_embed_dim):
                    teacher_embed_seq.append(np.zeros((self.cfg.teacher_embed_dim,), dtype=np.float32))
                    teacher_valid_seq.append(0.0)
                else:
                    teacher_embed_seq.append(teacher_embed_arr)
                    teacher_valid_seq.append(1.0)

            teacher_label = entry["teacher_label"]
            if teacher_label is None:
                viseme_label_seq.append(0)
                viseme_valid_seq.append(0.0)
            else:
                viseme_label_seq.append(int(teacher_label))
                viseme_valid_seq.append(1.0)
            geometry_seq.append(np.asarray(entry["geometry"], dtype=np.float32))
            frame_indices.append(int(entry["frame_idx"]))

        return {
            "video_id": str(base_entry["video_id"]),
            "audio_path": base_entry["audio_path"],
            "audio_offset": int(base_entry.get("audio_offset", 0)),
            "frame_indices": frame_indices,
            "geometry_seq": np.stack(geometry_seq, axis=0).astype(np.float32),
            "teacher_embed_seq": np.stack(teacher_embed_seq, axis=0).astype(np.float32),
            "teacher_valid_seq": np.asarray(teacher_valid_seq, dtype=np.float32),
            "viseme_label_seq": np.asarray(viseme_label_seq, dtype=np.int64),
            "viseme_valid_seq": np.asarray(viseme_valid_seq, dtype=np.float32),
            "valid_mask": valid_mask,
        }

    def __len__(self) -> int:
        return len(self.items)

    def _audio_window(self, audio_seq: np.ndarray, center_idx: int) -> np.ndarray:
        ctx = self.cfg.context_frames
        window = []
        for offset in range(-ctx, ctx + 1):
            idx = min(max(center_idx + offset, 0), len(audio_seq) - 1)
            window.append(audio_seq[idx])
        return np.concatenate(window, axis=0).astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.items[idx]
        audio_seq = self.audio_cache[Path(item["audio_path"])]
        audio_offset = int(item.get("audio_offset", 0))
        audio_window_seq = []
        zero_audio_window = np.zeros((self.cfg.feature_dim * (2 * self.cfg.context_frames + 1),), dtype=np.float32)
        for frame_idx in item["frame_indices"]:
            if int(frame_idx) < 0:
                audio_window_seq.append(zero_audio_window.copy())
                continue
            pos = min(max(int(round(frame_idx * self.cfg.video_to_audio_scale + audio_offset)), 0), len(audio_seq) - 1)
            audio_window_seq.append(self._audio_window(audio_seq, pos))
        geometry_raw = np.asarray(item["geometry_seq"], dtype=np.float32)
        geometry_target = encode_geometry_target_np(geometry_raw, self.target_stats)
        return {
            "audio_window_seq": torch.from_numpy(np.stack(audio_window_seq, axis=0).astype(np.float32)),
            "geometry_target": torch.from_numpy(geometry_target),
            "geometry_raw": torch.from_numpy(geometry_raw),
            "teacher_embed": torch.from_numpy(np.asarray(item["teacher_embed_seq"], dtype=np.float32)),
            "teacher_valid": torch.from_numpy(np.asarray(item["teacher_valid_seq"], dtype=np.float32)),
            "viseme_label": torch.from_numpy(np.asarray(item["viseme_label_seq"], dtype=np.int64)),
            "viseme_valid": torch.from_numpy(np.asarray(item["viseme_valid_seq"], dtype=np.float32)),
            "valid_mask": torch.from_numpy(np.asarray(item["valid_mask"], dtype=np.float32)),
        }


class AudioLandmarkTrainer:
    def __init__(self, cfg: Config, train_ds: AudioLandmarkDataset, val_ds: AudioLandmarkDataset, test_ds: AudioLandmarkDataset):
        self.cfg = cfg
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AudioGeometrySequenceRegressor(
            feature_dim=cfg.feature_dim,
            context_frames=cfg.context_frames,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            geometry_dim=train_ds.target_dim,
            teacher_embed_dim=cfg.teacher_embed_dim,
            num_viseme_classes=cfg.num_viseme_classes,
            temporal_layers=cfg.temporal_layers,
            dropout=cfg.dropout,
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")
        self.ckpt_dir = cfg.ckpt_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir = cfg.preview_dir
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.ckpt_dir / "train_history.csv"
        self.config_path = self.ckpt_dir / "config.json"
        self._save_config()

    def _save_config(self) -> None:
        payload = asdict(self.cfg)
        payload["geometry_mean"] = self.train_ds.geometry_mean.tolist()
        payload["geometry_std"] = self.train_ds.geometry_std.tolist()
        payload["geometry_target_dim"] = int(self.train_ds.target_dim)
        payload["geometry_target_mode"] = str(self.train_ds.target_stats["mode"])
        payload["geometry_pca_explained_ratio"] = float(self.train_ds.target_stats.get("explained_ratio", 1.0))
        serializable = {k: str(v) if isinstance(v, Path) else v for k, v in payload.items()}
        self.config_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def _compute_losses(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        audio_window_seq = batch["audio_window_seq"].to(self.device, non_blocking=True)
        geometry_raw = batch["geometry_raw"].to(self.device, non_blocking=True)
        teacher_embed = batch["teacher_embed"].to(self.device, non_blocking=True)
        teacher_valid = batch["teacher_valid"].to(self.device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(self.device, non_blocking=True)
        viseme_label = batch["viseme_label"].to(self.device, non_blocking=True)
        viseme_valid = batch["viseme_valid"].to(self.device, non_blocking=True)

        _, pred_target, pred_teacher, pred_viseme = self.model(audio_window_seq)
        pred_raw = self._target_to_raw(pred_target)

        coord_mask = valid_mask.unsqueeze(-1)
        loss_teeth = masked_mse_loss(pred_raw[:, :, 80], geometry_raw[:, :, 80], valid_mask)

        aperture_pred = compute_mouth_aperture(pred_raw)
        aperture_gt = compute_mouth_aperture(geometry_raw)
        width_pred = compute_mouth_width(pred_raw)
        width_gt = compute_mouth_width(geometry_raw)
        roundness_pred = compute_outer_lip_roundness(pred_raw)
        roundness_gt = compute_outer_lip_roundness(geometry_raw)
        extreme_frame_weight = build_extreme_frame_weights_from_gt(aperture_gt, valid_mask)
        closed_frame_weight = build_closed_frame_weights_from_gt(aperture_gt, valid_mask)
        narrow_frame_weight = build_narrow_frame_weights_from_gt(
            width_gt,
            valid_mask,
            alpha=self.cfg.narrow_frame_alpha,
            gamma=self.cfg.rounded_frame_gamma,
        )
        rounded_frame_weight = build_rounded_frame_weights_from_gt(
            width_gt,
            roundness_gt,
            aperture_gt,
            valid_mask,
            alpha=self.cfg.rounded_frame_alpha,
            gamma=self.cfg.rounded_frame_gamma,
        )
        radial_point_weight = build_point_radial_weights_from_gt(geometry_raw)

        coord_weight = extreme_frame_weight.unsqueeze(-1) * radial_point_weight
        loss_coord = weighted_masked_smooth_l1_loss(pred_raw[:, :, :80], geometry_raw[:, :, :80], coord_mask, coord_weight)
        loss_aperture = weighted_masked_smooth_l1_loss(aperture_pred, aperture_gt, valid_mask, extreme_frame_weight)
        width_weight = extreme_frame_weight * narrow_frame_weight * rounded_frame_weight
        roundness_weight = extreme_frame_weight * rounded_frame_weight
        loss_width = weighted_masked_smooth_l1_loss(width_pred, width_gt, valid_mask, width_weight)
        loss_roundness = weighted_masked_smooth_l1_loss(roundness_pred, roundness_gt, valid_mask, roundness_weight)
        loss_aperture_delta = torch.tensor(0.0, device=self.device)
        loss_teacher = torch.tensor(0.0, device=self.device)
        loss_viseme = torch.tensor(0.0, device=self.device)
        loss_velocity = torch.tensor(0.0, device=self.device)
        loss_accel = torch.tensor(0.0, device=self.device)
        loss_outer_coord = torch.tensor(0.0, device=self.device)
        loss_topology_inner = torch.tensor(0.0, device=self.device)
        loss_topology_outer = torch.tensor(0.0, device=self.device)
        loss_open_event = torch.tensor(0.0, device=self.device)
        loss_close_event = torch.tensor(0.0, device=self.device)

        outer_pred = pred_raw[:, :, :80].reshape(*pred_raw.shape[:2], 40, 2)[:, :, MANUAL_OUTER_CONTOUR_IDXS, :]
        outer_gt = geometry_raw[:, :, :80].reshape(*geometry_raw.shape[:2], 40, 2)[:, :, MANUAL_OUTER_CONTOUR_IDXS, :]
        outer_coord_mask = valid_mask.unsqueeze(-1).unsqueeze(-1)
        outer_coord_weight = (
            rounded_frame_weight.unsqueeze(-1).unsqueeze(-1)
            * build_outer_corner_coordinate_weights_from_gt(
                geometry_raw,
                alpha=self.cfg.outer_corner_alpha,
                gamma=1.5,
            )
        )
        if outer_coord_mask.sum() > 0:
            loss_outer_coord = weighted_masked_smooth_l1_loss(
                outer_pred,
                outer_gt,
                outer_coord_mask,
                outer_coord_weight,
            )

        contact_gaps_pred = compute_lip_pair_contact_gaps(pred_raw)
        contact_gaps_gt = compute_lip_pair_contact_gaps(geometry_raw)
        topk = max(1, min(int(self.cfg.closure_topk), contact_gaps_pred.shape[-1]))
        contact_topk_pred = torch.topk(contact_gaps_pred, k=topk, dim=-1, largest=True).values
        contact_topk_gt = torch.topk(contact_gaps_gt, k=topk, dim=-1, largest=True).values
        loss_closure = weighted_masked_smooth_l1_loss(
            contact_topk_pred,
            contact_topk_gt,
            valid_mask.unsqueeze(-1),
            closed_frame_weight.unsqueeze(-1),
        )
        viseme_mask = viseme_valid * valid_mask
        teacher_mask = teacher_valid * valid_mask
        if pred_teacher is not None and teacher_mask.sum() > 0:
            loss_teacher = masked_cosine_distance(pred_teacher, teacher_embed, teacher_mask)
        if pred_viseme is not None and viseme_mask.sum() > 0:
            loss_viseme = masked_cross_entropy(pred_viseme, viseme_label, viseme_mask)
        if pred_raw.shape[1] > 1:
            vel_pred = compute_contour_velocity(pred_raw)
            vel_gt = compute_contour_velocity(geometry_raw)
            vel_mask = (valid_mask[:, 1:] * valid_mask[:, :-1]).unsqueeze(-1)
            if vel_mask.sum() > 0:
                loss_velocity = masked_smooth_l1_loss(vel_pred, vel_gt, vel_mask)
        if pred_raw.shape[1] > 1:
            (
                aperture_delta_gt,
                aperture_pair_mask,
                event_threshold,
                event_temperature,
                opening_target,
                closing_target,
            ) = build_aperture_event_targets(aperture_gt, valid_mask)
            aperture_delta_pred = compute_aperture_delta(aperture_pred)
            if aperture_pair_mask.sum() > 0:
                loss_aperture_delta = masked_smooth_l1_loss(aperture_delta_pred, aperture_delta_gt, aperture_pair_mask)
                opening_logits = (aperture_delta_pred - event_threshold) / event_temperature
                closing_logits = (-aperture_delta_pred - event_threshold) / event_temperature
                loss_open_event = masked_bce_with_logits(opening_logits, opening_target, aperture_pair_mask)
                loss_close_event = masked_bce_with_logits(closing_logits, closing_target, aperture_pair_mask)
        if pred_raw.shape[1] > 2:
            accel_pred = compute_contour_acceleration(pred_raw)
            accel_gt = compute_contour_acceleration(geometry_raw)
            accel_mask = (valid_mask[:, 2:] * valid_mask[:, 1:-1] * valid_mask[:, :-2]).unsqueeze(-1)
            if accel_mask.sum() > 0:
                loss_accel = masked_smooth_l1_loss(accel_pred, accel_gt, accel_mask)

        topo_mask = valid_mask.unsqueeze(-1).unsqueeze(-1)
        outer_edges_pred = compute_contour_edge_vectors(pred_raw, MANUAL_OUTER_CONTOUR_IDXS)
        outer_edges_gt = compute_contour_edge_vectors(geometry_raw, MANUAL_OUTER_CONTOUR_IDXS)
        inner_edges_pred = compute_contour_edge_vectors(pred_raw, MANUAL_INNER_CONTOUR_IDXS)
        inner_edges_gt = compute_contour_edge_vectors(geometry_raw, MANUAL_INNER_CONTOUR_IDXS)
        if topo_mask.sum() > 0:
            topo_weight = extreme_frame_weight.unsqueeze(-1).unsqueeze(-1)
            loss_topology_outer = weighted_masked_smooth_l1_loss(outer_edges_pred, outer_edges_gt, topo_mask, topo_weight)
            loss_topology_inner = weighted_masked_smooth_l1_loss(inner_edges_pred, inner_edges_gt, topo_mask, topo_weight)

        total = (
            self.cfg.lambda_coord * loss_coord
            + self.cfg.lambda_outer_coord * loss_outer_coord
            + self.cfg.lambda_teeth * loss_teeth
            + self.cfg.lambda_aperture * loss_aperture
            + self.cfg.lambda_width * loss_width
            + self.cfg.lambda_roundness * loss_roundness
            + self.cfg.lambda_aperture_delta * loss_aperture_delta
            + self.cfg.lambda_closure * loss_closure
            + self.cfg.lambda_teacher * loss_teacher
            + self.cfg.lambda_viseme * loss_viseme
            + self.cfg.lambda_velocity * loss_velocity
            + self.cfg.lambda_accel * loss_accel
            + self.cfg.lambda_topology_inner * loss_topology_inner
            + self.cfg.lambda_topology_outer * loss_topology_outer
            + self.cfg.lambda_open_event * loss_open_event
            + self.cfg.lambda_close_event * loss_close_event
        )
        return {
            "loss": total,
            "coord": loss_coord,
            "teeth": loss_teeth,
            "aperture": loss_aperture,
            "width": loss_width,
            "roundness": loss_roundness,
            "outer_coord": loss_outer_coord,
            "aperture_delta": loss_aperture_delta,
            "closure": loss_closure,
            "teacher": loss_teacher,
            "viseme": loss_viseme,
            "velocity": loss_velocity,
            "accel": loss_accel,
            "topology_inner": loss_topology_inner,
            "topology_outer": loss_topology_outer,
            "open_event": loss_open_event,
            "close_event": loss_close_event,
        }

    def _run_epoch(self, loader, train: bool, epoch: int) -> Dict[str, float]:
        self.model.train(train)
        totals = {
            "loss": 0.0,
            "coord": 0.0,
            "outer_coord": 0.0,
            "teeth": 0.0,
            "aperture": 0.0,
            "width": 0.0,
            "roundness": 0.0,
            "aperture_delta": 0.0,
            "closure": 0.0,
            "teacher": 0.0,
            "viseme": 0.0,
            "velocity": 0.0,
            "accel": 0.0,
            "topology_inner": 0.0,
            "topology_outer": 0.0,
            "open_event": 0.0,
            "close_event": 0.0,
        }
        steps = 0

        pbar = tqdm(loader, desc=f"{'train' if train else 'val'} {epoch:03d}", leave=False)
        for batch in pbar:
            if train:
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                    losses = self._compute_losses(batch)
                self.scaler.scale(losses["loss"]).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                        losses = self._compute_losses(batch)

            for key in totals:
                totals[key] += float(losses[key].detach().cpu())
            steps += 1
            pbar.set_postfix(
                {
                    "loss": f"{totals['loss'] / steps:.4f}",
                    "coord": f"{totals['coord'] / steps:.4f}",
                    "ocd": f"{totals['outer_coord'] / steps:.4f}",
                    "wid": f"{totals['width'] / steps:.4f}",
                    "rnd": f"{totals['roundness'] / steps:.4f}",
                    "apd": f"{totals['aperture_delta'] / steps:.4f}",
                    "cls": f"{totals['closure'] / steps:.4f}",
                    "tch": f"{totals['teacher'] / steps:.4f}",
                    "vis": f"{totals['viseme'] / steps:.4f}",
                    "vel": f"{totals['velocity'] / steps:.4f}",
                    "topi": f"{totals['topology_inner'] / steps:.4f}",
                    "open": f"{totals['open_event'] / steps:.4f}",
                    "close": f"{totals['close_event'] / steps:.4f}",
                }
            )

        return {key: value / max(steps, 1) for key, value in totals.items()}

    def _target_to_raw(self, geometry_target_norm: torch.Tensor) -> torch.Tensor:
        return decode_geometry_target_torch(geometry_target_norm, self.train_ds.target_stats, geometry_target_norm.device)

    def _save_preview(self, dataset: AudioLandmarkDataset, out_path: Path) -> None:
        count = min(self.cfg.preview_count, len(dataset))
        if count <= 0:
            return
        batch = [dataset[i] for i in range(count)]
        audio_window_seq = torch.stack([item["audio_window_seq"] for item in batch], dim=0).to(self.device)
        geom_gt = torch.stack([item["geometry_raw"] for item in batch], dim=0)

        self.model.eval()
        with torch.inference_mode():
            _, pred_target, _, _ = self.model(audio_window_seq)
            geom_pred = self._target_to_raw(pred_target).cpu()

        taps = sorted(set([0, self.cfg.sequence_length // 2, self.cfg.sequence_length - 1]))
        panels = []
        for idx in range(count):
            row_tiles = []
            for tap in taps:
                gt_panel = render_geometry_panel(geom_gt[idx, tap].numpy())
                pred_panel = render_geometry_panel(geom_pred[idx, tap].numpy())
                row_tiles.append(torch.cat([gt_panel, pred_panel], dim=2))
            panels.append(torch.cat(row_tiles, dim=1))
        canvas = torch.stack(panels, dim=0)
        save_image(canvas, out_path, nrow=1)

    def _save_checkpoint(self, epoch: int, tag: str, metrics: Dict[str, float]) -> Path:
        payload = {
            "epoch": epoch,
            "metrics": metrics,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()},
            "model": self.model.state_dict(),
            "geometry_mean": self.train_ds.geometry_mean.astype(np.float32),
            "geometry_std": self.train_ds.geometry_std.astype(np.float32),
            "geometry_target_mode": str(self.train_ds.target_stats["mode"]),
            "geometry_target_dim": int(self.train_ds.target_dim),
            "target_mean": self.train_ds.target_mean.astype(np.float32),
            "target_std": self.train_ds.target_std.astype(np.float32),
            "raw_geometry_mean": self.train_ds.geometry_mean.astype(np.float32),
            "raw_geometry_std": self.train_ds.geometry_std.astype(np.float32),
            "teacher_embed_dim": int(self.cfg.teacher_embed_dim),
            "clip_audio_offsets": {k: int(v) for k, v in self.train_ds.audio_offsets.items()},
        }
        if "pca_components" in self.train_ds.target_stats:
            payload["pca_components"] = np.asarray(self.train_ds.target_stats["pca_components"], dtype=np.float32)
            payload["pca_raw_mean"] = np.asarray(self.train_ds.target_stats["raw_mean"], dtype=np.float32)
            payload["geometry_pca_explained_ratio"] = float(self.train_ds.target_stats.get("explained_ratio", 1.0))
        out_path = self.ckpt_dir / f"{tag}.pth"
        torch.save(payload, out_path)
        return out_path

    def _append_history(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]) -> None:
        fieldnames = [
            "epoch",
            "train_loss",
            "train_coord",
            "train_outer_coord",
            "train_teeth",
            "train_aperture",
            "train_width",
            "train_roundness",
            "train_aperture_delta",
            "train_closure",
            "train_teacher",
            "train_viseme",
            "train_velocity",
            "train_accel",
            "train_topology_inner",
            "train_topology_outer",
            "train_open_event",
            "train_close_event",
            "val_loss",
            "val_coord",
            "val_outer_coord",
            "val_teeth",
            "val_aperture",
            "val_width",
            "val_roundness",
            "val_aperture_delta",
            "val_closure",
            "val_teacher",
            "val_viseme",
            "val_velocity",
            "val_accel",
            "val_topology_inner",
            "val_topology_outer",
            "val_open_event",
            "val_close_event",
        ]
        exists = self.history_path.exists()
        with self.history_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_coord": train_metrics["coord"],
                    "train_outer_coord": train_metrics["outer_coord"],
                    "train_teeth": train_metrics["teeth"],
                    "train_aperture": train_metrics["aperture"],
                    "train_width": train_metrics["width"],
                    "train_roundness": train_metrics["roundness"],
                    "train_aperture_delta": train_metrics["aperture_delta"],
                    "train_closure": train_metrics["closure"],
                    "train_teacher": train_metrics["teacher"],
                    "train_viseme": train_metrics["viseme"],
                    "train_velocity": train_metrics["velocity"],
                    "train_accel": train_metrics["accel"],
                    "train_topology_inner": train_metrics["topology_inner"],
                    "train_topology_outer": train_metrics["topology_outer"],
                    "train_open_event": train_metrics["open_event"],
                    "train_close_event": train_metrics["close_event"],
                    "val_loss": val_metrics["loss"],
                    "val_coord": val_metrics["coord"],
                    "val_outer_coord": val_metrics["outer_coord"],
                    "val_teeth": val_metrics["teeth"],
                    "val_aperture": val_metrics["aperture"],
                    "val_width": val_metrics["width"],
                    "val_roundness": val_metrics["roundness"],
                    "val_aperture_delta": val_metrics["aperture_delta"],
                    "val_closure": val_metrics["closure"],
                    "val_teacher": val_metrics["teacher"],
                    "val_viseme": val_metrics["viseme"],
                    "val_velocity": val_metrics["velocity"],
                    "val_accel": val_metrics["accel"],
                    "val_topology_inner": val_metrics["topology_inner"],
                    "val_topology_outer": val_metrics["topology_outer"],
                    "val_open_event": val_metrics["open_event"],
                    "val_close_event": val_metrics["close_event"],
                }
            )

    def _evaluate_split(self, dataset: AudioLandmarkDataset) -> Dict[str, float]:
        loader = make_loader(dataset, self.cfg.batch_size, False, self.cfg.num_workers, self.cfg.seed + 99, self.cfg.prefetch_factor)
        return self._run_epoch(loader, train=False, epoch=0)

    def train(self) -> None:
        train_loader = make_loader(self.train_ds, self.cfg.batch_size, True, self.cfg.num_workers, self.cfg.seed, self.cfg.prefetch_factor)
        val_loader = make_loader(self.val_ds, self.cfg.batch_size, False, self.cfg.num_workers, self.cfg.seed + 1, self.cfg.prefetch_factor)
        best_val = float("inf")
        best_path: Optional[Path] = None

        for epoch in range(1, self.cfg.epochs + 1):
            train_metrics = self._run_epoch(train_loader, train=True, epoch=epoch)
            val_metrics = self._run_epoch(val_loader, train=False, epoch=epoch)
            self._append_history(epoch, train_metrics, val_metrics)
            print(
                f"Epoch {epoch:03d} | train_loss={train_metrics['loss']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_coord={val_metrics['coord']:.4f} "
                f"val_outer={val_metrics['outer_coord']:.4f} "
                f"val_roundness={val_metrics['roundness']:.4f} "
                f"val_aperture={val_metrics['aperture']:.4f} "
                f"val_width={val_metrics['width']:.4f} "
                f"val_apd={val_metrics['aperture_delta']:.4f} "
                f"val_cls={val_metrics['closure']:.4f} "
                f"val_teacher={val_metrics['teacher']:.4f} "
                f"val_vis={val_metrics['viseme']:.4f} "
                f"val_vel={val_metrics['velocity']:.4f} "
                f"val_acc={val_metrics['accel']:.4f} "
                f"val_topi={val_metrics['topology_inner']:.4f} "
                f"val_topo={val_metrics['topology_outer']:.4f} "
                f"val_open={val_metrics['open_event']:.4f} "
                f"val_close={val_metrics['close_event']:.4f} "
            )

            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                best_path = self._save_checkpoint(epoch, "checkpoint_best", val_metrics)
                self._save_preview(self.val_ds, self.preview_dir / "val_preview_best.png")

            if epoch % self.cfg.save_every == 0 or epoch == self.cfg.epochs:
                self._save_checkpoint(epoch, f"checkpoint_e{epoch:03d}", val_metrics)
                self._save_preview(self.val_ds, self.preview_dir / f"val_preview_e{epoch:03d}.png")

        if best_path is None:
            raise RuntimeError("Best checkpoint was not saved.")

        best_ckpt = torch.load(best_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(best_ckpt["model"])
        test_metrics = self._evaluate_split(self.test_ds)
        (self.preview_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        self._save_preview(self.test_ds, self.preview_dir / "test_preview_best.png")
        print(
            f"Test | loss={test_metrics['loss']:.4f} "
            f"coord={test_metrics['coord']:.4f} "
            f"outer_coord={test_metrics['outer_coord']:.4f} "
            f"teeth={test_metrics['teeth']:.4f} "
            f"aperture={test_metrics['aperture']:.4f} width={test_metrics['width']:.4f} "
            f"roundness={test_metrics['roundness']:.4f} "
            f"apd={test_metrics['aperture_delta']:.4f} "
            f"closure={test_metrics['closure']:.4f} "
            f"teacher={test_metrics['teacher']:.4f} "
            f"viseme={test_metrics['viseme']:.4f} "
            f"velocity={test_metrics['velocity']:.4f} "
            f"accel={test_metrics['accel']:.4f} "
            f"topology_inner={test_metrics['topology_inner']:.4f} "
            f"topology_outer={test_metrics['topology_outer']:.4f} "
            f"open_event={test_metrics['open_event']:.4f} "
            f"close_event={test_metrics['close_event']:.4f}"
        )


def print_runtime_config(cfg: Config) -> None:
    device_name, vram_gb = get_runtime_device_summary()
    if vram_gb is None:
        print(f"Runtime device: {device_name}")
    else:
        print(f"Runtime device: {device_name} | VRAM={vram_gb:.1f} GB")
    print(
        f"batch_size={cfg.batch_size}, epochs={cfg.epochs}, sequence_length={cfg.sequence_length}, "
        f"context_frames={cfg.context_frames}, temporal_layers={cfg.temporal_layers}, "
        f"num_workers={cfg.num_workers}, prefetch_factor={cfg.prefetch_factor}, "
        f"target_mode={cfg.geometry_target_mode}, pca_dim={cfg.geometry_pca_dim}, "
        f"pad_short_runs={cfg.pad_short_runs}"
    )


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Train audio -> landmark+teeth sequence regressor.")
    parser.add_argument("--roi-root", type=Path, default=Config.roi_root)
    parser.add_argument("--landmark-root", type=Path, default=Config.landmark_root)
    parser.add_argument("--aud-root", type=Path, default=Config.aud_root)
    parser.add_argument("--teacher-embed-path", type=Path, default=Config.teacher_embed_path)
    parser.add_argument("--teacher-label-path", type=Path, default=Config.teacher_label_path)
    parser.add_argument("--split-path", type=Path, default=Config.split_path)
    parser.add_argument("--ckpt-dir", type=Path, default=Config.ckpt_dir)
    parser.add_argument("--preview-dir", type=Path, default=Config.preview_dir)
    parser.add_argument("--feature-dim", type=int, default=Config.feature_dim)
    parser.add_argument("--geometry-dim", type=int, default=Config.geometry_dim)
    parser.add_argument("--geometry-target-mode", type=str, choices=["raw", "pca"], default=Config.geometry_target_mode)
    parser.add_argument("--geometry-pca-dim", type=int, default=Config.geometry_pca_dim)
    parser.add_argument("--context-frames", type=int, default=Config.context_frames)
    parser.add_argument("--sequence-length", type=int, default=Config.sequence_length)
    parser.add_argument("--sequence-stride", type=int, default=Config.sequence_stride)
    parser.add_argument("--hidden-dim", type=int, default=Config.hidden_dim)
    parser.add_argument("--latent-dim", type=int, default=Config.latent_dim)
    parser.add_argument("--teacher-embed-dim", type=int, default=Config.teacher_embed_dim)
    parser.add_argument("--temporal-layers", type=int, default=Config.temporal_layers)
    parser.add_argument("--num-viseme-classes", type=int, default=Config.num_viseme_classes)
    parser.add_argument("--dropout", type=float, default=Config.dropout)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--num-workers", type=int, default=Config.num_workers)
    parser.add_argument("--prefetch-factor", type=int, default=Config.prefetch_factor)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--weight-decay", type=float, default=Config.weight_decay)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--val-ratio", type=float, default=Config.val_ratio)
    parser.add_argument("--test-ratio", type=float, default=Config.test_ratio)
    parser.add_argument("--overwrite-split", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=Config.max_train_samples)
    parser.add_argument("--max-val-samples", type=int, default=Config.max_val_samples)
    parser.add_argument("--max-test-samples", type=int, default=Config.max_test_samples)
    parser.add_argument("--video-to-audio-scale", type=float, default=Config.video_to_audio_scale)
    parser.add_argument("--geometry-smooth-window", type=int, default=Config.geometry_smooth_window)
    parser.add_argument("--teeth-smooth-window", type=int, default=Config.teeth_smooth_window)
    parser.add_argument("--offset-search-radius", type=int, default=Config.offset_search_radius)
    parser.add_argument("--offset-smooth-window", type=int, default=Config.offset_smooth_window)
    parser.add_argument("--lambda-target", type=float, default=Config.lambda_target)
    parser.add_argument("--lambda-coord", type=float, default=Config.lambda_coord)
    parser.add_argument("--lambda-outer-coord", type=float, default=Config.lambda_outer_coord)
    parser.add_argument("--lambda-teeth", type=float, default=Config.lambda_teeth)
    parser.add_argument("--lambda-teacher", type=float, default=Config.lambda_teacher)
    parser.add_argument("--lambda-viseme", type=float, default=Config.lambda_viseme)
    parser.add_argument("--lambda-aperture", type=float, default=Config.lambda_aperture)
    parser.add_argument("--lambda-width", type=float, default=Config.lambda_width)
    parser.add_argument("--lambda-roundness", type=float, default=Config.lambda_roundness)
    parser.add_argument("--lambda-aperture-delta", type=float, default=Config.lambda_aperture_delta)
    parser.add_argument("--lambda-open-event", type=float, default=Config.lambda_open_event)
    parser.add_argument("--lambda-close-event", type=float, default=Config.lambda_close_event)
    parser.add_argument("--lambda-closure", type=float, default=Config.lambda_closure)
    parser.add_argument("--closure-topk", type=int, default=Config.closure_topk)
    parser.add_argument("--lambda-bilabial-bce", type=float, default=Config.lambda_bilabial_bce)
    parser.add_argument("--lambda-velocity", type=float, default=Config.lambda_velocity)
    parser.add_argument("--lambda-accel", type=float, default=Config.lambda_accel)
    parser.add_argument("--lambda-topology-inner", type=float, default=Config.lambda_topology_inner)
    parser.add_argument("--lambda-topology-outer", type=float, default=Config.lambda_topology_outer)
    parser.add_argument("--rounded-frame-alpha", type=float, default=Config.rounded_frame_alpha)
    parser.add_argument("--rounded-frame-gamma", type=float, default=Config.rounded_frame_gamma)
    parser.add_argument("--narrow-frame-alpha", type=float, default=Config.narrow_frame_alpha)
    parser.add_argument("--outer-corner-alpha", type=float, default=Config.outer_corner_alpha)
    parser.add_argument("--pad-short-runs", action="store_true")
    parser.add_argument("--preview-count", type=int, default=Config.preview_count)
    parser.add_argument("--save-every", type=int, default=Config.save_every)
    args = parser.parse_args()

    return Config(
        roi_root=args.roi_root,
        landmark_root=args.landmark_root,
        aud_root=args.aud_root,
        teacher_embed_path=args.teacher_embed_path,
        teacher_label_path=args.teacher_label_path,
        split_path=args.split_path,
        ckpt_dir=args.ckpt_dir,
        preview_dir=args.preview_dir,
        feature_dim=args.feature_dim,
        geometry_dim=args.geometry_dim,
        geometry_target_mode=args.geometry_target_mode,
        geometry_pca_dim=args.geometry_pca_dim,
        context_frames=args.context_frames,
        sequence_length=args.sequence_length,
        sequence_stride=args.sequence_stride,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        teacher_embed_dim=args.teacher_embed_dim,
        temporal_layers=args.temporal_layers,
        num_viseme_classes=args.num_viseme_classes,
        dropout=args.dropout,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        overwrite_split=args.overwrite_split,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        video_to_audio_scale=args.video_to_audio_scale,
        geometry_smooth_window=args.geometry_smooth_window,
        teeth_smooth_window=args.teeth_smooth_window,
        offset_search_radius=args.offset_search_radius,
        offset_smooth_window=args.offset_smooth_window,
        lambda_target=args.lambda_target,
        lambda_coord=args.lambda_coord,
        lambda_outer_coord=args.lambda_outer_coord,
        lambda_teeth=args.lambda_teeth,
        lambda_teacher=args.lambda_teacher,
        lambda_viseme=args.lambda_viseme,
        lambda_aperture=args.lambda_aperture,
        lambda_width=args.lambda_width,
        lambda_roundness=args.lambda_roundness,
        lambda_aperture_delta=args.lambda_aperture_delta,
        lambda_open_event=args.lambda_open_event,
        lambda_close_event=args.lambda_close_event,
        lambda_closure=args.lambda_closure,
        closure_topk=args.closure_topk,
        lambda_bilabial_bce=args.lambda_bilabial_bce,
        lambda_velocity=args.lambda_velocity,
        lambda_accel=args.lambda_accel,
        lambda_topology_inner=args.lambda_topology_inner,
        lambda_topology_outer=args.lambda_topology_outer,
        rounded_frame_alpha=args.rounded_frame_alpha,
        rounded_frame_gamma=args.rounded_frame_gamma,
        narrow_frame_alpha=args.narrow_frame_alpha,
        outer_corner_alpha=args.outer_corner_alpha,
        pad_short_runs=args.pad_short_runs,
        preview_count=args.preview_count,
        save_every=args.save_every,
    )


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print_runtime_config(cfg)

    split = load_or_create_clip_split(
        roi_root=cfg.roi_root,
        split_path=cfg.split_path,
        seed=cfg.seed,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        overwrite=cfg.overwrite_split,
    )
    train_ds = AudioLandmarkDataset(cfg, "train", split)
    target_stats = train_ds.export_target_stats()
    val_ds = AudioLandmarkDataset(cfg, "val", split, target_stats)
    test_ds = AudioLandmarkDataset(cfg, "test", split, target_stats)
    trainer = AudioLandmarkTrainer(cfg, train_ds, val_ds, test_ds)
    trainer.train()


if __name__ == "__main__":
    main()
