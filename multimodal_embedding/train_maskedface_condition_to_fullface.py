from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multimodal_embedding.fullface_compositor_utils import (
    apply_letterbox_mask,
    apply_letterbox_rgb,
    build_boundary_band,
    collect_fullface_pairs,
    compute_letterbox_meta,
    extract_largest_dark_hole_mask,
    load_rgb,
    mask_uint8_to_tensor,
    rgb_uint8_to_tensor,
)
from multimodal_embedding.fullface_condition_models import (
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
from multimodal_embedding.roi_av_utils import clip_membership, get_runtime_device_summary, make_loader, parse_teacher_key, seed_everything

PAT_MASKED = re.compile(r"^crop_f(?P<frame>\d+)_p\d+_mask$", re.IGNORECASE)


def parse_masked_frame_idx(filename: str) -> Optional[int]:
    match = PAT_MASKED.match(Path(filename).stem)
    if match is None:
        return None
    return int(match.group("frame"))


def masked_mean(value: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if mask.shape != value.shape:
        mask = mask.expand_as(value)
    return (value * mask).sum() / mask.sum().clamp_min(eps)


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean((pred - target).abs(), mask)


def edge_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_dx = pred[..., 1:] - pred[..., :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    target_dx = target[..., 1:] - target[..., :-1]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    mask_dx = mask[..., 1:] * mask[..., :-1]
    mask_dy = mask[..., 1:, :] * mask[..., :-1, :]
    return 0.5 * (masked_l1_loss(pred_dx, target_dx, mask_dx) + masked_l1_loss(pred_dy, target_dy, mask_dy))


def apply_letterbox_multichannel(array: np.ndarray, meta) -> np.ndarray:
    channels = [apply_letterbox_mask(array[..., ch], meta) for ch in range(array.shape[2])]
    return np.stack(channels, axis=2)


def multichannel_uint8_to_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array.transpose(2, 0, 1).copy()).float().div_(255.0)


def square_bbox_from_mask(mask: torch.Tensor, margin: int = 10) -> tuple[int, int, int, int]:
    if mask.ndim == 3:
        mask_2d = mask[0]
    else:
        mask_2d = mask
    h, w = mask_2d.shape[-2:]
    coords = torch.nonzero(mask_2d > 0.5, as_tuple=False)
    if coords.numel() == 0:
        return 0, h, 0, w
    y0 = int(coords[:, 0].min().item())
    y1 = int(coords[:, 0].max().item()) + 1
    x0 = int(coords[:, 1].min().item())
    x1 = int(coords[:, 1].max().item()) + 1
    y0 = max(0, y0 - int(margin))
    y1 = min(h, y1 + int(margin))
    x0 = max(0, x0 - int(margin))
    x1 = min(w, x1 + int(margin))
    box_h = max(1, y1 - y0)
    box_w = max(1, x1 - x0)
    side = max(box_h, box_w)
    cy = 0.5 * float(y0 + y1)
    cx = 0.5 * float(x0 + x1)
    y0 = max(0, min(h - side, int(round(cy - side / 2.0))))
    x0 = max(0, min(w - side, int(round(cx - side / 2.0))))
    y1 = min(h, y0 + side)
    x1 = min(w, x0 + side)
    return y0, y1, x0, x1


def crop_batch_from_masks(images: torch.Tensor, masks: torch.Tensor, crop_size: int, margin: int) -> torch.Tensor:
    crops: List[torch.Tensor] = []
    for idx in range(images.shape[0]):
        y0, y1, x0, x1 = square_bbox_from_mask(masks[idx], margin=margin)
        patch = images[idx : idx + 1, :, y0:y1, x0:x1]
        if patch.shape[-2] == 0 or patch.shape[-1] == 0:
            patch = images[idx : idx + 1]
        patch = F.interpolate(patch, size=(int(crop_size), int(crop_size)), mode="bilinear", align_corners=False)
        crops.append(patch)
    return torch.cat(crops, dim=0)


def build_soft_blend_and_seam_masks(
    blend_mask: torch.Tensor,
    expand_radius: int,
    feather_radius: int,
    seam_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    soft_blend = build_expanded_blend_mask(blend_mask, expand_radius=expand_radius, feather_radius=feather_radius)
    seam_inner = build_expanded_blend_mask(blend_mask, expand_radius=expand_radius, feather_radius=0)
    seam_outer = build_expanded_blend_mask(blend_mask, expand_radius=expand_radius + seam_width, feather_radius=0)
    seam_mask = torch.clamp(seam_outer - seam_inner, 0.0, 1.0)
    return soft_blend, seam_mask


class FrozenVGGPerceptual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.is_ready = False
        self.load_error: str | None = None
        try:
            features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
            self.blocks = torch.nn.ModuleList(
                [
                    features[:4].eval(),
                    features[4:9].eval(),
                    features[9:16].eval(),
                ]
            )
            for block in self.blocks:
                for param in block.parameters():
                    param.requires_grad = False
            self.is_ready = True
        except Exception as exc:  # pragma: no cover - environment dependent
            self.blocks = torch.nn.ModuleList()
            self.load_error = str(exc)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.is_ready:
            return pred.new_zeros(())
        pred_feat = (pred.float() - self.mean) / self.std
        target_feat = (target.float() - self.mean) / self.std
        loss = pred_feat.new_zeros(())
        for block in self.blocks:
            pred_feat = block(pred_feat)
            with torch.no_grad():
                target_feat = block(target_feat)
            loss = loss + F.l1_loss(pred_feat, target_feat)
        return loss


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class Config:
    masked_root: Path = PROJECT_ROOT / "data/processed/masked_landmark_out"
    clean_root: Path = PROJECT_ROOT / "data/processed/facial"
    geometry_root: Path = PROJECT_ROOT / "data/processed/frontalized_facial81_with_only_trainsets"
    pose_root: Path = PROJECT_ROOT / "data/processed/pose"
    masked_subdir: str = "masked"
    clean_subdir: str = "crops"
    teacher_embed_path: Path = PROJECT_ROOT / "data/processed/moco_landmark_out_teeth_overfit_k_64/final_all_embeds.npy"
    teacher_label_path: Path = PROJECT_ROOT / "data/processed/moco_landmark_out_teeth_overfit_k_64/final_all_labels.npy"
    split_path: Path = PROJECT_ROOT / "data/splits/roi_av_clip_split_holdout_P5_56_rand100_v1.json"
    ckpt_dir: Path = PROJECT_ROOT / "checkpoints/maskedface_viseme_to_fullface_v1"
    preview_dir: Path = PROJECT_ROOT / "outputs/maskedface_viseme_to_fullface_v1"
    condition_kind: str = "embed"
    condition_dim: int = 768
    num_viseme_classes: int = 64
    geometry_dim: int = 81
    angular_dim: int = 4
    angular_source: str = "auto"
    use_view_geometry: bool = True
    viseme_dim: int = 0
    use_viseme_condition: bool = False
    geometry_channels: int = 12
    geometry_render_channels: int = 4
    image_size: int = 192
    cond_channels: int = 16
    base_channels: int = 24
    skip_mouth_scale: float = 0.12
    boundary_radius: int = 8
    batch_size: int = 8
    epochs: int = 5
    lr: float = 2e-4
    weight_decay: float = 0.01
    num_workers: int = -1
    prefetch_factor: int = 4
    seed: int = 42
    max_train_samples: int = 0
    max_val_samples: int = 0
    max_test_samples: int = 0
    reference_mode: str = "first"
    fixed_reference: bool = True
    lambda_global: float = 0.2
    lambda_mouth: float = 1.0
    lambda_boundary: float = 0.75
    lambda_edge: float = 0.2
    lambda_bg: float = 0.1
    lambda_pair: float = 0.3
    lambda_temp: float = 0.2
    lambda_boundary_temp: float = 0.1
    lambda_alpha_temp: float = 0.05
    lambda_alpha_shape: float = 0.05
    lambda_seam: float = 0.15
    lambda_mouth_perc: float = 0.08
    lambda_roi: float = 0.5
    train_pair_interval: int = 2
    pair_sample_rate: float = 0.25
    val_pair_sample_rate: float = 1.0
    temporal_enabled: bool = True
    temporal_layers: int = 1
    temporal_chunk_len: int = 4
    mouth_perc_crop_size: int = 96
    mouth_perc_margin: int = 10
    blend_expand_radius: int = 2
    blend_feather_radius: int = 3
    roi_context_radius: int = 10
    roi_blend_feather_radius: int = 5
    seam_width: int = 5
    use_absolute_compositor: bool = False
    use_roi_refiner: bool = False
    roi_refine_size: int = 96
    roi_margin: int = 12
    preview_count: int = 6
    channels_last: bool = True
    resume_from: Optional[Path] = None


class MaskedFaceConditionDataset(torch.utils.data.Dataset):
    def __init__(self, cfg: Config, split_name: str, split: Dict[str, object]):
        self.cfg = cfg
        self.split_name = split_name
        clip_set = clip_membership(split, split_name)
        all_pairs = collect_fullface_pairs(
            masked_root=cfg.masked_root,
            clean_root=cfg.clean_root,
            masked_subdir=cfg.masked_subdir,
            clean_subdir=cfg.clean_subdir,
        )

        self.teacher_embeds = self._load_teacher_embed_map(cfg.teacher_embed_path)
        self.teacher_labels = self._load_teacher_label_map(cfg.teacher_label_path)
        self.skipped_missing_condition = 0
        self.skipped_missing_geometry = 0
        self.video_to_records: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        self.items: List[Dict[str, object]] = []
        self.reference_records: Dict[str, Dict[str, object]] = {}
        self._reference_bundle_cache: Dict[str, Dict[str, object]] = {}
        self._pose_lookup_cache: Dict[str, Dict[int, np.ndarray]] = {}
        self._pose_frame_ids_cache: Dict[str, List[int]] = {}

        for item in all_pairs:
            video_id = str(item["video_id"])
            if video_id not in clip_set:
                continue
            frame_idx = parse_masked_frame_idx(str(item["filename"]))
            if frame_idx is None:
                continue
            cond = self._resolve_condition(video_id, frame_idx)
            if cond is None:
                self.skipped_missing_condition += 1
                continue
            geometry_path = self._resolve_geometry_path(video_id, str(item["filename"]))
            if geometry_path is None:
                self.skipped_missing_geometry += 1
                continue
            geometry_vec = np.load(geometry_path).astype(np.float32).reshape(-1)
            if geometry_vec.shape[0] != int(self.cfg.geometry_dim):
                self.skipped_missing_geometry += 1
                continue
            pose_vec = self._resolve_pose_vec(video_id, str(item["filename"]))
            entry = {
                "video_id": video_id,
                "frame_idx": int(frame_idx),
                "filename": str(item["filename"]),
                "masked_path": item["masked_path"],
                "clean_path": item["clean_path"],
                "condition": cond,
                "geometry_vec": geometry_vec,
                "pose_vec": pose_vec,
            }
            self.video_to_records[video_id].append(entry)

        self.video_to_records = {
            video_id: sorted(records, key=lambda rec: (int(rec["frame_idx"]), str(rec["filename"])))
            for video_id, records in self.video_to_records.items()
        }
        if bool(self.cfg.fixed_reference):
            self.reference_records = {
                video_id: self._pick_reference_record(records)
                for video_id, records in self.video_to_records.items()
                if records
            }
        for records in self.video_to_records.values():
            self.items.extend(records)

        max_samples = {"train": cfg.max_train_samples, "val": cfg.max_val_samples, "test": cfg.max_test_samples}[split_name]
        if max_samples > 0:
            self.items = self.items[: int(max_samples)]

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

    def _resolve_condition(self, video_id: str, frame_idx: int) -> Optional[np.ndarray]:
        if self.cfg.condition_kind == "embed":
            cond = self.teacher_embeds.get((video_id, frame_idx))
            if cond is None:
                return None
            cond = np.asarray(cond, dtype=np.float32).reshape(-1)
            if cond.shape[0] != int(self.cfg.condition_dim):
                return None
            return cond.astype(np.float32)
        label = self.teacher_labels.get((video_id, frame_idx))
        if label is None:
            return None
        onehot = np.zeros((int(self.cfg.num_viseme_classes),), dtype=np.float32)
        if 0 <= int(label) < int(self.cfg.num_viseme_classes):
            onehot[int(label)] = 1.0
        return onehot

    def _resolve_viseme_vec(self, video_id: str, frame_idx: int) -> np.ndarray:
        dims = int(self.cfg.viseme_dim)
        if dims <= 0 or not bool(self.cfg.use_viseme_condition):
            return np.zeros((0,), dtype=np.float32)
        label = self.teacher_labels.get((video_id, frame_idx))
        vec = np.zeros((dims,), dtype=np.float32)
        if label is None:
            return vec
        if 0 <= int(label) < dims:
            vec[int(label)] = 1.0
        return vec

    def _resolve_geometry_path(self, video_id: str, filename: str) -> Optional[Path]:
        geometry_name = Path(filename).with_suffix(".npy").name
        geometry_path = self.cfg.geometry_root / video_id / geometry_name
        if not geometry_path.exists():
            return None
        return geometry_path

    def _load_pose_lookup(self, video_id: str) -> Tuple[Dict[int, np.ndarray], List[int]]:
        cached = self._pose_lookup_cache.get(video_id)
        cached_ids = self._pose_frame_ids_cache.get(video_id)
        if cached is not None and cached_ids is not None:
            return cached, cached_ids
        pose_dir = self.cfg.pose_root / video_id
        pose_lookup: Dict[int, np.ndarray] = {}
        if pose_dir.exists():
            for pose_path in pose_dir.glob("*.npy"):
                frame_idx = parse_masked_frame_idx(pose_path.name)
                if frame_idx is None:
                    continue
                pose_value = np.load(pose_path).astype(np.float32).reshape(-1)
                if pose_value.shape[0] < 6:
                    continue
                pose_lookup[int(frame_idx)] = pose_value[:6].astype(np.float32)
        pose_frame_ids = sorted(pose_lookup.keys())
        self._pose_lookup_cache[video_id] = pose_lookup
        self._pose_frame_ids_cache[video_id] = pose_frame_ids
        return pose_lookup, pose_frame_ids

    def _resolve_pose_vec(self, video_id: str, filename: str) -> Optional[np.ndarray]:
        frame_idx = parse_masked_frame_idx(filename)
        if frame_idx is None:
            return None
        pose_lookup, pose_frame_ids = self._load_pose_lookup(video_id)
        if not pose_frame_ids:
            return None
        exact = pose_lookup.get(int(frame_idx))
        if exact is not None:
            return exact.astype(np.float32)
        nearest_frame_idx = min(pose_frame_ids, key=lambda idx: abs(int(idx) - int(frame_idx)))
        return pose_lookup.get(int(nearest_frame_idx))

    def _select_reference_record(self, video_id: str, target_frame_idx: int) -> Dict[str, object]:
        if bool(self.cfg.fixed_reference):
            ref = self.reference_records.get(video_id)
            if ref is not None:
                return ref
        records = self.video_to_records[video_id]
        mode = str(self.cfg.reference_mode).lower()
        if mode == "first":
            return records[0]
        if mode == "center":
            return records[len(records) // 2]
        if mode == "random_any":
            return records[int(np.random.randint(len(records)))]
        # default: random_other
        candidates = [record for record in records if int(record["frame_idx"]) != int(target_frame_idx)]
        if not candidates:
            return records[0]
        return candidates[int(np.random.randint(len(candidates)))]

    def _pick_reference_record(self, records: List[Dict[str, object]]) -> Dict[str, object]:
        mode = str(self.cfg.reference_mode).lower()
        if not records:
            raise ValueError("Cannot pick reference from empty record list")
        if mode == "center":
            return records[len(records) // 2]
        if mode in {"random_any", "random_other"}:
            return records[int(np.random.randint(len(records)))]
        return records[0]

    def _select_pair_target_record(self, video_id: str, target_frame_idx: int) -> Dict[str, object]:
        records = self.video_to_records[video_id]
        candidates = [record for record in records if int(record["frame_idx"]) != int(target_frame_idx)]
        if not candidates:
            return records[0]
        return candidates[int(np.random.randint(len(candidates)))]

    def _select_temporal_chunk_records(self, video_id: str, target_frame_idx: int) -> Tuple[List[Dict[str, object]], List[float]]:
        records = self.video_to_records[video_id]
        match_idx = None
        for idx, record in enumerate(records):
            if int(record["frame_idx"]) == int(target_frame_idx):
                match_idx = idx
                break
        if match_idx is None:
            if not records:
                raise ValueError(f"No records available for video_id={video_id}")
            chunk_len = max(1, int(self.cfg.temporal_chunk_len))
            return [records[0] for _ in range(chunk_len)], [1.0] + [0.0 for _ in range(chunk_len - 1)]
        chunk_len = max(1, int(self.cfg.temporal_chunk_len))
        chunk_records: List[Dict[str, object]] = []
        active_mask: List[float] = []
        for offset in range(chunk_len):
            record_idx = match_idx + offset
            if record_idx < len(records):
                chunk_records.append(records[record_idx])
                active_mask.append(1.0)
            else:
                chunk_records.append(records[-1])
                active_mask.append(0.0)
        active_mask[0] = 1.0
        return chunk_records, active_mask

    def _build_reference_bundle(self, ref_item: Dict[str, object]) -> Dict[str, object]:
        cache_key = str(ref_item["masked_path"])
        cached = self._reference_bundle_cache.get(cache_key)
        if cached is not None:
            return cached

        masked_rgb = load_rgb(ref_item["masked_path"])
        hole_mask = extract_largest_dark_hole_mask(masked_rgb)
        boundary_mask = build_boundary_band(hole_mask, radius=self.cfg.boundary_radius)
        meta = compute_letterbox_meta(masked_rgb.shape[0], masked_rgb.shape[1], self.cfg.image_size)
        pose_vec = None
        if ref_item.get("pose_vec") is not None:
            pose_vec = np.asarray(ref_item["pose_vec"], dtype=np.float32).reshape(-1)
        angular_vec = extract_angular_features(
            hole_mask,
            angular_dim=int(self.cfg.angular_dim),
            pose_vec=pose_vec,
            angular_source=str(self.cfg.angular_source),
        )
        bundle = {
            "masked_image": rgb_uint8_to_tensor(apply_letterbox_rgb(masked_rgb, meta)),
            "mouth_mask": mask_uint8_to_tensor(apply_letterbox_mask(hole_mask, meta)),
            "boundary_mask": mask_uint8_to_tensor(apply_letterbox_mask(boundary_mask, meta)),
            "hole_mask": hole_mask,
            "meta": meta,
            "angular_vec": torch.from_numpy(np.asarray(angular_vec, dtype=np.float32)),
            "pose_vec": None if pose_vec is None else pose_vec.astype(np.float32),
        }
        self._reference_bundle_cache[cache_key] = bundle
        return bundle

    def _build_target_bundle(
        self,
        record: Dict[str, object],
        hole_mask: np.ndarray,
        meta,
        pose_vec: Optional[np.ndarray],
    ) -> Dict[str, object]:
        clean_rgb = load_rgb(record["clean_path"])
        geometry_front = np.asarray(record["geometry_vec"], dtype=np.float32).reshape(-1)
        if geometry_front.shape[0] != int(self.cfg.geometry_dim):
            raise ValueError(f"Unexpected geometry shape for {record['filename']}: {geometry_front.shape}")
        geometry_condition_vec, geometry_view = build_geometry_condition_vector(
            geometry_front,
            pose_vec=pose_vec,
            include_view_geometry=bool(self.cfg.use_view_geometry),
        )
        geometry_render = render_geometry_as_maps(
            geometry=geometry_view,
            hole_mask=hole_mask,
            geometry_render_channels=int(self.cfg.geometry_render_channels),
            pose_vec=None,
        )
        return {
            "target_image": rgb_uint8_to_tensor(apply_letterbox_rgb(clean_rgb, meta)),
            "condition_vec": torch.from_numpy(np.asarray(record["condition"], dtype=np.float32)),
            "viseme_vec": torch.from_numpy(self._resolve_viseme_vec(str(record["video_id"]), int(record["frame_idx"]))),
            "geometry_vec": torch.from_numpy(geometry_condition_vec),
            "geometry_render": multichannel_uint8_to_tensor(apply_letterbox_multichannel(geometry_render, meta)),
        }

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.items[idx]
        ref_item = self._select_reference_record(str(item["video_id"]), int(item["frame_idx"]))
        ref_bundle = self._build_reference_bundle(ref_item)
        hole_mask = ref_bundle["hole_mask"]
        meta = ref_bundle["meta"]
        ref_pose_vec = ref_bundle.get("pose_vec")

        target_bundle = self._build_target_bundle(item, hole_mask, meta, ref_pose_vec)
        pair_prob = float(self.cfg.pair_sample_rate) if self.split_name == "train" else float(self.cfg.val_pair_sample_rate)
        pair_active = float(self.cfg.lambda_pair) > 0.0 and float(np.random.rand()) < max(0.0, min(1.0, pair_prob))
        if pair_active:
            pair_item = self._select_pair_target_record(str(item["video_id"]), int(item["frame_idx"]))
            pair_bundle = self._build_target_bundle(pair_item, hole_mask, meta, ref_pose_vec)
            pair_target_frame_idx = int(pair_item["frame_idx"])
        else:
            pair_bundle = target_bundle
            pair_target_frame_idx = int(item["frame_idx"])
        temporal_items, temporal_active_mask = self._select_temporal_chunk_records(str(item["video_id"]), int(item["frame_idx"]))
        temporal_bundles = [self._build_target_bundle(temporal_item, hole_mask, meta, ref_pose_vec) for temporal_item in temporal_items]
        sample = {
            "masked_image": ref_bundle["masked_image"],
            "mouth_mask": ref_bundle["mouth_mask"],
            "boundary_mask": ref_bundle["boundary_mask"],
            "angular_vec": ref_bundle["angular_vec"],
            "video_id": str(item["video_id"]),
            "filename": str(item["filename"]),
            "target_frame_idx": int(item["frame_idx"]),
            "reference_frame_idx": int(ref_item["frame_idx"]),
            "reference_filename": str(ref_item["filename"]),
            "pair_target_frame_idx": pair_target_frame_idx,
            "pair_active": torch.tensor(float(pair_active), dtype=torch.float32),
            "temporal_target_frame_idxs": torch.tensor([int(temporal_item["frame_idx"]) for temporal_item in temporal_items], dtype=torch.int64),
            "temporal_active": torch.tensor(np.asarray(temporal_active_mask, dtype=np.float32)),
        }
        sample.update(target_bundle)
        sample["pair_target_image"] = pair_bundle["target_image"]
        sample["pair_condition_vec"] = pair_bundle["condition_vec"]
        sample["pair_viseme_vec"] = pair_bundle["viseme_vec"]
        sample["pair_geometry_vec"] = pair_bundle["geometry_vec"]
        sample["pair_geometry_render"] = pair_bundle["geometry_render"]
        sample["temporal_target_image"] = torch.stack([bundle["target_image"] for bundle in temporal_bundles], dim=0)
        sample["temporal_condition_vec"] = torch.stack([bundle["condition_vec"] for bundle in temporal_bundles], dim=0)
        sample["temporal_viseme_vec"] = torch.stack([bundle["viseme_vec"] for bundle in temporal_bundles], dim=0)
        sample["temporal_geometry_vec"] = torch.stack([bundle["geometry_vec"] for bundle in temporal_bundles], dim=0)
        sample["temporal_geometry_render"] = torch.stack([bundle["geometry_render"] for bundle in temporal_bundles], dim=0)
        return sample


class Trainer:
    def __init__(self, cfg: Config, train_ds: MaskedFaceConditionDataset, val_ds: MaskedFaceConditionDataset, test_ds: MaskedFaceConditionDataset):
        self.cfg = cfg
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds
        self.model_geometry_dim = int(cfg.geometry_dim) * (2 if bool(cfg.use_view_geometry) else 1)
        self.device = detect_device()
        self.amp_enabled = self.device.type == "cuda"
        self.use_channels_last = self.device.type == "cuda" and cfg.channels_last
        self.model = MaskedFaceConditionedUNet(
            image_channels=3 + 1 + 1 + int(cfg.geometry_render_channels),
            cond_dim=int(cfg.condition_dim),
            geometry_dim=int(self.model_geometry_dim),
            angular_dim=int(cfg.angular_dim),
            viseme_dim=int(cfg.viseme_dim) if bool(cfg.use_viseme_condition) else 0,
            base_channels=int(cfg.base_channels),
            geometry_render_channels=int(cfg.geometry_render_channels),
            skip_mouth_scale=float(cfg.skip_mouth_scale),
            temporal_enabled=bool(cfg.temporal_enabled),
            temporal_layers=int(cfg.temporal_layers),
            use_absolute_compositor=bool(cfg.use_absolute_compositor),
            use_roi_refiner=bool(cfg.use_roi_refiner),
            roi_refine_size=int(cfg.roi_refine_size),
        ).to(self.device)
        if self.use_channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.mouth_perceptual = FrozenVGGPerceptual().to(self.device)
        self.mouth_perceptual.eval()
        if float(self.cfg.lambda_mouth_perc) > 0.0 and not self.mouth_perceptual.is_ready:
            print(f"[warn] disabling mouth perceptual loss because VGG16 weights could not be loaded: {self.mouth_perceptual.load_error}")
            self.cfg.lambda_mouth_perc = 0.0
        self.ckpt_dir = cfg.ckpt_dir
        self.preview_dir = cfg.preview_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.ckpt_dir / "train_history.csv"
        self.config_path = self.ckpt_dir / "config.json"
        self.start_epoch = 1
        self.best_val = float("inf")
        self.history_rows: List[Dict[str, float | int]] = []
        self._save_config()
        self._resume_if_requested()

    def _save_config(self) -> None:
        payload = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()}
        payload["source_geometry_dim"] = int(self.cfg.geometry_dim)
        payload["geometry_condition_dim"] = int(self.model_geometry_dim)
        self.config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_existing_history(self) -> List[Dict[str, float | int]]:
        if not self.history_path.exists():
            return []
        with self.history_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows: List[Dict[str, float | int]] = []
            for row in reader:
                parsed: Dict[str, float | int] = {}
                for key, value in row.items():
                    if value is None or value == "":
                        continue
                    if key == "epoch":
                        parsed[key] = int(float(value))
                    else:
                        parsed[key] = float(value)
                rows.append(parsed)
            return rows

    def _resume_if_requested(self) -> None:
        if self.cfg.resume_from is None:
            return
        resume_path = Path(self.cfg.resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
        payload = torch.load(resume_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model"])
        if "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        if "scaler" in payload and payload["scaler"] is not None:
            self.scaler.load_state_dict(payload["scaler"])
        self.start_epoch = int(payload.get("epoch", 0)) + 1
        self.history_rows = payload.get("history_rows", []) or self._load_existing_history()
        if "best_val" in payload:
            self.best_val = float(payload["best_val"])
        elif self.history_rows:
            self.best_val = min(float(row.get("val_loss", float("inf"))) for row in self.history_rows)
        elif isinstance(payload.get("metrics"), dict):
            self.best_val = float(payload["metrics"].get("val_loss", float("inf")))
        print(f"[resume] loaded {resume_path} -> restarting from epoch {self.start_epoch:03d}")

    def _prepare_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        masked = batch["masked_image"].to(self.device, non_blocking=True)
        target = batch["target_image"].to(self.device, non_blocking=True)
        pair_target = batch["pair_target_image"].to(self.device, non_blocking=True)
        temporal_target = batch["temporal_target_image"].to(self.device, non_blocking=True)
        mouth = batch["mouth_mask"].to(self.device, non_blocking=True)
        boundary = batch["boundary_mask"].to(self.device, non_blocking=True)
        cond = batch["condition_vec"].to(self.device, non_blocking=True)
        viseme = batch["viseme_vec"].to(self.device, non_blocking=True)
        pair_cond = batch["pair_condition_vec"].to(self.device, non_blocking=True)
        pair_viseme = batch["pair_viseme_vec"].to(self.device, non_blocking=True)
        temporal_cond = batch["temporal_condition_vec"].to(self.device, non_blocking=True)
        temporal_viseme = batch["temporal_viseme_vec"].to(self.device, non_blocking=True)
        geometry = batch["geometry_vec"].to(self.device, non_blocking=True)
        pair_geometry = batch["pair_geometry_vec"].to(self.device, non_blocking=True)
        temporal_geometry = batch["temporal_geometry_vec"].to(self.device, non_blocking=True)
        geometry_render = batch["geometry_render"].to(self.device, non_blocking=True)
        pair_geometry_render = batch["pair_geometry_render"].to(self.device, non_blocking=True)
        temporal_geometry_render = batch["temporal_geometry_render"].to(self.device, non_blocking=True)
        angular = batch["angular_vec"].to(self.device, non_blocking=True)
        pair_active = batch["pair_active"].to(self.device, non_blocking=True).view(-1)
        temporal_active = batch["temporal_active"].to(self.device, non_blocking=True)
        if self.use_channels_last:
            masked = masked.contiguous(memory_format=torch.channels_last)
            target = target.contiguous(memory_format=torch.channels_last)
            pair_target = pair_target.contiguous(memory_format=torch.channels_last)
        blend = torch.clamp(mouth + boundary, 0.0, 1.0)
        bg_mask = torch.clamp(1.0 - blend, 0.0, 1.0)
        return {
            "masked": masked,
            "target": target,
            "pair_target": pair_target,
            "temporal_target": temporal_target,
            "mouth": mouth,
            "boundary": boundary,
            "blend": blend,
            "bg_mask": bg_mask,
            "cond": cond,
            "viseme": viseme,
            "pair_cond": pair_cond,
            "pair_viseme": pair_viseme,
            "temporal_cond": temporal_cond,
            "temporal_viseme": temporal_viseme,
            "geometry": geometry,
            "pair_geometry": pair_geometry,
            "temporal_geometry": temporal_geometry,
            "geometry_render": geometry_render,
            "pair_geometry_render": pair_geometry_render,
            "temporal_geometry_render": temporal_geometry_render,
            "angular": angular,
            "pair_active": pair_active,
            "temporal_active": temporal_active,
        }

    def _predict(
        self,
        masked: torch.Tensor,
        mouth: torch.Tensor,
        boundary: torch.Tensor,
        cond: torch.Tensor,
        viseme: torch.Tensor,
        geometry: torch.Tensor,
        geometry_render: torch.Tensor,
        blend: torch.Tensor,
        angular: torch.Tensor | None = None,
        fused_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pred, _, _ = self._predict_outputs(masked, mouth, boundary, cond, viseme, geometry, geometry_render, blend, angular=angular, fused_cond=fused_cond)
        return pred

    def _predict_outputs(
        self,
        masked: torch.Tensor,
        mouth: torch.Tensor,
        boundary: torch.Tensor,
        cond: torch.Tensor,
        viseme: torch.Tensor,
        geometry: torch.Tensor,
        geometry_render: torch.Tensor,
        blend: torch.Tensor,
        angular: torch.Tensor | None = None,
        fused_cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        generated_rgb, alpha = self.model(masked, mouth, boundary, cond, geometry, geometry_render, angular_vec=angular, viseme_vec=viseme, fused_cond=fused_cond)
        pred = compose_generated_face(
            masked,
            generated_rgb,
            alpha,
            blend,
            absolute_rgb=bool(self.cfg.use_absolute_compositor),
            feather_radius=int(self.cfg.blend_feather_radius),
            expand_radius=int(self.cfg.blend_expand_radius),
        )
        if bool(self.cfg.use_roi_refiner) and self.model.roi_refiner is not None:
            boxes = square_boxes_from_masks_torch(blend, margin=int(self.cfg.roi_margin))
            crop_size = int(self.cfg.roi_refine_size)
            masked_crop = crop_batch_with_boxes(masked, boxes, crop_size)
            pred_crop = crop_batch_with_boxes(pred, boxes, crop_size)
            mouth_crop = crop_batch_with_boxes(mouth, boxes, crop_size)
            boundary_crop = crop_batch_with_boxes(boundary, boxes, crop_size)
            geometry_render_crop = crop_batch_with_boxes(geometry_render, boxes, crop_size)
            roi_rgb, roi_alpha = self.model.refine_roi(masked_crop, pred_crop, mouth_crop, boundary_crop, geometry_render_crop, fused_cond if fused_cond is not None else self.model.fuse_condition(cond, geometry, angular, viseme_vec=viseme))
            roi_base_blend = torch.clamp(mouth_crop + boundary_crop, 0.0, 1.0)
            roi_blend = build_expanded_blend_mask(
                roi_base_blend,
                expand_radius=int(self.cfg.roi_context_radius),
                feather_radius=int(self.cfg.roi_blend_feather_radius),
            )
            refined_crop = compose_generated_face(
                pred_crop,
                roi_rgb,
                roi_alpha,
                roi_base_blend,
                absolute_rgb=True,
                feather_radius=int(self.cfg.roi_blend_feather_radius),
                expand_radius=int(self.cfg.roi_context_radius),
            )
            pred = paste_batch_with_boxes(
                pred,
                refined_crop,
                boxes,
                blend_masks=roi_blend,
                feather_radius=0,
            )
        return pred, generated_rgb, alpha

    def _forward(self, batch_t: Dict[str, torch.Tensor], compute_pair: bool, pair_scale: float = 1.0) -> Dict[str, torch.Tensor]:
        temporal_target = batch_t["temporal_target"]
        temporal_cond = batch_t["temporal_cond"]
        temporal_viseme = batch_t["temporal_viseme"]
        temporal_geometry = batch_t["temporal_geometry"]
        temporal_geometry_render = batch_t["temporal_geometry_render"]
        temporal_active = batch_t["temporal_active"]

        batch_size, chunk_len = temporal_cond.shape[:2]
        angular_seq = batch_t["angular"].unsqueeze(1).expand(-1, chunk_len, -1)
        fused_seq = self.model.fuse_condition(temporal_cond, temporal_geometry, angular_seq, viseme_vec=temporal_viseme)
        fused_seq, _ = self.model.temporalize_condition(fused_seq)

        masked_seq = batch_t["masked"].unsqueeze(1).expand(-1, chunk_len, -1, -1, -1)
        mouth_seq = batch_t["mouth"].unsqueeze(1).expand(-1, chunk_len, -1, -1, -1)
        boundary_seq = batch_t["boundary"].unsqueeze(1).expand(-1, chunk_len, -1, -1, -1)
        blend_seq = batch_t["blend"].unsqueeze(1).expand(-1, chunk_len, -1, -1, -1)
        bg_mask_seq = batch_t["bg_mask"].unsqueeze(1).expand(-1, chunk_len, -1, -1, -1)

        pred_seq, _, alpha_seq = self._predict_outputs(
            masked_seq.reshape(batch_size * chunk_len, *masked_seq.shape[2:]),
            mouth_seq.reshape(batch_size * chunk_len, *mouth_seq.shape[2:]),
            boundary_seq.reshape(batch_size * chunk_len, *boundary_seq.shape[2:]),
            temporal_cond.reshape(batch_size * chunk_len, -1),
            temporal_viseme.reshape(batch_size * chunk_len, -1),
            temporal_geometry.reshape(batch_size * chunk_len, -1),
            temporal_geometry_render.reshape(batch_size * chunk_len, *temporal_geometry_render.shape[2:]),
            blend_seq.reshape(batch_size * chunk_len, *blend_seq.shape[2:]),
            angular=angular_seq.reshape(batch_size * chunk_len, -1),
            fused_cond=fused_seq.reshape(batch_size * chunk_len, -1),
        )
        pred_seq = pred_seq.view(batch_size, chunk_len, *temporal_target.shape[2:])
        alpha_seq = alpha_seq.view(batch_size, chunk_len, 1, *temporal_target.shape[-2:])

        frame_mask = temporal_active[:, :, None, None, None]
        loss_global = masked_mean((pred_seq - temporal_target).abs(), frame_mask)
        loss_mouth = masked_l1_loss(pred_seq, temporal_target, mouth_seq * frame_mask)
        loss_boundary = masked_l1_loss(pred_seq, temporal_target, boundary_seq * frame_mask)
        loss_edge = edge_l1_loss(pred_seq, temporal_target, blend_seq * frame_mask)
        loss_bg = masked_l1_loss(pred_seq, temporal_target, bg_mask_seq * frame_mask)
        flat_soft_blend, _ = build_soft_blend_and_seam_masks(
            blend_seq.reshape(batch_size * chunk_len, *blend_seq.shape[2:]),
            expand_radius=int(self.cfg.blend_expand_radius),
            feather_radius=int(self.cfg.blend_feather_radius),
            seam_width=int(self.cfg.seam_width),
        )
        seam_expand_radius = max(
            int(self.cfg.blend_expand_radius),
            int(self.cfg.roi_context_radius) if bool(self.cfg.use_roi_refiner) else 0,
        )
        seam_feather_radius = max(
            int(self.cfg.blend_feather_radius),
            int(self.cfg.roi_blend_feather_radius) if bool(self.cfg.use_roi_refiner) else 0,
        )
        _, flat_seam_mask = build_soft_blend_and_seam_masks(
            blend_seq.reshape(batch_size * chunk_len, *blend_seq.shape[2:]),
            expand_radius=seam_expand_radius,
            feather_radius=seam_feather_radius,
            seam_width=int(self.cfg.seam_width),
        )
        soft_blend_seq = flat_soft_blend.view(batch_size, chunk_len, 1, *temporal_target.shape[-2:])
        seam_seq = flat_seam_mask.view(batch_size, chunk_len, 1, *temporal_target.shape[-2:])
        loss_seam = masked_l1_loss(pred_seq, temporal_target, seam_seq * frame_mask)
        loss_alpha_shape = masked_mean((alpha_seq - soft_blend_seq).abs(), soft_blend_seq * frame_mask)
        if bool(self.cfg.use_roi_refiner):
            roi_boxes = square_boxes_from_masks_torch(blend_seq[:, 0], margin=int(self.cfg.roi_margin))
            pred_roi = crop_batch_with_boxes(pred_seq[:, 0], roi_boxes, int(self.cfg.roi_refine_size))
            target_roi = crop_batch_with_boxes(temporal_target[:, 0], roi_boxes, int(self.cfg.roi_refine_size))
            loss_roi = F.l1_loss(pred_roi, target_roi)
        else:
            loss_roi = loss_global.new_zeros(())
        if float(self.cfg.lambda_mouth_perc) > 0.0:
            perc_mask = torch.clamp(mouth_seq[:, 0] + boundary_seq[:, 0], 0.0, 1.0)
            pred_crop = crop_batch_from_masks(
                pred_seq[:, 0],
                perc_mask,
                crop_size=int(self.cfg.mouth_perc_crop_size),
                margin=int(self.cfg.mouth_perc_margin),
            )
            target_crop = crop_batch_from_masks(
                temporal_target[:, 0],
                perc_mask,
                crop_size=int(self.cfg.mouth_perc_crop_size),
                margin=int(self.cfg.mouth_perc_margin),
            )
            with torch.amp.autocast("cuda", enabled=False):
                loss_mouth_perc = self.mouth_perceptual(pred_crop, target_crop)
        else:
            loss_mouth_perc = loss_global.new_zeros(())

        pred = pred_seq[:, 0]
        if float(self.cfg.lambda_temp) > 0.0 and chunk_len > 1:
            step_mask = (temporal_active[:, 1:] * temporal_active[:, :-1])[:, :, None, None, None]
            if bool(torch.any(step_mask > 0.5)):
                pred_delta = pred_seq[:, 1:] - pred_seq[:, :-1]
                target_delta = temporal_target[:, 1:] - temporal_target[:, :-1]
                loss_temp = masked_l1_loss(pred_delta, target_delta, mouth_seq[:, 1:] * step_mask)
                loss_boundary_temp = masked_l1_loss(pred_delta, target_delta, boundary_seq[:, 1:] * step_mask)
                alpha_delta = alpha_seq[:, 1:] - alpha_seq[:, :-1]
                loss_alpha_temp = masked_mean(alpha_delta.abs(), boundary_seq[:, 1:] * step_mask)
            else:
                loss_temp = loss_global.new_zeros(())
                loss_boundary_temp = loss_global.new_zeros(())
                loss_alpha_temp = loss_global.new_zeros(())
        else:
            loss_temp = loss_global.new_zeros(())
            loss_boundary_temp = loss_global.new_zeros(())
            loss_alpha_temp = loss_global.new_zeros(())

        fused_main = fused_seq[:, 0]
        pair_mask = batch_t["pair_active"] > 0.5
        if compute_pair and bool(torch.any(pair_mask)):
            fused_pair = self.model.fuse_condition(batch_t["pair_cond"][pair_mask], batch_t["pair_geometry"][pair_mask], batch_t["angular"][pair_mask], viseme_vec=batch_t["pair_viseme"][pair_mask])
            pair_cond_seq = torch.stack([fused_main[pair_mask], fused_pair], dim=1)
            pair_cond_seq, _ = self.model.temporalize_condition(pair_cond_seq)
            pair_pred = self._predict(
                batch_t["masked"][pair_mask],
                batch_t["mouth"][pair_mask],
                batch_t["boundary"][pair_mask],
                batch_t["pair_cond"][pair_mask],
                batch_t["pair_viseme"][pair_mask],
                batch_t["pair_geometry"][pair_mask],
                batch_t["pair_geometry_render"][pair_mask],
                batch_t["blend"][pair_mask],
                angular=batch_t["angular"][pair_mask],
                fused_cond=pair_cond_seq[:, 1],
            )
            pred_motion = (pred[pair_mask] - pair_pred).abs()
            target_motion = (batch_t["target"][pair_mask] - batch_t["pair_target"][pair_mask]).abs()
            loss_pair = masked_l1_loss(pred_motion, target_motion, batch_t["mouth"][pair_mask])
        else:
            loss_pair = loss_global.new_zeros(())
        total = (
            self.cfg.lambda_global * loss_global
            + self.cfg.lambda_mouth * loss_mouth
            + self.cfg.lambda_boundary * loss_boundary
            + self.cfg.lambda_edge * loss_edge
            + self.cfg.lambda_bg * loss_bg
            + self.cfg.lambda_temp * loss_temp
            + self.cfg.lambda_boundary_temp * loss_boundary_temp
            + self.cfg.lambda_alpha_temp * loss_alpha_temp
            + self.cfg.lambda_alpha_shape * loss_alpha_shape
            + self.cfg.lambda_seam * loss_seam
            + self.cfg.lambda_pair * pair_scale * loss_pair
            + self.cfg.lambda_mouth_perc * loss_mouth_perc
            + self.cfg.lambda_roi * loss_roi
        )
        return {
            "loss": total,
            "global": loss_global,
            "mouth": loss_mouth,
            "boundary": loss_boundary,
            "edge": loss_edge,
            "bg": loss_bg,
            "temp": loss_temp,
            "boundary_temp": loss_boundary_temp,
            "alpha_temp": loss_alpha_temp,
            "alpha_shape": loss_alpha_shape,
            "seam": loss_seam,
            "pair": loss_pair,
            "mouth_perc": loss_mouth_perc,
            "roi": loss_roi,
            "pred": pred,
        }

    def _run_epoch(self, loader, train: bool, epoch: int) -> Dict[str, float]:
        self.model.train(train)
        self.mouth_perceptual.eval()
        totals = {
            "loss": 0.0,
            "global": 0.0,
            "mouth": 0.0,
            "boundary": 0.0,
            "edge": 0.0,
            "bg": 0.0,
            "temp": 0.0,
            "boundary_temp": 0.0,
            "alpha_temp": 0.0,
            "alpha_shape": 0.0,
            "seam": 0.0,
            "pair": 0.0,
            "mouth_perc": 0.0,
            "roi": 0.0,
        }
        steps = 0
        pbar = tqdm(loader, desc=f"{'train' if train else 'val'} {epoch:03d}", leave=False)
        pair_interval = max(1, int(self.cfg.train_pair_interval))
        for step_idx, batch in enumerate(pbar):
            if train:
                self.optimizer.zero_grad(set_to_none=True)
            batch_t = self._prepare_batch(batch)
            compute_pair = (not train) or (pair_interval <= 1) or (step_idx % pair_interval == 0)
            pair_scale = float(pair_interval) if train and compute_pair and pair_interval > 1 else 1.0
            if train:
                with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                    outputs = self._forward(batch_t, compute_pair=compute_pair, pair_scale=pair_scale)
                self.scaler.scale(outputs["loss"]).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                        outputs = self._forward(batch_t, compute_pair=compute_pair, pair_scale=pair_scale)
            for key in totals:
                totals[key] += float(outputs[key].detach().cpu())
            steps += 1
            pbar.set_postfix(
                {
                    "loss": f"{totals['loss']/steps:.4f}",
                    "mouth": f"{totals['mouth']/steps:.4f}",
                    "temp": f"{totals['temp']/steps:.4f}",
                    "a_tmp": f"{totals['alpha_temp']/steps:.4f}",
                    "seam": f"{totals['seam']/steps:.4f}",
                    "perc": f"{totals['mouth_perc']/steps:.4f}",
                    "roi": f"{totals['roi']/steps:.4f}",
                    "bg": f"{totals['bg']/steps:.4f}",
                }
            )
        return {key: value / max(steps, 1) for key, value in totals.items()}

    def _save_checkpoint(self, tag: str, epoch: int, metrics: Dict[str, float]) -> None:
        ckpt_cfg = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()}
        ckpt_cfg["source_geometry_dim"] = int(self.cfg.geometry_dim)
        ckpt_cfg["geometry_condition_dim"] = int(self.model_geometry_dim)
        payload = {
            "epoch": epoch,
            "metrics": metrics,
            "best_val": float(self.best_val),
            "history_rows": self.history_rows,
            "config": ckpt_cfg,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
        }
        torch.save(payload, self.ckpt_dir / f"{tag}.pth")

    def _write_preview(self, tag: str, loader) -> None:
        if len(loader.dataset) == 0 or int(self.cfg.preview_count) <= 0:
            return
        batch = next(iter(loader))
        batch_t = self._prepare_batch(batch)
        with torch.inference_mode():
            outputs = self._forward(batch_t, compute_pair=False)
        rows = []
        count = min(int(self.cfg.preview_count), batch_t["masked"].shape[0])
        for idx in range(count):
            rows.append(torch.cat([batch_t["masked"][idx].cpu(), outputs["pred"][idx].cpu(), batch_t["target"][idx].cpu()], dim=2))
        save_image(make_grid(rows, nrow=1), self.preview_dir / f"preview_{tag}.png")

    def fit(self) -> Dict[str, object]:
        train_loader = make_loader(self.train_ds, self.cfg.batch_size, True, self.cfg.num_workers, self.cfg.seed, self.cfg.prefetch_factor)
        val_loader = make_loader(self.val_ds, self.cfg.batch_size, False, self.cfg.num_workers, self.cfg.seed + 1, self.cfg.prefetch_factor)
        print(
            f"Runtime device: {get_runtime_device_summary()[0]} | image_size={self.cfg.image_size}, batch_size={self.cfg.batch_size}, epochs={self.cfg.epochs}, condition_kind={self.cfg.condition_kind}, condition_dim={self.cfg.condition_dim}, reference_mode={self.cfg.reference_mode}"
        )
        print(
            f"[train] pairs={len(self.train_ds)} skipped_missing_condition={self.train_ds.skipped_missing_condition} skipped_missing_geometry={self.train_ds.skipped_missing_geometry} | [val] pairs={len(self.val_ds)} skipped_missing_condition={self.val_ds.skipped_missing_condition} skipped_missing_geometry={self.val_ds.skipped_missing_geometry} | [test] pairs={len(self.test_ds)} skipped_missing_condition={self.test_ds.skipped_missing_condition} skipped_missing_geometry={self.test_ds.skipped_missing_geometry}"
        )
        for epoch in range(int(self.start_epoch), int(self.cfg.epochs) + 1):
            train_metrics = self._run_epoch(train_loader, True, epoch)
            val_metrics = self._run_epoch(val_loader, False, epoch)
            row = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_global": train_metrics["global"],
                "train_mouth": train_metrics["mouth"],
                "train_boundary": train_metrics["boundary"],
                "train_edge": train_metrics["edge"],
                "train_bg": train_metrics["bg"],
                "train_temp": train_metrics["temp"],
                "train_boundary_temp": train_metrics["boundary_temp"],
                "train_alpha_temp": train_metrics["alpha_temp"],
                "train_alpha_shape": train_metrics["alpha_shape"],
                "train_seam": train_metrics["seam"],
                "train_pair": train_metrics["pair"],
                "train_mouth_perc": train_metrics["mouth_perc"],
                "train_roi": train_metrics["roi"],
                "val_loss": val_metrics["loss"],
                "val_global": val_metrics["global"],
                "val_mouth": val_metrics["mouth"],
                "val_boundary": val_metrics["boundary"],
                "val_edge": val_metrics["edge"],
                "val_bg": val_metrics["bg"],
                "val_temp": val_metrics["temp"],
                "val_boundary_temp": val_metrics["boundary_temp"],
                "val_alpha_temp": val_metrics["alpha_temp"],
                "val_alpha_shape": val_metrics["alpha_shape"],
                "val_seam": val_metrics["seam"],
                "val_pair": val_metrics["pair"],
                "val_mouth_perc": val_metrics["mouth_perc"],
                "val_roi": val_metrics["roi"],
            }
            self.history_rows.append(row)
            with self.history_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
                writer.writerows(self.history_rows)
            print(
                f"Epoch {epoch:03d} | train_loss={train_metrics['loss']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_mouth={val_metrics['mouth']:.4f} "
                f"val_boundary={val_metrics['boundary']:.4f} val_bg={val_metrics['bg']:.4f} "
                f"val_temp={val_metrics['temp']:.4f} val_seam={val_metrics['seam']:.4f} "
                f"val_pair={val_metrics['pair']:.4f}"
            )
            if val_metrics["loss"] < self.best_val:
                self.best_val = float(val_metrics["loss"])
                is_best = True
            else:
                is_best = False
            self._save_checkpoint(f"checkpoint_epoch_{epoch:03d}", epoch, row)
            self._write_preview(f"epoch_{epoch:03d}", val_loader)
            if is_best:
                self._save_checkpoint("checkpoint_best", epoch, row)
                self._write_preview("best", val_loader)
        return {"best_val_loss": self.best_val, "history_path": str(self.history_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a masked-face conditioned full-face generator using viseme embeddings or logits.")
    parser.add_argument("--masked-root", type=Path, default=Config.masked_root)
    parser.add_argument("--clean-root", type=Path, default=Config.clean_root)
    parser.add_argument("--geometry-root", type=Path, default=Config.geometry_root)
    parser.add_argument("--pose-root", type=Path, default=Config.pose_root)
    parser.add_argument("--masked-subdir", type=str, default=Config.masked_subdir)
    parser.add_argument("--clean-subdir", type=str, default=Config.clean_subdir)
    parser.add_argument("--teacher-embed-path", type=Path, default=Config.teacher_embed_path)
    parser.add_argument("--teacher-label-path", type=Path, default=Config.teacher_label_path)
    parser.add_argument("--split-path", type=Path, default=Config.split_path)
    parser.add_argument("--ckpt-dir", type=Path, default=Config.ckpt_dir)
    parser.add_argument("--preview-dir", type=Path, default=Config.preview_dir)
    parser.add_argument("--condition-kind", type=str, choices=["embed", "logits"], default=Config.condition_kind)
    parser.add_argument("--condition-dim", type=int, default=Config.condition_dim)
    parser.add_argument("--num-viseme-classes", type=int, default=Config.num_viseme_classes)
    parser.add_argument("--geometry-dim", type=int, default=Config.geometry_dim)
    parser.add_argument("--angular-dim", type=int, default=Config.angular_dim)
    parser.add_argument("--angular-source", type=str, choices=["auto", "pose", "mask"], default=Config.angular_source)
    parser.add_argument("--disable-view-geometry", action="store_true")
    parser.add_argument("--viseme-dim", type=int, default=Config.viseme_dim)
    parser.add_argument("--use-viseme-condition", action="store_true")
    parser.add_argument("--geometry-channels", type=int, default=Config.geometry_channels)
    parser.add_argument("--geometry-render-channels", type=int, default=Config.geometry_render_channels)
    parser.add_argument("--image-size", type=int, default=Config.image_size)
    parser.add_argument("--cond-channels", type=int, default=Config.cond_channels)
    parser.add_argument("--base-channels", type=int, default=Config.base_channels)
    parser.add_argument("--skip-mouth-scale", type=float, default=Config.skip_mouth_scale)
    parser.add_argument("--boundary-radius", type=int, default=Config.boundary_radius)
    parser.add_argument("--use-absolute-compositor", action="store_true")
    parser.add_argument("--use-roi-refiner", action="store_true")
    parser.add_argument("--roi-refine-size", type=int, default=Config.roi_refine_size)
    parser.add_argument("--roi-margin", type=int, default=Config.roi_margin)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--weight-decay", type=float, default=Config.weight_decay)
    parser.add_argument("--num-workers", type=int, default=Config.num_workers)
    parser.add_argument("--prefetch-factor", type=int, default=Config.prefetch_factor)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--max-train-samples", type=int, default=Config.max_train_samples)
    parser.add_argument("--max-val-samples", type=int, default=Config.max_val_samples)
    parser.add_argument("--max-test-samples", type=int, default=Config.max_test_samples)
    parser.add_argument("--reference-mode", type=str, choices=["first", "center", "random_any", "random_other"], default=Config.reference_mode)
    parser.add_argument("--fixed-reference", action="store_true", default=Config.fixed_reference)
    parser.add_argument("--no-fixed-reference", action="store_false", dest="fixed_reference")
    parser.add_argument("--lambda-global", type=float, default=Config.lambda_global)
    parser.add_argument("--lambda-mouth", type=float, default=Config.lambda_mouth)
    parser.add_argument("--lambda-boundary", type=float, default=Config.lambda_boundary)
    parser.add_argument("--lambda-edge", type=float, default=Config.lambda_edge)
    parser.add_argument("--lambda-bg", type=float, default=Config.lambda_bg)
    parser.add_argument("--lambda-temp", type=float, default=Config.lambda_temp)
    parser.add_argument("--lambda-boundary-temp", type=float, default=Config.lambda_boundary_temp)
    parser.add_argument("--lambda-alpha-temp", type=float, default=Config.lambda_alpha_temp)
    parser.add_argument("--lambda-alpha-shape", type=float, default=Config.lambda_alpha_shape)
    parser.add_argument("--lambda-seam", type=float, default=Config.lambda_seam)
    parser.add_argument("--lambda-pair", type=float, default=Config.lambda_pair)
    parser.add_argument("--lambda-mouth-perc", type=float, default=Config.lambda_mouth_perc)
    parser.add_argument("--lambda-roi", type=float, default=Config.lambda_roi)
    parser.add_argument("--train-pair-interval", type=int, default=Config.train_pair_interval)
    parser.add_argument("--pair-sample-rate", type=float, default=Config.pair_sample_rate)
    parser.add_argument("--val-pair-sample-rate", type=float, default=Config.val_pair_sample_rate)
    parser.add_argument("--temporal-layers", type=int, default=Config.temporal_layers)
    parser.add_argument("--temporal-chunk-len", type=int, default=Config.temporal_chunk_len)
    parser.add_argument("--mouth-perc-crop-size", type=int, default=Config.mouth_perc_crop_size)
    parser.add_argument("--mouth-perc-margin", type=int, default=Config.mouth_perc_margin)
    parser.add_argument("--blend-expand-radius", type=int, default=Config.blend_expand_radius)
    parser.add_argument("--blend-feather-radius", type=int, default=Config.blend_feather_radius)
    parser.add_argument("--roi-context-radius", type=int, default=Config.roi_context_radius)
    parser.add_argument("--roi-blend-feather-radius", type=int, default=Config.roi_blend_feather_radius)
    parser.add_argument("--seam-width", type=int, default=Config.seam_width)
    parser.add_argument("--disable-temporal", action="store_true")
    parser.add_argument("--preview-count", type=int, default=Config.preview_count)
    parser.add_argument("--resume-from", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        masked_root=args.masked_root,
        clean_root=args.clean_root,
        geometry_root=args.geometry_root,
        pose_root=args.pose_root,
        masked_subdir=args.masked_subdir,
        clean_subdir=args.clean_subdir,
        teacher_embed_path=args.teacher_embed_path,
        teacher_label_path=args.teacher_label_path,
        split_path=args.split_path,
        ckpt_dir=args.ckpt_dir,
        preview_dir=args.preview_dir,
        condition_kind=args.condition_kind,
        condition_dim=args.condition_dim if args.condition_kind == "embed" else args.num_viseme_classes,
        num_viseme_classes=args.num_viseme_classes,
        geometry_dim=args.geometry_dim,
        angular_dim=args.angular_dim,
        angular_source=args.angular_source,
        use_view_geometry=not args.disable_view_geometry,
        viseme_dim=args.viseme_dim,
        use_viseme_condition=args.use_viseme_condition,
        geometry_channels=args.geometry_channels,
        geometry_render_channels=args.geometry_render_channels,
        image_size=args.image_size,
        cond_channels=args.cond_channels,
        base_channels=args.base_channels,
        skip_mouth_scale=args.skip_mouth_scale,
        boundary_radius=args.boundary_radius,
        use_absolute_compositor=args.use_absolute_compositor,
        use_roi_refiner=args.use_roi_refiner,
        roi_refine_size=args.roi_refine_size,
        roi_margin=args.roi_margin,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        reference_mode=args.reference_mode,
        fixed_reference=args.fixed_reference,
        lambda_global=args.lambda_global,
        lambda_mouth=args.lambda_mouth,
        lambda_boundary=args.lambda_boundary,
        lambda_edge=args.lambda_edge,
        lambda_bg=args.lambda_bg,
        lambda_temp=args.lambda_temp,
        lambda_boundary_temp=args.lambda_boundary_temp,
        lambda_alpha_temp=args.lambda_alpha_temp,
        lambda_alpha_shape=args.lambda_alpha_shape,
        lambda_seam=args.lambda_seam,
        lambda_pair=args.lambda_pair,
        lambda_mouth_perc=args.lambda_mouth_perc,
        lambda_roi=args.lambda_roi,
        train_pair_interval=args.train_pair_interval,
        pair_sample_rate=args.pair_sample_rate,
        val_pair_sample_rate=args.val_pair_sample_rate,
        temporal_enabled=not args.disable_temporal,
        temporal_layers=args.temporal_layers,
        temporal_chunk_len=args.temporal_chunk_len,
        mouth_perc_crop_size=args.mouth_perc_crop_size,
        mouth_perc_margin=args.mouth_perc_margin,
        blend_expand_radius=args.blend_expand_radius,
        blend_feather_radius=args.blend_feather_radius,
        roi_context_radius=args.roi_context_radius,
        roi_blend_feather_radius=args.roi_blend_feather_radius,
        seam_width=args.seam_width,
        preview_count=args.preview_count,
        resume_from=args.resume_from,
    )
    seed_everything(cfg.seed)
    split = json.loads(cfg.split_path.read_text(encoding="utf-8"))
    train_ds = MaskedFaceConditionDataset(cfg, "train", split)
    val_ds = MaskedFaceConditionDataset(cfg, "val", split)
    test_ds = MaskedFaceConditionDataset(cfg, "test", split)
    result = Trainer(cfg, train_ds, val_ds, test_ds).fit()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
