import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, read_image
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.Mapping_network import LipAE
from multimodal_embedding.geometry_roi_models import GeometryRefToLatent
from multimodal_embedding.roi_av_utils import (
    build_landmark_map,
    build_pose_map,
    build_roi_map,
    clip_membership,
    get_runtime_device_summary,
    letterbox_tensor,
    load_or_create_clip_split,
    make_loader,
    resolve_num_workers,
    seed_everything,
)


def cosine_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    return 1.0 - (x * y).sum(dim=-1).mean()


def masked_mean(value: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if mask.shape != value.shape:
        mask = mask.expand_as(value)
    return (value * mask).sum() / mask.sum().clamp_min(eps)


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean((pred - target).abs(), mask)


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean((pred - target).pow(2), mask)


def masked_cosine_distance(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    per_step = 1.0 - (x * y).sum(dim=-1)
    return masked_mean(per_step, mask)


def edge_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_dx = pred[..., :, :, 1:] - pred[..., :, :, :-1]
    pred_dy = pred[..., :, 1:, :] - pred[..., :, :-1, :]
    target_dx = target[..., :, :, 1:] - target[..., :, :, :-1]
    target_dy = target[..., :, 1:, :] - target[..., :, :-1, :]
    loss_x = masked_l1_loss(pred_dx, target_dx, mask)
    loss_y = masked_l1_loss(pred_dy, target_dy, mask)
    return 0.5 * (loss_x + loss_y)


def temporal_delta_loss(pred: torch.Tensor, target: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
    pred_delta = pred[:, 1:] - pred[:, :-1]
    target_delta = target[:, 1:] - target[:, :-1]
    return masked_l1_loss(pred_delta, target_delta, pair_mask)


@dataclass
class Config:
    root_dir: Path = PROJECT_ROOT
    roi_root: Path = PROJECT_ROOT / "data/processed/Image"
    landmark_root: Path = PROJECT_ROOT / "data/processed/landmarks_final_fix"
    pose_root: Path = PROJECT_ROOT / "data/processed/pose"
    split_path: Path = PROJECT_ROOT / "data/splits/roi_av_clip_split_v1.json"
    roi_ae_checkpoint: Path = PROJECT_ROOT / "checkpoints/roi_rgb_ae_v1/checkpoint_best.pth"
    ckpt_dir: Path = PROJECT_ROOT / "checkpoints/landmark_ref_to_rgb_roi_v1"
    preview_dir: Path = PROJECT_ROOT / "outputs/landmark_ref_to_rgb_roi_v1"
    resume_checkpoint: Optional[Path] = None
    latent_dim: int = 768
    geometry_dim: int = 81
    pose_dim: int = 6
    image_size: int = 96
    hidden_dim: int = 1024
    dropout: float = 0.1
    batch_size: int = 128
    sequence_length: int = 5
    sequence_stride: int = 1
    num_workers: int = -1
    prefetch_factor: int = 4
    fit_fuser_epochs: int = 60
    joint_decoder_epochs: int = 20
    lr_fuser: float = 1e-4
    lr_decoder: float = 5e-5
    weight_decay: float = 0.01
    seed: int = 42
    val_ratio: float = 0.1
    test_ratio: float = 0.15
    overwrite_split: bool = False
    max_train_samples: int = 0
    max_val_samples: int = 0
    max_test_samples: int = 0
    lambda_rgb_l1: float = 1.0
    lambda_rgb_mse: float = 0.05
    lambda_edge: float = 0.15
    lambda_temporal: float = 0.2
    lambda_latent: float = 0.5
    lambda_anchor: float = 0.5
    preview_count: int = 8
    save_every: int = 10
    random_ref_train: bool = True
    channels_last: bool = True


class LandmarkRefToRoiDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        cfg: Config,
        split_name: str,
        split: Dict[str, object],
        geometry_mean: Optional[np.ndarray] = None,
        geometry_std: Optional[np.ndarray] = None,
        pose_mean: Optional[np.ndarray] = None,
        pose_std: Optional[np.ndarray] = None,
    ):
        self.cfg = cfg
        self.split_name = split_name
        self.clip_set = clip_membership(split, split_name)
        self.roi_map = build_roi_map(cfg.roi_root)
        self.landmark_map = build_landmark_map(cfg.landmark_root)
        self.pose_map = build_pose_map(cfg.pose_root) if cfg.pose_dim > 0 and cfg.pose_root.exists() else {}
        self.roi_by_video: Dict[str, List[Path]] = defaultdict(list)
        for (video_id, frame_idx), roi_path in self.roi_map.items():
            if video_id in self.clip_set:
                self.roi_by_video[video_id].append((frame_idx, roi_path))
        for video_id in list(self.roi_by_video.keys()):
            self.roi_by_video[video_id] = [path for _, path in sorted(self.roi_by_video[video_id], key=lambda x: x[0])]

        matched_by_video: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for (video_id, frame_idx), landmark_path in self.landmark_map.items():
            if video_id not in self.clip_set:
                continue
            roi_path = self.roi_map.get((video_id, frame_idx))
            pose_path = self.pose_map.get((video_id, frame_idx)) if self.cfg.pose_dim > 0 else None
            ref_candidates = self.roi_by_video.get(video_id)
            if roi_path is None or not ref_candidates:
                continue
            if self.cfg.pose_dim > 0 and pose_path is None:
                continue
            geometry = np.load(landmark_path).astype(np.float32)
            if geometry.shape[0] != cfg.geometry_dim:
                continue
            pose = np.zeros((self.cfg.pose_dim,), dtype=np.float32)
            if self.cfg.pose_dim > 0:
                pose = np.load(pose_path).astype(np.float32).reshape(-1)
                if pose.shape[0] != self.cfg.pose_dim:
                    continue
            matched_by_video[video_id].append(
                {
                    "frame_idx": int(frame_idx),
                    "roi_path": roi_path,
                    "geometry": geometry,
                    "pose": pose,
                }
            )

        items: List[Dict[str, object]] = []
        for video_id, entries in matched_by_video.items():
            ref_candidates = self.roi_by_video.get(video_id)
            if not ref_candidates:
                continue
            entries = sorted(entries, key=lambda x: int(x["frame_idx"]))
            runs: List[List[Dict[str, object]]] = []
            current_run: List[Dict[str, object]] = []
            prev_idx: Optional[int] = None
            for entry in entries:
                frame_idx = int(entry["frame_idx"])
                if prev_idx is None or frame_idx == prev_idx + 1:
                    current_run.append(entry)
                else:
                    runs.append(current_run)
                    current_run = [entry]
                prev_idx = frame_idx
            if current_run:
                runs.append(current_run)

            for run in runs:
                if not run:
                    continue
                if len(run) >= cfg.sequence_length:
                    max_start = len(run) - cfg.sequence_length
                    for start in range(0, max_start + 1, max(cfg.sequence_stride, 1)):
                        window = run[start : start + cfg.sequence_length]
                        items.append(
                            {
                                "video_id": video_id,
                                "frame_indices": [int(x["frame_idx"]) for x in window],
                                "roi_paths": [x["roi_path"] for x in window],
                                "ref_candidates": ref_candidates,
                                "geometry_seq": np.stack([np.asarray(x["geometry"], dtype=np.float32) for x in window], axis=0),
                                "pose_seq": np.stack([np.asarray(x["pose"], dtype=np.float32) for x in window], axis=0),
                                "valid_mask": np.ones(cfg.sequence_length, dtype=np.float32),
                            }
                        )
                else:
                    pad_count = cfg.sequence_length - len(run)
                    padded = list(run) + [run[-1]] * pad_count
                    valid_mask = np.zeros(cfg.sequence_length, dtype=np.float32)
                    valid_mask[: len(run)] = 1.0
                    items.append(
                        {
                            "video_id": video_id,
                            "frame_indices": [int(x["frame_idx"]) for x in padded],
                            "roi_paths": [x["roi_path"] for x in padded],
                            "ref_candidates": ref_candidates,
                            "geometry_seq": np.stack([np.asarray(x["geometry"], dtype=np.float32) for x in padded], axis=0),
                            "pose_seq": np.stack([np.asarray(x["pose"], dtype=np.float32) for x in padded], axis=0),
                            "valid_mask": valid_mask,
                        }
                    )

        max_samples = {
            "train": cfg.max_train_samples,
            "val": cfg.max_val_samples,
            "test": cfg.max_test_samples,
        }[split_name]
        if max_samples > 0 and len(items) > max_samples:
            rng = np.random.default_rng(cfg.seed + {"train": 0, "val": 1, "test": 2}[split_name])
            idx = np.sort(rng.choice(len(items), size=max_samples, replace=False))
            items = [items[int(i)] for i in idx]

        if not items:
            raise RuntimeError(f"No landmark/ROI samples matched for split={split_name}.")

        self.items = items
        raw_geom = np.concatenate([item["geometry_seq"] for item in self.items], axis=0).astype(np.float32)
        if geometry_mean is None or geometry_std is None:
            geometry_mean = raw_geom.mean(axis=0)
            geometry_std = raw_geom.std(axis=0)
            geometry_std = np.where(geometry_std < 1e-6, 1.0, geometry_std)
        self.geometry_mean = geometry_mean.astype(np.float32)
        self.geometry_std = geometry_std.astype(np.float32)
        raw_pose = np.concatenate([item["pose_seq"] for item in self.items], axis=0).astype(np.float32) if self.cfg.pose_dim > 0 else np.zeros((1, 0), dtype=np.float32)
        if self.cfg.pose_dim > 0:
            if pose_mean is None or pose_std is None:
                pose_mean = raw_pose.mean(axis=0)
                pose_std = raw_pose.std(axis=0)
                pose_std = np.where(pose_std < 1e-6, 1.0, pose_std)
            self.pose_mean = pose_mean.astype(np.float32)
            self.pose_std = pose_std.astype(np.float32)
        else:
            self.pose_mean = np.zeros((0,), dtype=np.float32)
            self.pose_std = np.ones((0,), dtype=np.float32)
        print(
            f"[{split_name}] Matched sequences: {len(self.items)} | videos: {len(self.roi_by_video)} | "
            f"sequence_length={self.cfg.sequence_length}"
        )

    def __len__(self) -> int:
        return len(self.items)

    def _load_image(self, path: Path) -> torch.Tensor:
        image = read_image(str(path), mode=ImageReadMode.RGB)
        return letterbox_tensor(image, self.cfg.image_size, pad_value=0)

    def _choose_reference(self, item: Dict[str, object]) -> Path:
        candidates: List[Path] = item["ref_candidates"]  # type: ignore[assignment]
        if self.split_name == "train" and self.cfg.random_ref_train and len(candidates) > 1:
            return random.choice(candidates)
        return candidates[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.items[idx]
        target = torch.stack([self._load_image(path) for path in item["roi_paths"]], dim=0)
        reference = self._load_image(self._choose_reference(item))
        geometry_raw = np.asarray(item["geometry_seq"], dtype=np.float32)
        geometry_norm = (geometry_raw - self.geometry_mean) / self.geometry_std
        pose_raw = np.asarray(item["pose_seq"], dtype=np.float32)
        pose_norm = (pose_raw - self.pose_mean) / self.pose_std if self.cfg.pose_dim > 0 else pose_raw
        return {
            "target_image": target,
            "reference_image": reference,
            "geometry": torch.from_numpy(geometry_norm),
            "geometry_raw": torch.from_numpy(geometry_raw),
            "pose": torch.from_numpy(pose_norm.astype(np.float32)),
            "pose_raw": torch.from_numpy(pose_raw.astype(np.float32)),
            "valid_mask": torch.from_numpy(np.asarray(item["valid_mask"], dtype=np.float32)),
        }


class LandmarkRefToRoiTrainer:
    def __init__(self, cfg: Config, train_ds: LandmarkRefToRoiDataset, val_ds: LandmarkRefToRoiDataset, test_ds: LandmarkRefToRoiDataset):
        self.cfg = cfg
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_channels_last = self.device.type == "cuda" and cfg.channels_last

        self.vis_model = LipAE(cfg.latent_dim, output_size=cfg.image_size).to(self.device)
        if self.use_channels_last:
            self.vis_model = self.vis_model.to(memory_format=torch.channels_last)
        self.fuser = GeometryRefToLatent(
            geometry_dim=cfg.geometry_dim,
            pose_dim=cfg.pose_dim,
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
        ).to(self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")

        self.ckpt_dir = cfg.ckpt_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir = cfg.preview_dir
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.ckpt_dir / "train_history.csv"
        self.config_path = self.ckpt_dir / "config.json"

        self._load_visual_autoencoder()
        self._load_resume_checkpoint()
        self._save_config()

    def _save_config(self) -> None:
        payload = asdict(self.cfg)
        payload["geometry_mean"] = self.train_ds.geometry_mean.tolist()
        payload["geometry_std"] = self.train_ds.geometry_std.tolist()
        payload["pose_mean"] = self.train_ds.pose_mean.tolist()
        payload["pose_std"] = self.train_ds.pose_std.tolist()
        serializable = {k: str(v) if isinstance(v, Path) else v for k, v in payload.items()}
        self.config_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def _load_visual_autoencoder(self) -> None:
        if not self.cfg.roi_ae_checkpoint.exists():
            raise FileNotFoundError(f"ROI AE checkpoint not found: {self.cfg.roi_ae_checkpoint}")
        ckpt = torch.load(self.cfg.roi_ae_checkpoint, map_location=self.device, weights_only=False)
        ckpt_config = ckpt.get("config", {})
        ckpt_image_size = int(ckpt_config.get("image_size", self.cfg.image_size))
        if ckpt_image_size != self.cfg.image_size:
            raise ValueError(
                f"ROI AE checkpoint image_size={ckpt_image_size} does not match training image_size={self.cfg.image_size}. "
                "Train or pass a matching ROI AE checkpoint."
            )
        vis_state = ckpt.get("vis") or ckpt.get("model") or ckpt.get("state_dict")
        if vis_state is None:
            raise KeyError(f"Unexpected ROI AE checkpoint keys: {sorted(ckpt.keys())}")
        self.vis_model.load_state_dict(vis_state)

    def _load_resume_checkpoint(self) -> None:
        if self.cfg.resume_checkpoint is None:
            return
        if not self.cfg.resume_checkpoint.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {self.cfg.resume_checkpoint}")
        ckpt = torch.load(self.cfg.resume_checkpoint, map_location=self.device, weights_only=False)
        vis_state = ckpt.get("vis")
        fuser_state = ckpt.get("fuser")
        if vis_state is None or fuser_state is None:
            raise KeyError(f"Resume checkpoint must contain 'vis' and 'fuser': {sorted(ckpt.keys())}")
        self.vis_model.load_state_dict(vis_state)
        self.fuser.load_state_dict(fuser_state)
        print(f"Resumed ROI renderer from {self.cfg.resume_checkpoint}")

    def _set_stage(self, stage_name: str) -> torch.optim.Optimizer:
        for param in self.vis_model.encoder.parameters():
            param.requires_grad = False
        for param in self.vis_model.decoder.parameters():
            param.requires_grad = False
        for param in self.fuser.parameters():
            param.requires_grad = True

        params = [{"params": self.fuser.parameters(), "lr": self.cfg.lr_fuser}]
        if stage_name == "joint_decoder":
            for param in self.vis_model.decoder.parameters():
                param.requires_grad = True
            params.append({"params": self.vis_model.decoder.parameters(), "lr": self.cfg.lr_decoder})
        elif stage_name != "fit_fuser":
            raise ValueError(f"Unknown stage: {stage_name}")

        return torch.optim.AdamW(params, weight_decay=self.cfg.weight_decay)

    def _encode_image(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return self.vis_model.encoder(x)

    def _compute_losses(self, batch: Dict[str, torch.Tensor], stage_name: str) -> Dict[str, torch.Tensor]:
        target = batch["target_image"].to(self.device, non_blocking=True)
        reference = batch["reference_image"].to(self.device, non_blocking=True)
        geometry = batch["geometry"].to(self.device, non_blocking=True)
        pose = batch["pose"].to(self.device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(self.device, non_blocking=True)
        batch_size, seq_len, channels, height, width = target.shape
        target_flat = target.reshape(batch_size * seq_len, channels, height, width)
        geometry_flat = geometry.reshape(batch_size * seq_len, geometry.shape[-1])
        pose_flat = pose.reshape(batch_size * seq_len, pose.shape[-1])
        frame_mask = valid_mask[:, :, None, None, None]
        frame_mask_flat = valid_mask.reshape(batch_size * seq_len)
        if self.use_channels_last:
            target_flat = target_flat.contiguous(memory_format=torch.channels_last)
            reference = reference.contiguous(memory_format=torch.channels_last)

        with torch.no_grad():
            z_ref = self._encode_image(reference)
            z_target = self._encode_image(target_flat)

        z_ref_rep = z_ref[:, None, :].expand(-1, seq_len, -1).reshape(batch_size * seq_len, -1)
        z_pred, _ = self.fuser(z_ref_rep, geometry_flat, pose_flat)
        recon = self.vis_model.decoder(z_pred).reshape(batch_size, seq_len, channels, height, width)
        z_target_seq = z_target.reshape(batch_size * seq_len, -1)

        loss_rgb_l1 = masked_l1_loss(recon, target, frame_mask)
        loss_rgb_mse = masked_mse_loss(recon, target, frame_mask)
        loss_edge = edge_loss(recon, target, frame_mask)
        loss_latent = masked_cosine_distance(z_pred, z_target_seq.detach(), frame_mask_flat)
        pair_mask = (valid_mask[:, 1:] * valid_mask[:, :-1])[:, :, None, None, None]
        loss_temporal = torch.tensor(0.0, device=self.device)
        if seq_len > 1 and pair_mask.sum() > 0:
            loss_temporal = temporal_delta_loss(recon, target, pair_mask)

        total = (
            self.cfg.lambda_rgb_l1 * loss_rgb_l1
            + self.cfg.lambda_rgb_mse * loss_rgb_mse
            + self.cfg.lambda_edge * loss_edge
            + self.cfg.lambda_temporal * loss_temporal
            + self.cfg.lambda_latent * loss_latent
        )

        loss_anchor = torch.tensor(0.0, device=self.device)
        if stage_name == "joint_decoder":
            recon_anchor = self.vis_model.decoder(z_target_seq.detach()).reshape(batch_size, seq_len, channels, height, width)
            loss_anchor = masked_l1_loss(recon_anchor, target, frame_mask)
            total = total + self.cfg.lambda_anchor * loss_anchor

        return {
            "loss": total,
            "rgb_l1": loss_rgb_l1,
            "rgb_mse": loss_rgb_mse,
            "edge": loss_edge,
            "temporal": loss_temporal,
            "latent": loss_latent,
            "anchor": loss_anchor,
        }

    def _run_epoch(self, loader, optimizer, stage_name: str, train: bool, epoch: int) -> Dict[str, float]:
        self.vis_model.encoder.eval()
        self.vis_model.decoder.train(train and stage_name == "joint_decoder")
        self.fuser.train(train)
        totals = {"loss": 0.0, "rgb_l1": 0.0, "rgb_mse": 0.0, "edge": 0.0, "temporal": 0.0, "latent": 0.0, "anchor": 0.0}
        steps = 0

        pbar = tqdm(loader, desc=f"{stage_name} {'train' if train else 'val'} {epoch:03d}", leave=False)
        for batch in pbar:
            if train:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                    losses = self._compute_losses(batch, stage_name)
                self.scaler.scale(losses["loss"]).backward()
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                        losses = self._compute_losses(batch, stage_name)

            for key in totals:
                totals[key] += float(losses[key].detach().cpu())
            steps += 1
            pbar.set_postfix(
                {
                    "loss": f"{totals['loss'] / steps:.4f}",
                    "rgb_l1": f"{totals['rgb_l1'] / steps:.4f}",
                    "temp": f"{totals['temporal'] / steps:.4f}",
                }
            )

        return {key: value / max(steps, 1) for key, value in totals.items()}

    def _save_checkpoint(self, tag: str, global_epoch: int, stage_name: str, metrics: Dict[str, float]) -> Path:
        payload = {
            "global_epoch": global_epoch,
            "stage": stage_name,
            "metrics": metrics,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()},
            "vis": self.vis_model.state_dict(),
            "fuser": self.fuser.state_dict(),
            "geometry_mean": self.train_ds.geometry_mean.astype(np.float32),
            "geometry_std": self.train_ds.geometry_std.astype(np.float32),
            "pose_mean": self.train_ds.pose_mean.astype(np.float32),
            "pose_std": self.train_ds.pose_std.astype(np.float32),
        }
        path = self.ckpt_dir / f"{tag}.pth"
        torch.save(payload, path)
        return path

    def _append_history(self, global_epoch: int, stage_name: str, train_metrics: Dict[str, float], val_metrics: Dict[str, float]) -> None:
        fieldnames = [
            "global_epoch",
            "stage",
            "train_loss",
            "train_rgb_l1",
            "train_rgb_mse",
            "train_edge",
            "train_temporal",
            "train_latent",
            "train_anchor",
            "val_loss",
            "val_rgb_l1",
            "val_rgb_mse",
            "val_edge",
            "val_temporal",
            "val_latent",
            "val_anchor",
        ]
        exists = self.history_path.exists()
        with self.history_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerow(
                {
                    "global_epoch": global_epoch,
                    "stage": stage_name,
                    "train_loss": train_metrics["loss"],
                    "train_rgb_l1": train_metrics["rgb_l1"],
                    "train_rgb_mse": train_metrics["rgb_mse"],
                    "train_edge": train_metrics["edge"],
                    "train_temporal": train_metrics["temporal"],
                    "train_latent": train_metrics["latent"],
                    "train_anchor": train_metrics["anchor"],
                    "val_loss": val_metrics["loss"],
                    "val_rgb_l1": val_metrics["rgb_l1"],
                    "val_rgb_mse": val_metrics["rgb_mse"],
                    "val_edge": val_metrics["edge"],
                    "val_temporal": val_metrics["temporal"],
                    "val_latent": val_metrics["latent"],
                    "val_anchor": val_metrics["anchor"],
                }
            )

    def _save_preview(self, dataset: LandmarkRefToRoiDataset, out_path: Path) -> None:
        count = min(self.cfg.preview_count, len(dataset))
        items = [dataset[i] for i in range(count)]
        target = torch.stack([it["target_image"] for it in items], dim=0).to(self.device)
        reference = torch.stack([it["reference_image"] for it in items], dim=0).to(self.device)
        geometry = torch.stack([it["geometry"] for it in items], dim=0).to(self.device)
        pose = torch.stack([it["pose"] for it in items], dim=0).to(self.device)
        batch_size, seq_len, channels, height, width = target.shape
        target_flat = target.reshape(batch_size * seq_len, channels, height, width)
        if self.use_channels_last:
            target_flat = target_flat.contiguous(memory_format=torch.channels_last)
            reference = reference.contiguous(memory_format=torch.channels_last)

        self.vis_model.eval()
        self.fuser.eval()
        with torch.inference_mode():
            z_ref = self._encode_image(reference)
            z_ref_rep = z_ref[:, None, :].expand(-1, seq_len, -1).reshape(batch_size * seq_len, -1)
            z_pred, _ = self.fuser(
                z_ref_rep,
                geometry.reshape(batch_size * seq_len, -1),
                pose.reshape(batch_size * seq_len, -1),
            )
            recon = self.vis_model.decoder(z_pred).reshape(batch_size, seq_len, channels, height, width)

        taps = sorted(set([0, seq_len // 2, seq_len - 1]))
        preview_tiles = [reference.cpu()]
        for tap in taps:
            preview_tiles.append(target[:, tap].cpu())
            preview_tiles.append(recon[:, tap].cpu())
        grid = make_grid(torch.cat(preview_tiles, dim=0), nrow=count, padding=2)
        save_image(grid, out_path)

    def _evaluate_test(self, best_path: Path) -> Dict[str, float]:
        ckpt = torch.load(best_path, map_location=self.device, weights_only=False)
        self.vis_model.load_state_dict(ckpt["vis"])
        self.fuser.load_state_dict(ckpt["fuser"])
        test_loader = make_loader(self.test_ds, self.cfg.batch_size, False, self.cfg.num_workers, self.cfg.seed + 9, self.cfg.prefetch_factor)
        return self._run_epoch(test_loader, optimizer=None, stage_name="joint_decoder", train=False, epoch=0)

    def train(self) -> None:
        stage_plan = [
            ("fit_fuser", self.cfg.fit_fuser_epochs),
            ("joint_decoder", self.cfg.joint_decoder_epochs),
        ]
        global_epoch = 0
        best_val = float("inf")
        best_path: Optional[Path] = None

        for stage_name, epochs in stage_plan:
            if epochs <= 0:
                continue
            optimizer = self._set_stage(stage_name)
            train_loader = make_loader(self.train_ds, self.cfg.batch_size, True, self.cfg.num_workers, self.cfg.seed + global_epoch, self.cfg.prefetch_factor)
            val_loader = make_loader(self.val_ds, self.cfg.batch_size, False, self.cfg.num_workers, self.cfg.seed + global_epoch + 1, self.cfg.prefetch_factor)

            for local_epoch in range(1, epochs + 1):
                global_epoch += 1
                train_metrics = self._run_epoch(train_loader, optimizer, stage_name, True, local_epoch)
                val_metrics = self._run_epoch(val_loader, optimizer, stage_name, False, local_epoch)
                self._append_history(global_epoch, stage_name, train_metrics, val_metrics)
                print(
                    f"Epoch {global_epoch:03d} [{stage_name}] | train_loss={train_metrics['loss']:.4f} "
                    f"val_loss={val_metrics['loss']:.4f} val_rgb_l1={val_metrics['rgb_l1']:.4f} "
                    f"val_edge={val_metrics['edge']:.4f} val_temp={val_metrics['temporal']:.4f} "
                    f"val_latent={val_metrics['latent']:.4f}"
                )

                if val_metrics["loss"] < best_val:
                    best_val = val_metrics["loss"]
                    best_path = self._save_checkpoint("checkpoint_best", global_epoch, stage_name, val_metrics)
                    self._save_preview(self.val_ds, self.preview_dir / "val_preview_best.png")

                if local_epoch % self.cfg.save_every == 0 or local_epoch == epochs:
                    self._save_checkpoint(f"{stage_name}_e{local_epoch:03d}_g{global_epoch:03d}", global_epoch, stage_name, val_metrics)
                    self._save_preview(self.val_ds, self.preview_dir / f"val_preview_{stage_name}_e{local_epoch:03d}.png")

        if best_path is None:
            raise RuntimeError("Best checkpoint was not saved.")

        test_metrics = self._evaluate_test(best_path)
        (self.preview_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        self._save_preview(self.test_ds, self.preview_dir / "test_preview_best.png")
        print(
            f"Test | loss={test_metrics['loss']:.4f} rgb_l1={test_metrics['rgb_l1']:.4f} "
            f"rgb_mse={test_metrics['rgb_mse']:.4f} edge={test_metrics['edge']:.4f} "
            f"temp={test_metrics['temporal']:.4f} latent={test_metrics['latent']:.4f}"
        )


def print_runtime_config(cfg: Config) -> None:
    device_name, vram_gb = get_runtime_device_summary()
    resolved_workers = resolve_num_workers(cfg.num_workers)
    if vram_gb is None:
        print(f"Runtime device: {device_name}")
    else:
        print(f"Runtime device: {device_name} | VRAM={vram_gb:.1f} GB")
    print(
        f"batch_size={cfg.batch_size}, sequence_length={cfg.sequence_length}, sequence_stride={cfg.sequence_stride}, "
        f"fit_fuser_epochs={cfg.fit_fuser_epochs}, joint_decoder_epochs={cfg.joint_decoder_epochs}, "
        f"image_size={cfg.image_size}, pose_dim={cfg.pose_dim}, num_workers={resolved_workers}, prefetch_factor={cfg.prefetch_factor}"
    )


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Train landmark + reference ROI -> RGB ROI reconstruction.")
    parser.add_argument("--roi-root", type=Path, default=Config.roi_root)
    parser.add_argument("--landmark-root", type=Path, default=Config.landmark_root)
    parser.add_argument("--pose-root", type=Path, default=Config.pose_root)
    parser.add_argument("--split-path", type=Path, default=Config.split_path)
    parser.add_argument("--roi-ae-checkpoint", type=Path, default=Config.roi_ae_checkpoint)
    parser.add_argument("--ckpt-dir", type=Path, default=Config.ckpt_dir)
    parser.add_argument("--preview-dir", type=Path, default=Config.preview_dir)
    parser.add_argument("--resume-checkpoint", type=Path, default=Config.resume_checkpoint)
    parser.add_argument("--latent-dim", type=int, default=Config.latent_dim)
    parser.add_argument("--geometry-dim", type=int, default=Config.geometry_dim)
    parser.add_argument("--pose-dim", type=int, default=Config.pose_dim)
    parser.add_argument("--image-size", type=int, default=Config.image_size)
    parser.add_argument("--hidden-dim", type=int, default=Config.hidden_dim)
    parser.add_argument("--dropout", type=float, default=Config.dropout)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--sequence-length", type=int, default=Config.sequence_length)
    parser.add_argument("--sequence-stride", type=int, default=Config.sequence_stride)
    parser.add_argument("--num-workers", type=int, default=Config.num_workers)
    parser.add_argument("--prefetch-factor", type=int, default=Config.prefetch_factor)
    parser.add_argument("--fit-fuser-epochs", type=int, default=Config.fit_fuser_epochs)
    parser.add_argument("--joint-decoder-epochs", type=int, default=Config.joint_decoder_epochs)
    parser.add_argument("--lr-fuser", type=float, default=Config.lr_fuser)
    parser.add_argument("--lr-decoder", type=float, default=Config.lr_decoder)
    parser.add_argument("--weight-decay", type=float, default=Config.weight_decay)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--val-ratio", type=float, default=Config.val_ratio)
    parser.add_argument("--test-ratio", type=float, default=Config.test_ratio)
    parser.add_argument("--overwrite-split", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=Config.max_train_samples)
    parser.add_argument("--max-val-samples", type=int, default=Config.max_val_samples)
    parser.add_argument("--max-test-samples", type=int, default=Config.max_test_samples)
    parser.add_argument("--lambda-rgb-l1", type=float, default=Config.lambda_rgb_l1)
    parser.add_argument("--lambda-rgb-mse", type=float, default=Config.lambda_rgb_mse)
    parser.add_argument("--lambda-edge", type=float, default=Config.lambda_edge)
    parser.add_argument("--lambda-temporal", type=float, default=Config.lambda_temporal)
    parser.add_argument("--lambda-latent", type=float, default=Config.lambda_latent)
    parser.add_argument("--lambda-anchor", type=float, default=Config.lambda_anchor)
    parser.add_argument("--preview-count", type=int, default=Config.preview_count)
    parser.add_argument("--save-every", type=int, default=Config.save_every)
    parser.add_argument("--no-random-ref-train", action="store_true")
    parser.add_argument("--no-channels-last", action="store_true")
    args = parser.parse_args()

    return Config(
        roi_root=args.roi_root,
        landmark_root=args.landmark_root,
        pose_root=args.pose_root,
        split_path=args.split_path,
        roi_ae_checkpoint=args.roi_ae_checkpoint,
        ckpt_dir=args.ckpt_dir,
        preview_dir=args.preview_dir,
        resume_checkpoint=args.resume_checkpoint,
        latent_dim=args.latent_dim,
        geometry_dim=args.geometry_dim,
        pose_dim=args.pose_dim,
        image_size=args.image_size,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        sequence_stride=args.sequence_stride,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        fit_fuser_epochs=args.fit_fuser_epochs,
        joint_decoder_epochs=args.joint_decoder_epochs,
        lr_fuser=args.lr_fuser,
        lr_decoder=args.lr_decoder,
        weight_decay=args.weight_decay,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        overwrite_split=args.overwrite_split,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        lambda_rgb_l1=args.lambda_rgb_l1,
        lambda_rgb_mse=args.lambda_rgb_mse,
        lambda_edge=args.lambda_edge,
        lambda_temporal=args.lambda_temporal,
        lambda_latent=args.lambda_latent,
        lambda_anchor=args.lambda_anchor,
        preview_count=args.preview_count,
        save_every=args.save_every,
        random_ref_train=not args.no_random_ref_train,
        channels_last=not args.no_channels_last,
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
    train_ds = LandmarkRefToRoiDataset(cfg, "train", split)
    val_ds = LandmarkRefToRoiDataset(
        cfg,
        "val",
        split,
        train_ds.geometry_mean,
        train_ds.geometry_std,
        train_ds.pose_mean,
        train_ds.pose_std,
    )
    test_ds = LandmarkRefToRoiDataset(
        cfg,
        "test",
        split,
        train_ds.geometry_mean,
        train_ds.geometry_std,
        train_ds.pose_mean,
        train_ds.pose_std,
    )
    trainer = LandmarkRefToRoiTrainer(cfg, train_ds, val_ds, test_ds)
    trainer.train()


if __name__ == "__main__":
    main()
