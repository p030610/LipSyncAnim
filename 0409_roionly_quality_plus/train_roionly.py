from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, read_image
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multimodal_embedding.roi_av_utils import (
    build_landmark_map,
    build_roi_map,
    clip_membership,
    get_runtime_device_summary,
    letterbox_tensor,
    load_or_create_clip_split,
    make_loader,
    seed_everything,
)

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from models import Stage2RoiRenderer


def masked_mean(value: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if mask.shape != value.shape:
        mask = mask.expand_as(value)
    return (value * mask).sum() / mask.sum().clamp_min(eps)


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean((pred - target).abs(), mask)


def edge_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_dx = pred[..., :, :, 1:] - pred[..., :, :, :-1]
    pred_dy = pred[..., :, 1:, :] - pred[..., :, :-1, :]
    target_dx = target[..., :, :, 1:] - target[..., :, :, :-1]
    target_dy = target[..., :, 1:, :] - target[..., :, :-1, :]
    return 0.5 * (masked_l1_loss(pred_dx, target_dx, mask) + masked_l1_loss(pred_dy, target_dy, mask))


def temporal_delta_loss(pred: torch.Tensor, target: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
    pred_delta = pred[:, 1:] - pred[:, :-1]
    target_delta = target[:, 1:] - target[:, :-1]
    return masked_l1_loss(pred_delta, target_delta, pair_mask)


@dataclass
class Config:
    roi_root: Path = PROJECT_ROOT / "data/processed/roi_super_resolution"
    landmark_root: Path = PROJECT_ROOT / "frontalized_facial81_with_only_trainsets"
    split_path: Path = PROJECT_ROOT / "data/splits/roi_av_clip_split_v1.json"
    ckpt_dir: Path = PROJECT_ROOT / "0409_roionly_quality_plus/checkpoints/roionly_81d_ref144_out144_scratch_v1"
    preview_dir: Path = PROJECT_ROOT / "0409_roionly_quality_plus/outputs/roionly_81d_ref144_out144_scratch_v1"
    ref_image_size: int = 144
    output_image_size: int = 144
    geometry_dim: int = 81
    latent_dim: int = 768
    hidden_dim: int = 1024
    dropout: float = 0.1
    batch_size: int = 32
    sequence_length: int = 5
    sequence_stride: int = 1
    epochs: int = 200
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0
    lr: float = 1e-4
    weight_decay: float = 0.01
    seed: int = 42
    val_ratio: float = 0.1
    test_ratio: float = 0.15
    overwrite_split: bool = False
    num_workers: int = -1
    prefetch_factor: int = 4
    max_train_samples: int = 0
    max_val_samples: int = 0
    max_test_samples: int = 0
    lambda_rgb_l1: float = 1.0
    lambda_rgb_mse: float = 0.05
    lambda_edge: float = 0.15
    lambda_temporal: float = 0.2
    lambda_latent: float = 0.5
    preview_count: int = 8
    save_every: int = 10
    random_ref_train: bool = True
    train_encoder: bool = True
    train_decoder: bool = True
    channels_last: bool = True


class Stage2RoiDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        cfg: Config,
        split_name: str,
        split: Dict[str, object],
        geometry_mean: Optional[torch.Tensor] = None,
        geometry_std: Optional[torch.Tensor] = None,
    ) -> None:
        self.cfg = cfg
        self.split_name = split_name
        self.clip_set = clip_membership(split, split_name)
        self.roi_map = build_roi_map(self._resolve_root(cfg.roi_root, [PROJECT_ROOT / "data/processed/roi_super_resolution"]))
        self.landmark_map = build_landmark_map(
            self._resolve_root(
                cfg.landmark_root,
                [
                    PROJECT_ROOT / "frontalized_facial81_with_only_trainsets",
                    PROJECT_ROOT / "0319/frontalized_facial81_with_only_trainsets",
                    PROJECT_ROOT / "data/processed/landmarks_final_fix",
                    PROJECT_ROOT / "landmarks",
                    PROJECT_ROOT / "landmarks_npy",
                ],
            )
        )

        self.roi_by_video: Dict[str, List[tuple[int, Path]]] = {}
        for (video_id, frame_idx), roi_path in self.roi_map.items():
            if video_id in self.clip_set:
                self.roi_by_video.setdefault(video_id, []).append((frame_idx, roi_path))
        for video_id in list(self.roi_by_video.keys()):
            self.roi_by_video[video_id] = sorted(self.roi_by_video[video_id], key=lambda x: x[0])

        matched_by_video: Dict[str, List[dict[str, object]]] = {}
        for (video_id, frame_idx), landmark_path in self.landmark_map.items():
            if video_id not in self.clip_set:
                continue
            roi_path = self.roi_map.get((video_id, frame_idx))
            if roi_path is None:
                continue
            geometry = self._load_geometry(landmark_path)
            matched_by_video.setdefault(video_id, []).append(
                {
                    "frame_idx": int(frame_idx),
                    "roi_path": roi_path,
                    "geometry": geometry,
                }
            )

        items: List[dict[str, object]] = []
        for video_id, entries in matched_by_video.items():
            entries = sorted(entries, key=lambda x: int(x["frame_idx"]))
            ref_candidates = [path for _, path in self.roi_by_video.get(video_id, [])]
            if not ref_candidates:
                continue
            runs: List[List[dict[str, object]]] = []
            current: List[dict[str, object]] = []
            prev: Optional[int] = None
            for entry in entries:
                frame_idx = int(entry["frame_idx"])
                if prev is None or frame_idx == prev + 1:
                    current.append(entry)
                else:
                    runs.append(current)
                    current = [entry]
                prev = frame_idx
            if current:
                runs.append(current)

            for run in runs:
                if len(run) >= cfg.sequence_length:
                    max_start = len(run) - cfg.sequence_length
                    for start in range(0, max_start + 1, max(1, int(cfg.sequence_stride))):
                        window = run[start : start + cfg.sequence_length]
                        items.append(
                            {
                                "video_id": video_id,
                                "roi_paths": [x["roi_path"] for x in window],
                                "geometry_seq": torch.stack([x["geometry"] for x in window], dim=0),
                                "valid_mask": torch.ones((cfg.sequence_length,), dtype=torch.float32),
                                "ref_candidates": ref_candidates,
                            }
                        )
                else:
                    padded = list(run) + [run[-1]] * (cfg.sequence_length - len(run))
                    valid_mask = torch.zeros((cfg.sequence_length,), dtype=torch.float32)
                    valid_mask[: len(run)] = 1.0
                    items.append(
                        {
                            "video_id": video_id,
                            "roi_paths": [x["roi_path"] for x in padded],
                            "geometry_seq": torch.stack([x["geometry"] for x in padded], dim=0),
                            "valid_mask": valid_mask,
                            "ref_candidates": ref_candidates,
                        }
                    )

        max_samples = {
            "train": cfg.max_train_samples,
            "val": cfg.max_val_samples,
            "test": cfg.max_test_samples,
        }[split_name]
        if max_samples > 0 and len(items) > max_samples:
            items = items[: int(max_samples)]

        if not items:
            raise RuntimeError(f"No matched Stage2 samples for split={split_name}")

        self.items = items
        raw_geometry = torch.cat([item["geometry_seq"] for item in items], dim=0)
        if geometry_mean is None or geometry_std is None:
            geometry_mean = raw_geometry.mean(dim=0)
            geometry_std = raw_geometry.std(dim=0)
            geometry_std = torch.where(geometry_std < 1e-6, torch.ones_like(geometry_std), geometry_std)
        self.geometry_mean = geometry_mean.float()
        self.geometry_std = geometry_std.float()
        print(f"[{split_name}] sequences={len(self.items)} videos={len(self.roi_by_video)}")

    @staticmethod
    def _resolve_root(configured_root: Path, fallbacks: list[Path]) -> Path:
        candidates = [configured_root, PROJECT_ROOT / configured_root, *fallbacks]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Could not resolve root from {configured_root}")

    def _load_geometry(self, path: Path) -> torch.Tensor:
        import numpy as np

        arr = np.load(path).astype("float32").reshape(-1)
        if arr.shape[0] < self.cfg.geometry_dim:
            raise ValueError(f"Geometry dim too small for {path}: {arr.shape}")
        return torch.from_numpy(arr[: self.cfg.geometry_dim].copy())

    def _load_image(self, path: Path, image_size: int) -> torch.Tensor:
        image = read_image(str(path), mode=ImageReadMode.RGB)
        return letterbox_tensor(image, image_size, pad_value=0)

    def _choose_reference(self, item: dict[str, object]) -> Path:
        candidates: List[Path] = item["ref_candidates"]  # type: ignore[assignment]
        if self.split_name == "train" and self.cfg.random_ref_train and len(candidates) > 1:
            import random

            return random.choice(candidates)
        return candidates[0]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.items[idx]
        target = torch.stack([self._load_image(path, self.cfg.output_image_size) for path in item["roi_paths"]], dim=0)
        reference = self._load_image(self._choose_reference(item), self.cfg.ref_image_size)
        geometry_raw = item["geometry_seq"].float()
        geometry = (geometry_raw - self.geometry_mean) / self.geometry_std
        return {
            "target_image": target,
            "reference_image": reference,
            "geometry": geometry,
            "valid_mask": item["valid_mask"].float(),
        }


class Trainer:
    def __init__(self, cfg: Config, train_ds: Stage2RoiDataset, val_ds: Stage2RoiDataset, test_ds: Stage2RoiDataset) -> None:
        self.cfg = cfg
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp_enabled = self.device.type == "cuda"
        self.use_channels_last = self.device.type == "cuda" and cfg.channels_last

        self.model = Stage2RoiRenderer(
            geometry_dim=cfg.geometry_dim,
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            image_size=cfg.output_image_size,
        ).to(self.device)

        for p in self.model.ae.encoder.parameters():
            p.requires_grad = bool(cfg.train_encoder)
        for p in self.model.ae.decoder.parameters():
            p.requires_grad = bool(cfg.train_decoder)

        params = list(self.model.fuser.parameters())
        if cfg.train_encoder:
            params.extend(self.model.ae.encoder.parameters())
        if cfg.train_decoder:
            params.extend(self.model.ae.decoder.parameters())
        self.optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.ckpt_dir = cfg.ckpt_dir
        self.preview_dir = cfg.preview_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.ckpt_dir / "train_history.csv"
        self.config_path = self.ckpt_dir / "config.json"
        self._save_config()

    def _save_config(self) -> None:
        payload = asdict(self.cfg)
        payload["geometry_mean"] = self.train_ds.geometry_mean.tolist()
        payload["geometry_std"] = self.train_ds.geometry_std.tolist()
        serializable = {k: str(v) if isinstance(v, Path) else v for k, v in payload.items()}
        self.config_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def _compute_losses(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        target = batch["target_image"].to(self.device, non_blocking=True)
        reference = batch["reference_image"].to(self.device, non_blocking=True)
        geometry = batch["geometry"].to(self.device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(self.device, non_blocking=True)

        if self.use_channels_last:
            reference = reference.contiguous(memory_format=torch.channels_last)

        bsz, seq_len, ch, h, w = target.shape
        target_flat = target.reshape(bsz * seq_len, ch, h, w)
        if self.use_channels_last:
            target_flat = target_flat.contiguous(memory_format=torch.channels_last)

        z_ref = self.model.encode_reference(reference)
        with torch.no_grad():
            z_target = self.model.encode_reference(target_flat)

        z_ref_rep = z_ref[:, None, :].expand(-1, seq_len, -1).reshape(bsz * seq_len, -1)
        geometry_flat = geometry.reshape(bsz * seq_len, -1)
        z_pred, _ = self.model.fuser(z_ref_rep, geometry_flat)
        recon = self.model.decode_latent(z_pred).reshape(bsz, seq_len, ch, h, w)
        z_target_seq = z_target.reshape(bsz * seq_len, -1)

        frame_mask = valid_mask[:, :, None, None, None]
        frame_mask_flat = valid_mask.reshape(bsz * seq_len)
        pair_mask = (valid_mask[:, 1:] * valid_mask[:, :-1])[:, :, None, None, None]

        loss_rgb_l1 = masked_l1_loss(recon, target, frame_mask)
        loss_rgb_mse = masked_mean((recon - target).pow(2), frame_mask)
        loss_edge = edge_l1_loss(recon, target, frame_mask)
        loss_latent = masked_mean(1.0 - F.cosine_similarity(z_pred, z_target_seq.detach(), dim=-1), frame_mask_flat)
        loss_temporal = recon.new_zeros(())
        if seq_len > 1 and pair_mask.sum() > 0:
            loss_temporal = temporal_delta_loss(recon, target, pair_mask)

        loss = (
            self.cfg.lambda_rgb_l1 * loss_rgb_l1
            + self.cfg.lambda_rgb_mse * loss_rgb_mse
            + self.cfg.lambda_edge * loss_edge
            + self.cfg.lambda_temporal * loss_temporal
            + self.cfg.lambda_latent * loss_latent
        )
        return {
            "loss": loss,
            "rgb_l1": loss_rgb_l1,
            "rgb_mse": loss_rgb_mse,
            "edge": loss_edge,
            "temporal": loss_temporal,
            "latent": loss_latent,
            "pred": recon,
        }

    def _run_epoch(self, loader, train: bool, epoch: int) -> Dict[str, float]:
        self.model.train(train)
        totals = {"loss": 0.0, "rgb_l1": 0.0, "rgb_mse": 0.0, "edge": 0.0, "temporal": 0.0, "latent": 0.0}
        steps = 0
        pbar = tqdm(loader, desc=f"{'train' if train else 'val'} {epoch:03d}", leave=False)
        for batch in pbar:
            if train:
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                    outputs = self._compute_losses(batch)
                self.scaler.scale(outputs["loss"]).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                        outputs = self._compute_losses(batch)
            for key in totals:
                totals[key] += float(outputs[key].detach().cpu())
            steps += 1
            pbar.set_postfix({"loss": f"{totals['loss'] / steps:.4f}", "rgb": f"{totals['rgb_l1'] / steps:.4f}"})
        return {k: v / max(steps, 1) for k, v in totals.items()}

    def _save_checkpoint(self, tag: str, epoch: int, metrics: Dict[str, float]) -> Path:
        payload = {
            "epoch": epoch,
            "metrics": metrics,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()},
            "model": self.model.state_dict(),
            "geometry_mean": self.train_ds.geometry_mean.cpu(),
            "geometry_std": self.train_ds.geometry_std.cpu(),
        }
        path = self.ckpt_dir / f"{tag}.pth"
        torch.save(payload, path)
        return path

    def _append_history(self, epoch: int, train_m: Dict[str, float], val_m: Dict[str, float]) -> None:
        row = {
            "epoch": epoch,
            "train_loss": train_m["loss"],
            "train_rgb_l1": train_m["rgb_l1"],
            "train_rgb_mse": train_m["rgb_mse"],
            "train_edge": train_m["edge"],
            "train_temporal": train_m["temporal"],
            "train_latent": train_m["latent"],
            "val_loss": val_m["loss"],
            "val_rgb_l1": val_m["rgb_l1"],
            "val_rgb_mse": val_m["rgb_mse"],
            "val_edge": val_m["edge"],
            "val_temporal": val_m["temporal"],
            "val_latent": val_m["latent"],
        }
        exists = self.history_path.exists()
        with self.history_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def _save_preview(self, dataset: Stage2RoiDataset, out_path: Path) -> None:
        count = min(int(self.cfg.preview_count), len(dataset))
        samples = [dataset[i] for i in range(count)]
        target = torch.stack([s["target_image"] for s in samples], dim=0).to(self.device)
        reference = torch.stack([s["reference_image"] for s in samples], dim=0).to(self.device)
        geometry = torch.stack([s["geometry"] for s in samples], dim=0).to(self.device)
        bsz, seq_len, ch, h, w = target.shape
        if self.use_channels_last:
            reference = reference.contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            z_ref = self.model.encode_reference(reference)
            z_ref_rep = z_ref[:, None, :].expand(-1, seq_len, -1).reshape(bsz * seq_len, -1)
            z_pred, _ = self.model.fuser(z_ref_rep, geometry.reshape(bsz * seq_len, -1))
            recon = self.model.decode_latent(z_pred).reshape(bsz, seq_len, ch, h, w)

        taps = sorted(set([0, seq_len // 2, seq_len - 1]))
        ref_preview = F.interpolate(reference, size=(h, w), mode="bilinear", align_corners=False)
        tiles = [ref_preview.cpu()]
        for tap in taps:
            tiles.append(target[:, tap].cpu())
            tiles.append(recon[:, tap].cpu())
        grid = make_grid(torch.cat(tiles, dim=0), nrow=count, padding=2)
        save_image(grid, out_path)

    def train(self) -> None:
        train_loader = make_loader(self.train_ds, self.cfg.batch_size, True, self.cfg.num_workers, self.cfg.seed, self.cfg.prefetch_factor)
        val_loader = make_loader(self.val_ds, self.cfg.batch_size, False, self.cfg.num_workers, self.cfg.seed + 1, self.cfg.prefetch_factor)

        best_val = float("inf")
        best_epoch = 0
        epochs_without_improve = 0
        print(f"Runtime device: {get_runtime_device_summary()[0]} | batch_size={self.cfg.batch_size}, epochs={self.cfg.epochs}")
        print(f"[train] {len(self.train_ds)} | [val] {len(self.val_ds)} | [test] {len(self.test_ds)}")
        for epoch in range(1, int(self.cfg.epochs) + 1):
            train_m = self._run_epoch(train_loader, True, epoch)
            val_m = self._run_epoch(val_loader, False, epoch)
            self._append_history(epoch, train_m, val_m)
            print(
                f"Epoch {epoch:03d} | train_loss={train_m['loss']:.4f} val_loss={val_m['loss']:.4f} "
                f"val_rgb_l1={val_m['rgb_l1']:.4f} val_edge={val_m['edge']:.4f} val_temp={val_m['temporal']:.4f}"
            )
            improved = (best_val - val_m["loss"]) > float(self.cfg.early_stopping_min_delta)
            if improved:
                best_val = val_m["loss"]
                best_epoch = epoch
                epochs_without_improve = 0
                self._save_checkpoint("checkpoint_best", epoch, val_m)
                self._save_preview(self.val_ds, self.preview_dir / "val_preview_best.png")
                print(f"  best updated -> epoch={epoch:03d}, val_loss={best_val:.4f}", flush=True)
            else:
                epochs_without_improve += 1
                print(
                    f"  no improvement for {epochs_without_improve}/{self.cfg.early_stopping_patience} epochs "
                    f"(best epoch={best_epoch:03d}, best val={best_val:.4f})",
                    flush=True,
                )
            if epoch % int(self.cfg.save_every) == 0 or epoch == int(self.cfg.epochs):
                self._save_checkpoint(f"checkpoint_e{epoch:03d}", epoch, val_m)
                self._save_preview(self.val_ds, self.preview_dir / f"val_preview_e{epoch:03d}.png")
            if epochs_without_improve >= int(self.cfg.early_stopping_patience):
                print(
                    f"Early stopping at epoch {epoch:03d} after {epochs_without_improve} epochs without improvement. "
                    f"Best checkpoint: epoch {best_epoch:03d}, val_loss={best_val:.4f}",
                    flush=True,
                )
                break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 0406 ROI-only renderer from GT landmark80+teeth1 geometry.")
    parser.add_argument("--roi-root", type=Path, default=Config.roi_root)
    parser.add_argument("--landmark-root", type=Path, default=Config.landmark_root)
    parser.add_argument("--split-path", type=Path, default=Config.split_path)
    parser.add_argument("--ckpt-dir", type=Path, default=Config.ckpt_dir)
    parser.add_argument("--preview-dir", type=Path, default=Config.preview_dir)
    parser.add_argument("--ref-image-size", type=int, default=Config.ref_image_size)
    parser.add_argument("--output-image-size", type=int, default=Config.output_image_size)
    parser.add_argument("--geometry-dim", type=int, default=Config.geometry_dim)
    parser.add_argument("--latent-dim", type=int, default=Config.latent_dim)
    parser.add_argument("--hidden-dim", type=int, default=Config.hidden_dim)
    parser.add_argument("--dropout", type=float, default=Config.dropout)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--sequence-length", type=int, default=Config.sequence_length)
    parser.add_argument("--sequence-stride", type=int, default=Config.sequence_stride)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--early-stopping-patience", type=int, default=Config.early_stopping_patience)
    parser.add_argument("--early-stopping-min-delta", type=float, default=Config.early_stopping_min_delta)
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--weight-decay", type=float, default=Config.weight_decay)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--val-ratio", type=float, default=Config.val_ratio)
    parser.add_argument("--test-ratio", type=float, default=Config.test_ratio)
    parser.add_argument("--overwrite-split", action="store_true", default=Config.overwrite_split)
    parser.add_argument("--num-workers", type=int, default=Config.num_workers)
    parser.add_argument("--prefetch-factor", type=int, default=Config.prefetch_factor)
    parser.add_argument("--max-train-samples", type=int, default=Config.max_train_samples)
    parser.add_argument("--max-val-samples", type=int, default=Config.max_val_samples)
    parser.add_argument("--max-test-samples", type=int, default=Config.max_test_samples)
    parser.add_argument("--preview-count", type=int, default=Config.preview_count)
    parser.add_argument("--save-every", type=int, default=Config.save_every)
    parser.add_argument("--no-random-ref-train", action="store_false", dest="random_ref_train")
    parser.add_argument("--freeze-encoder", action="store_false", dest="train_encoder")
    parser.add_argument("--freeze-decoder", action="store_false", dest="train_decoder")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        roi_root=args.roi_root,
        landmark_root=args.landmark_root,
        split_path=args.split_path,
        ckpt_dir=args.ckpt_dir,
        preview_dir=args.preview_dir,
        ref_image_size=args.ref_image_size,
        output_image_size=args.output_image_size,
        geometry_dim=args.geometry_dim,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        sequence_stride=args.sequence_stride,
        epochs=args.epochs,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        overwrite_split=args.overwrite_split,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        preview_count=args.preview_count,
        save_every=args.save_every,
        random_ref_train=args.random_ref_train,
        train_encoder=args.train_encoder,
        train_decoder=args.train_decoder,
    )
    seed_everything(cfg.seed)
    split = load_or_create_clip_split(cfg.roi_root, cfg.split_path, cfg.seed, cfg.val_ratio, cfg.test_ratio, cfg.overwrite_split)
    train_ds = Stage2RoiDataset(cfg, "train", split)
    val_ds = Stage2RoiDataset(cfg, "val", split, geometry_mean=train_ds.geometry_mean, geometry_std=train_ds.geometry_std)
    test_ds = Stage2RoiDataset(cfg, "test", split, geometry_mean=train_ds.geometry_mean, geometry_std=train_ds.geometry_std)
    Trainer(cfg, train_ds, val_ds, test_ds).train()


if __name__ == "__main__":
    main()
