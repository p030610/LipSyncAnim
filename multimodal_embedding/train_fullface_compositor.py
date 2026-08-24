from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multimodal_embedding.fullface_compositor_models import FullFaceCompositorUNet, compose_refined_image
from multimodal_embedding.fullface_compositor_utils import (
    apply_letterbox_mask,
    apply_letterbox_rgb,
    build_boundary_band,
    build_synthetic_pasted_face,
    collect_fullface_pairs,
    compute_letterbox_meta,
    extract_largest_dark_hole_mask,
    load_rgb,
    mask_uint8_to_tensor,
    rgb_uint8_to_tensor,
)
from multimodal_embedding.roi_av_utils import clip_membership, get_runtime_device_summary, make_loader, seed_everything


@dataclass
class Config:
    masked_root: Path = PROJECT_ROOT / "data/processed/masked_landmark_out"
    clean_root: Path = PROJECT_ROOT / "data/processed/facial"
    masked_subdir: str = "masked"
    clean_subdir: str = "crops"
    split_path: Path = PROJECT_ROOT / "data/splits/roi_av_clip_split_holdout_P5_56_rand100_v1.json"
    ckpt_dir: Path = PROJECT_ROOT / "checkpoints/fullface_compositor_v1"
    preview_dir: Path = PROJECT_ROOT / "outputs/fullface_compositor_v1"
    image_size: int = 320
    roi_size: int = 96
    base_channels: int = 32
    boundary_radius: int = 8
    batch_size: int = 12
    epochs: int = 30
    lr: float = 2e-4
    weight_decay: float = 0.01
    num_workers: int = -1
    prefetch_factor: int = 4
    seed: int = 42
    max_train_samples: int = 0
    max_val_samples: int = 0
    max_test_samples: int = 0
    lambda_global: float = 0.25
    lambda_mouth: float = 1.0
    lambda_boundary: float = 0.75
    lambda_edge: float = 0.2
    preview_count: int = 6
    save_every: int = 5
    channels_last: bool = True


class FullFaceCompositorDataset(torch.utils.data.Dataset):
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
        self.items = [item for item in all_pairs if item["video_id"] in clip_set]
        max_samples = {
            "train": cfg.max_train_samples,
            "val": cfg.max_val_samples,
            "test": cfg.max_test_samples,
        }[split_name]
        if max_samples > 0:
            self.items = self.items[: int(max_samples)]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.items[idx]
        masked_rgb = load_rgb(item["masked_path"])
        clean_rgb = load_rgb(item["clean_path"])
        hole_mask = extract_largest_dark_hole_mask(masked_rgb)
        boundary_mask = build_boundary_band(hole_mask, radius=self.cfg.boundary_radius)
        pasted_rgb = build_synthetic_pasted_face(
            masked_rgb=masked_rgb,
            clean_rgb=clean_rgb,
            hole_mask=hole_mask,
            roi_size=self.cfg.roi_size,
            train_mode=self.split_name == "train",
        )

        meta = compute_letterbox_meta(masked_rgb.shape[0], masked_rgb.shape[1], self.cfg.image_size)
        masked_canvas = apply_letterbox_rgb(masked_rgb, meta)
        pasted_canvas = apply_letterbox_rgb(pasted_rgb, meta)
        clean_canvas = apply_letterbox_rgb(clean_rgb, meta)
        hole_canvas = apply_letterbox_mask(hole_mask, meta)
        boundary_canvas = apply_letterbox_mask(boundary_mask, meta)

        return {
            "masked_image": rgb_uint8_to_tensor(masked_canvas),
            "pasted_image": rgb_uint8_to_tensor(pasted_canvas),
            "target_image": rgb_uint8_to_tensor(clean_canvas),
            "mouth_mask": mask_uint8_to_tensor(hole_canvas),
            "boundary_mask": mask_uint8_to_tensor(boundary_canvas),
            "video_id": item["video_id"],
            "filename": item["filename"],
        }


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
    loss_x = masked_l1_loss(pred_dx, target_dx, mask_dx)
    loss_y = masked_l1_loss(pred_dy, target_dy, mask_dy)
    return 0.5 * (loss_x + loss_y)


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FullFaceCompositorTrainer:
    def __init__(self, cfg: Config, train_ds: FullFaceCompositorDataset, val_ds: FullFaceCompositorDataset, test_ds: FullFaceCompositorDataset):
        self.cfg = cfg
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds
        self.device = detect_device()
        self.amp_enabled = self.device.type == "cuda"
        self.use_channels_last = self.device.type == "cuda" and cfg.channels_last
        self.model = FullFaceCompositorUNet(in_channels=8, base_channels=cfg.base_channels).to(self.device)
        if self.use_channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.ckpt_dir = cfg.ckpt_dir
        self.preview_dir = cfg.preview_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.ckpt_dir / "train_history.csv"
        self.config_path = self.ckpt_dir / "config.json"
        self._save_config()

    def _save_config(self) -> None:
        payload = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()}
        self.config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _prepare_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        masked = batch["masked_image"].to(self.device, non_blocking=True)
        pasted = batch["pasted_image"].to(self.device, non_blocking=True)
        target = batch["target_image"].to(self.device, non_blocking=True)
        mouth = batch["mouth_mask"].to(self.device, non_blocking=True)
        boundary = batch["boundary_mask"].to(self.device, non_blocking=True)
        if self.use_channels_last:
            masked = masked.contiguous(memory_format=torch.channels_last)
            pasted = pasted.contiguous(memory_format=torch.channels_last)
            target = target.contiguous(memory_format=torch.channels_last)
        blend = torch.clamp(mouth + boundary, 0.0, 1.0)
        return {
            "masked": masked,
            "pasted": pasted,
            "target": target,
            "mouth": mouth,
            "boundary": boundary,
            "blend": blend,
        }

    def _forward(self, batch_t: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = torch.cat([batch_t["masked"], batch_t["pasted"], batch_t["mouth"], batch_t["boundary"]], dim=1)
        residual, alpha = self.model(x)
        pred = compose_refined_image(batch_t["pasted"], residual, alpha, batch_t["blend"])
        loss_global = F.l1_loss(pred, batch_t["target"])
        loss_mouth = masked_l1_loss(pred, batch_t["target"], batch_t["mouth"])
        loss_boundary = masked_l1_loss(pred, batch_t["target"], batch_t["boundary"])
        loss_edge = edge_l1_loss(pred, batch_t["target"], batch_t["blend"])
        total = (
            self.cfg.lambda_global * loss_global
            + self.cfg.lambda_mouth * loss_mouth
            + self.cfg.lambda_boundary * loss_boundary
            + self.cfg.lambda_edge * loss_edge
        )
        return {
            "loss": total,
            "global": loss_global,
            "mouth": loss_mouth,
            "boundary": loss_boundary,
            "edge": loss_edge,
            "pred": pred,
            "alpha": alpha,
        }

    def _run_epoch(self, loader, train: bool, epoch: int) -> Dict[str, float]:
        self.model.train(train)
        totals = {"loss": 0.0, "global": 0.0, "mouth": 0.0, "boundary": 0.0, "edge": 0.0}
        steps = 0
        pbar = tqdm(loader, desc=f"{'train' if train else 'val'} {epoch:03d}", leave=False)
        for batch in pbar:
            if train:
                self.optimizer.zero_grad(set_to_none=True)
            batch_t = self._prepare_batch(batch)
            if train:
                with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                    outputs = self._forward(batch_t)
                self.scaler.scale(outputs["loss"]).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                        outputs = self._forward(batch_t)
            for key in totals:
                totals[key] += float(outputs[key].detach().cpu())
            steps += 1
            pbar.set_postfix({
                "loss": f"{totals['loss'] / steps:.4f}",
                "mouth": f"{totals['mouth'] / steps:.4f}",
                "edge": f"{totals['edge'] / steps:.4f}",
            })
        return {key: value / max(steps, 1) for key, value in totals.items()}

    def _save_checkpoint(self, tag: str, epoch: int, metrics: Dict[str, float]) -> Path:
        payload = {
            "epoch": epoch,
            "metrics": metrics,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()},
            "model": self.model.state_dict(),
        }
        path = self.ckpt_dir / f"{tag}.pth"
        torch.save(payload, path)
        return path

    def _append_history(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]) -> None:
        fieldnames = [
            "epoch",
            "train_loss",
            "train_global",
            "train_mouth",
            "train_boundary",
            "train_edge",
            "val_loss",
            "val_global",
            "val_mouth",
            "val_boundary",
            "val_edge",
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
                    "train_global": train_metrics["global"],
                    "train_mouth": train_metrics["mouth"],
                    "train_boundary": train_metrics["boundary"],
                    "train_edge": train_metrics["edge"],
                    "val_loss": val_metrics["loss"],
                    "val_global": val_metrics["global"],
                    "val_mouth": val_metrics["mouth"],
                    "val_boundary": val_metrics["boundary"],
                    "val_edge": val_metrics["edge"],
                }
            )

    def _save_preview(self, tag: str) -> None:
        if len(self.val_ds) == 0:
            return
        rows = []
        count = min(self.cfg.preview_count, len(self.val_ds))
        self.model.eval()
        with torch.inference_mode():
            for idx in range(count):
                item = self.val_ds[idx]
                batch = {
                    "masked_image": item["masked_image"].unsqueeze(0),
                    "pasted_image": item["pasted_image"].unsqueeze(0),
                    "target_image": item["target_image"].unsqueeze(0),
                    "mouth_mask": item["mouth_mask"].unsqueeze(0),
                    "boundary_mask": item["boundary_mask"].unsqueeze(0),
                }
                outputs = self._forward(self._prepare_batch(batch))
                pred = outputs["pred"][0].cpu()
                row = torch.stack(
                    [item["masked_image"], item["pasted_image"], pred, item["target_image"]],
                    dim=0,
                )
                rows.append(row)
        grid = make_grid(torch.cat(rows, dim=0), nrow=4)
        save_image(grid, self.preview_dir / f"preview_{tag}.png")

    def train(self) -> None:
        print_runtime()
        print(
            f"image_size={self.cfg.image_size}, roi_size={self.cfg.roi_size}, batch_size={self.cfg.batch_size}, "
            f"epochs={self.cfg.epochs}, base_channels={self.cfg.base_channels}"
        )
        print(
            f"[train] pairs={len(self.train_ds)} | [val] pairs={len(self.val_ds)} | [test] pairs={len(self.test_ds)}"
        )
        train_loader = make_loader(self.train_ds, self.cfg.batch_size, True, self.cfg.num_workers, self.cfg.seed, self.cfg.prefetch_factor)
        val_loader = make_loader(self.val_ds, self.cfg.batch_size, False, self.cfg.num_workers, self.cfg.seed + 1, self.cfg.prefetch_factor)
        best_val = float("inf")
        for epoch in range(1, self.cfg.epochs + 1):
            train_metrics = self._run_epoch(train_loader, train=True, epoch=epoch)
            val_metrics = self._run_epoch(val_loader, train=False, epoch=epoch)
            self._append_history(epoch, train_metrics, val_metrics)
            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                self._save_checkpoint("checkpoint_best", epoch, val_metrics)
                self._save_preview("best")
            if epoch % max(1, int(self.cfg.save_every)) == 0:
                self._save_checkpoint(f"checkpoint_epoch_{epoch:03d}", epoch, val_metrics)
                self._save_preview(f"epoch_{epoch:03d}")
            print(
                f"Epoch {epoch:03d} | train_loss={train_metrics['loss']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_mouth={val_metrics['mouth']:.4f} "
                f"val_boundary={val_metrics['boundary']:.4f} val_edge={val_metrics['edge']:.4f}"
            )


def print_runtime() -> None:
    name, vram_gb = get_runtime_device_summary()
    if vram_gb is None:
        print(f"Runtime device: {name}")
    else:
        print(f"Runtime device: {name} | VRAM={vram_gb:.1f} GB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage 3 full-face compositor from masked full-face inputs and clean full-face targets.")
    parser.add_argument("--masked-root", type=Path, default=Config.masked_root)
    parser.add_argument("--clean-root", type=Path, default=Config.clean_root)
    parser.add_argument("--masked-subdir", type=str, default=Config.masked_subdir)
    parser.add_argument("--clean-subdir", type=str, default=Config.clean_subdir)
    parser.add_argument("--split-path", type=Path, default=Config.split_path)
    parser.add_argument("--ckpt-dir", type=Path, default=Config.ckpt_dir)
    parser.add_argument("--preview-dir", type=Path, default=Config.preview_dir)
    parser.add_argument("--image-size", type=int, default=Config.image_size)
    parser.add_argument("--roi-size", type=int, default=Config.roi_size)
    parser.add_argument("--base-channels", type=int, default=Config.base_channels)
    parser.add_argument("--boundary-radius", type=int, default=Config.boundary_radius)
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
    parser.add_argument("--lambda-global", type=float, default=Config.lambda_global)
    parser.add_argument("--lambda-mouth", type=float, default=Config.lambda_mouth)
    parser.add_argument("--lambda-boundary", type=float, default=Config.lambda_boundary)
    parser.add_argument("--lambda-edge", type=float, default=Config.lambda_edge)
    parser.add_argument("--preview-count", type=int, default=Config.preview_count)
    parser.add_argument("--save-every", type=int, default=Config.save_every)
    return parser.parse_args()


def load_split(split_path: Path) -> Dict[str, object]:
    if not split_path.exists():
        raise FileNotFoundError(f"split not found: {split_path}")
    return json.loads(split_path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    cfg = Config(
        masked_root=args.masked_root,
        clean_root=args.clean_root,
        masked_subdir=args.masked_subdir,
        clean_subdir=args.clean_subdir,
        split_path=args.split_path,
        ckpt_dir=args.ckpt_dir,
        preview_dir=args.preview_dir,
        image_size=args.image_size,
        roi_size=args.roi_size,
        base_channels=args.base_channels,
        boundary_radius=args.boundary_radius,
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
        lambda_global=args.lambda_global,
        lambda_mouth=args.lambda_mouth,
        lambda_boundary=args.lambda_boundary,
        lambda_edge=args.lambda_edge,
        preview_count=args.preview_count,
        save_every=args.save_every,
    )
    seed_everything(cfg.seed)
    split = load_split(cfg.split_path)
    train_ds = FullFaceCompositorDataset(cfg, "train", split)
    val_ds = FullFaceCompositorDataset(cfg, "val", split)
    test_ds = FullFaceCompositorDataset(cfg, "test", split)
    trainer = FullFaceCompositorTrainer(cfg, train_ds, val_ds, test_ds)
    trainer.train()


if __name__ == "__main__":
    main()
