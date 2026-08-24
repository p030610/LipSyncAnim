import argparse
import csv
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.io import ImageReadMode, read_image
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.Mapping_network import LipAE
from multimodal_embedding.roi_av_utils import (
    build_roi_map,
    clip_membership,
    get_runtime_device_summary,
    letterbox_tensor,
    load_or_create_clip_split,
    make_loader,
    parse_teacher_key,
    resolve_default_teacher_artifact_path,
    resolve_num_workers,
    seed_everything,
)


def cosine_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    return 1.0 - (x * y).sum(dim=-1).mean()


def maybe_enable_torch_compile(model: nn.Module, enabled: bool, device: torch.device) -> tuple[nn.Module, bool]:
    if not enabled:
        return model, False
    if not hasattr(torch, "compile"):
        print("torch_compile requested but this PyTorch build does not expose torch.compile. Falling back to eager.")
        return model, False
    if device.type != "cuda":
        print("torch_compile requested but CUDA is not available. Falling back to eager.")
        return model, False
    if importlib.util.find_spec("triton") is None:
        print("torch_compile requested but Triton is not installed in this environment. Falling back to eager.")
        return model, False

    try:
        import torch._dynamo as dynamo

        dynamo.config.suppress_errors = True
        return torch.compile(model, mode="reduce-overhead"), True
    except Exception as exc:
        print(f"torch_compile setup failed ({exc}). Falling back to eager.")
        return model, False


@dataclass
class Config:
    root_dir: Path = PROJECT_ROOT
    roi_root: Path = PROJECT_ROOT / "data/processed/Image"
    teacher_label_path: Path = resolve_default_teacher_artifact_path("final_all_labels.npy")
    teacher_embed_path: Path = resolve_default_teacher_artifact_path("final_all_embeds.npy")
    split_path: Path = PROJECT_ROOT / "data/splits/roi_av_clip_split_v1.json"
    ckpt_dir: Path = PROJECT_ROOT / "checkpoints/roi_rgb_ae_v1"
    preview_dir: Path = PROJECT_ROOT / "outputs/roi_rgb_ae_v1"
    latent_dim: int = 768
    image_size: int = 96
    batch_size: int = 128
    num_workers: int = -1
    prefetch_factor: int = 4
    epochs: int = 80
    lr: float = 1e-4
    weight_decay: float = 0.05
    seed: int = 42
    val_ratio: float = 0.1
    test_ratio: float = 0.15
    overwrite_split: bool = False
    max_train_samples: int = 0
    max_val_samples: int = 0
    max_test_samples: int = 0
    lambda_recon_l1: float = 1.0
    lambda_recon_mse: float = 0.2
    lambda_teacher: float = 0.7
    preview_count: int = 8
    save_every: int = 10
    channels_last: bool = True
    torch_compile: bool = False


class RoiTeacherDataset(torch.utils.data.Dataset):
    def __init__(self, cfg: Config, split_name: str, split: Dict[str, object]):
        self.cfg = cfg
        self.split_name = split_name
        self.clip_set = clip_membership(split, split_name)

        roi_map = build_roi_map(cfg.roi_root)
        print(f"[{split_name}] ROI entries discovered: {len(roi_map)}")

        teacher_labels = np.load(cfg.teacher_label_path, allow_pickle=True).item()
        teacher_embeds = np.load(cfg.teacher_embed_path, allow_pickle=True).item()

        max_samples = {
            "train": cfg.max_train_samples,
            "val": cfg.max_val_samples,
            "test": cfg.max_test_samples,
        }[split_name]

        items: List[Dict[str, object]] = []
        teacher_lookup: Dict[tuple[str, int], Dict[str, object]] = {}
        print(f"[{split_name}] Matching teacher embeddings...")
        for file_key, label in tqdm(teacher_labels.items()):
            teacher_embed = teacher_embeds.get(file_key)
            if teacher_embed is None:
                continue
            parsed = parse_teacher_key(str(file_key))
            if parsed is None:
                continue
            teacher_lookup[parsed] = {
                "label": int(label),
                "teacher_embed": np.asarray(teacher_embed, dtype=np.float32),
            }

        print(f"[{split_name}] Building ROI dataset...")
        teacher_dim = cfg.latent_dim
        matched_teacher_count = 0
        for (video_id, frame_idx), roi_path in tqdm(roi_map.items()):
            if video_id not in self.clip_set:
                continue
            teacher = teacher_lookup.get((video_id, frame_idx))
            teacher_valid = teacher is not None
            if teacher_valid:
                matched_teacher_count += 1
                teacher_embed = teacher["teacher_embed"]
                label = int(teacher["label"])
            else:
                teacher_embed = np.zeros((teacher_dim,), dtype=np.float32)
                label = -1
            items.append(
                {
                    "roi_path": roi_path,
                    "video_id": video_id,
                    "frame_idx": frame_idx,
                    "label": label,
                    "teacher_embed": teacher_embed,
                    "teacher_valid": teacher_valid,
                }
            )

        if max_samples > 0 and len(items) > max_samples:
            rng = np.random.default_rng(cfg.seed + {"train": 0, "val": 1, "test": 2}[split_name])
            idx = rng.choice(len(items), size=max_samples, replace=False)
            idx = np.sort(idx)
            items = [items[int(i)] for i in idx]

        if not items:
            raise RuntimeError(f"No ROI samples matched for split={split_name}.")

        self.items = items
        print(f"[{split_name}] ROI samples: {len(self.items)} | teacher matched: {matched_teacher_count}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.items[idx]
        image = read_image(str(item["roi_path"]), mode=ImageReadMode.RGB)
        image = letterbox_tensor(image, self.cfg.image_size, pad_value=0)
        return {
            "image": image,
            "teacher_embed": torch.from_numpy(item["teacher_embed"]),
            "teacher_valid": torch.tensor(1.0 if item["teacher_valid"] else 0.0, dtype=torch.float32),
            "label": torch.tensor(int(item["label"]), dtype=torch.long),
        }


class RoiAeTrainer:
    def __init__(self, cfg: Config, train_ds: RoiTeacherDataset, val_ds: RoiTeacherDataset, test_ds: RoiTeacherDataset):
        self.cfg = cfg
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_channels_last = self.device.type == "cuda" and cfg.channels_last
        self.model = LipAE(cfg.latent_dim, output_size=cfg.image_size).to(self.device)
        if self.use_channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)
        self.model, self.compile_enabled = maybe_enable_torch_compile(self.model, cfg.torch_compile, self.device)
        if cfg.torch_compile and not self.compile_enabled:
            print("torch_compile disabled for this run.")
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
        serializable = {k: str(v) if isinstance(v, Path) else v for k, v in payload.items()}
        self.config_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def _compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        images = batch["image"].to(self.device, non_blocking=True)
        if self.use_channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        teacher_embed = batch["teacher_embed"].to(self.device, non_blocking=True)
        teacher_valid = batch["teacher_valid"].to(self.device, non_blocking=True)
        z_v, recon = self.model(images)

        loss_l1 = F.l1_loss(recon, images)
        loss_mse = F.mse_loss(recon, images)
        if torch.count_nonzero(teacher_valid) > 0:
            z_v_n = F.normalize(z_v, dim=-1)
            teacher_n = F.normalize(teacher_embed, dim=-1)
            per_sample = 1.0 - (z_v_n * teacher_n).sum(dim=-1)
            loss_teacher = (per_sample * teacher_valid).sum() / teacher_valid.sum().clamp_min(1.0)
        else:
            loss_teacher = torch.zeros((), device=self.device, dtype=images.dtype)
        total = (
            self.cfg.lambda_recon_l1 * loss_l1
            + self.cfg.lambda_recon_mse * loss_mse
            + self.cfg.lambda_teacher * loss_teacher
        )
        return {
            "loss": total,
            "l1": loss_l1,
            "mse": loss_mse,
            "teacher": loss_teacher,
        }

    def _run_epoch(self, loader, train: bool, epoch: int) -> Dict[str, float]:
        self.model.train(train)
        totals = {"loss": 0.0, "l1": 0.0, "mse": 0.0, "teacher": 0.0}
        steps = 0

        pbar = tqdm(loader, desc=f"{'train' if train else 'val'} {epoch:03d}", leave=False)
        for batch in pbar:
            if train:
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                    losses = self._compute_loss(batch)
                self.scaler.scale(losses["loss"]).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                        losses = self._compute_loss(batch)

            for key in totals:
                totals[key] += float(losses[key].detach().cpu())
            steps += 1
            pbar.set_postfix({"loss": f"{totals['loss'] / steps:.4f}", "teacher": f"{totals['teacher'] / steps:.4f}"})

        return {key: value / max(steps, 1) for key, value in totals.items()}

    def _evaluate_split(self, dataset: RoiTeacherDataset, split_name: str) -> Dict[str, float]:
        loader = make_loader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            seed=self.cfg.seed,
            prefetch_factor=self.cfg.prefetch_factor,
        )
        return self._run_epoch(loader, train=False, epoch=0 if split_name == "test" else -1)

    def _save_preview(self, dataset: RoiTeacherDataset, out_path: Path) -> None:
        count = min(self.cfg.preview_count, len(dataset))
        batch = [dataset[i]["image"] for i in range(count)]
        x = torch.stack(batch, dim=0).to(self.device)
        if self.use_channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        self.model.eval()
        with torch.no_grad():
            _, recon = self.model(x)
        grid = make_grid(torch.cat([x.cpu(), recon.cpu()], dim=0), nrow=count, padding=2)
        save_image(grid, out_path)

    def _save_checkpoint(self, epoch: int, tag: str, metrics: Dict[str, float]) -> Path:
        payload = {
            "epoch": epoch,
            "metrics": metrics,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()},
            "vis": self.model.state_dict(),
        }
        ckpt_path = self.ckpt_dir / f"{tag}.pth"
        torch.save(payload, ckpt_path)
        return ckpt_path

    def _append_history(self, epoch: int, train_metrics: Dict[str, float], val_metrics: Dict[str, float]) -> None:
        fieldnames = [
            "epoch",
            "train_loss",
            "train_l1",
            "train_mse",
            "train_teacher",
            "val_loss",
            "val_l1",
            "val_mse",
            "val_teacher",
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
                    "train_l1": train_metrics["l1"],
                    "train_mse": train_metrics["mse"],
                    "train_teacher": train_metrics["teacher"],
                    "val_loss": val_metrics["loss"],
                    "val_l1": val_metrics["l1"],
                    "val_mse": val_metrics["mse"],
                    "val_teacher": val_metrics["teacher"],
                }
            )

    def train(self) -> None:
        train_loader = make_loader(
            self.train_ds,
            self.cfg.batch_size,
            True,
            self.cfg.num_workers,
            self.cfg.seed,
            prefetch_factor=self.cfg.prefetch_factor,
        )
        val_loader = make_loader(
            self.val_ds,
            self.cfg.batch_size,
            False,
            self.cfg.num_workers,
            self.cfg.seed + 1,
            prefetch_factor=self.cfg.prefetch_factor,
        )
        best_val = float("inf")
        best_path: Optional[Path] = None

        for epoch in range(1, self.cfg.epochs + 1):
            train_metrics = self._run_epoch(train_loader, train=True, epoch=epoch)
            val_metrics = self._run_epoch(val_loader, train=False, epoch=epoch)
            self._append_history(epoch, train_metrics, val_metrics)
            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
                f"val_l1={val_metrics['l1']:.4f} val_teacher={val_metrics['teacher']:.4f}"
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
        self.model.load_state_dict(best_ckpt["vis"])
        test_metrics = self._evaluate_split(self.test_ds, "test")
        (self.preview_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        self._save_preview(self.test_ds, self.preview_dir / "test_preview_best.png")
        print(
            f"Test | loss={test_metrics['loss']:.4f} "
            f"l1={test_metrics['l1']:.4f} mse={test_metrics['mse']:.4f} teacher={test_metrics['teacher']:.4f}"
        )


def print_runtime_config(cfg: Config) -> None:
    device_name, vram_gb = get_runtime_device_summary()
    resolved_workers = resolve_num_workers(cfg.num_workers)
    if vram_gb is None:
        print(f"Runtime device: {device_name}")
    else:
        print(f"Runtime device: {device_name} | VRAM={vram_gb:.1f} GB")
    print(
        f"batch_size={cfg.batch_size}, epochs={cfg.epochs}, image_size={cfg.image_size}, "
        f"num_workers={resolved_workers}, prefetch_factor={cfg.prefetch_factor}"
    )
    print(f"channels_last={cfg.channels_last}, torch_compile={cfg.torch_compile}")
    if vram_gb is not None and vram_gb <= 8.5 and cfg.batch_size > 160:
        print("Warning: batch_size > 160 may be unstable on 8 GB GPUs.")


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Train a teacher-aligned RGB ROI autoencoder.")
    parser.add_argument("--roi-root", type=Path, default=Config.roi_root)
    parser.add_argument("--teacher-label-path", type=Path, default=Config.teacher_label_path)
    parser.add_argument("--teacher-embed-path", type=Path, default=Config.teacher_embed_path)
    parser.add_argument("--split-path", type=Path, default=Config.split_path)
    parser.add_argument("--ckpt-dir", type=Path, default=Config.ckpt_dir)
    parser.add_argument("--preview-dir", type=Path, default=Config.preview_dir)
    parser.add_argument("--latent-dim", type=int, default=Config.latent_dim)
    parser.add_argument("--image-size", type=int, default=Config.image_size)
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
    parser.add_argument("--lambda-recon-l1", type=float, default=Config.lambda_recon_l1)
    parser.add_argument("--lambda-recon-mse", type=float, default=Config.lambda_recon_mse)
    parser.add_argument("--lambda-teacher", type=float, default=Config.lambda_teacher)
    parser.add_argument("--preview-count", type=int, default=Config.preview_count)
    parser.add_argument("--save-every", type=int, default=Config.save_every)
    parser.add_argument("--no-channels-last", action="store_true")
    parser.add_argument("--torch-compile", action="store_true")
    args = parser.parse_args()

    return Config(
        roi_root=args.roi_root,
        teacher_label_path=args.teacher_label_path,
        teacher_embed_path=args.teacher_embed_path,
        split_path=args.split_path,
        ckpt_dir=args.ckpt_dir,
        preview_dir=args.preview_dir,
        latent_dim=args.latent_dim,
        image_size=args.image_size,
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
        lambda_recon_l1=args.lambda_recon_l1,
        lambda_recon_mse=args.lambda_recon_mse,
        lambda_teacher=args.lambda_teacher,
        preview_count=args.preview_count,
        save_every=args.save_every,
        channels_last=not args.no_channels_last,
        torch_compile=args.torch_compile,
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
    train_ds = RoiTeacherDataset(cfg, "train", split)
    val_ds = RoiTeacherDataset(cfg, "val", split)
    test_ds = RoiTeacherDataset(cfg, "test", split)
    trainer = RoiAeTrainer(cfg, train_ds, val_ds, test_ds)
    trainer.train()


if __name__ == "__main__":
    main()
