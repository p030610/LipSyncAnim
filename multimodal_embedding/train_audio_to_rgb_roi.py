import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.Mapping_network import AudioProjector, LipAE
from multimodal_embedding.roi_av_utils import (
    LetterboxSquare,
    build_audio_map,
    build_roi_map,
    clip_membership,
    get_runtime_device_summary,
    load_or_create_clip_split,
    make_loader,
    parse_teacher_key,
    seed_everything,
)


def cosine_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    return 1.0 - (x * y).sum(dim=-1).mean()


class SymmetricSupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        z_a = F.normalize(z_a, dim=-1)
        z_b = F.normalize(z_b, dim=-1)
        logits_a2b = torch.matmul(z_a, z_b.T) / self.temperature
        logits_b2a = torch.matmul(z_b, z_a.T) / self.temperature
        mask = torch.eq(labels.view(-1, 1), labels.view(1, -1)).float().to(z_a.device)
        return 0.5 * (self._compute_loss(logits_a2b, mask) + self._compute_loss(logits_b2a, mask))

    @staticmethod
    def _compute_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()
        log_prob = logits - torch.log(torch.exp(logits).sum(dim=1, keepdim=True) + 1e-6)
        pos_count = torch.clamp(mask.sum(dim=1), min=1.0)
        return (-(mask * log_prob).sum(dim=1) / pos_count).mean()


@dataclass
class Config:
    root_dir: Path = PROJECT_ROOT
    roi_root: Path = PROJECT_ROOT / "data/processed/Image"
    aud_root: Path = PROJECT_ROOT / "data/processed/features_layer6"
    teacher_label_path: Path = PROJECT_ROOT / "data/processed/moco_landmark_out_teeth_overfit_k_64/final_all_labels.npy"
    teacher_embed_path: Path = PROJECT_ROOT / "data/processed/moco_landmark_out_teeth_overfit_k_64/final_all_embeds.npy"
    split_path: Path = PROJECT_ROOT / "data/splits/roi_av_clip_split_v1.json"
    roi_ae_checkpoint: Path = PROJECT_ROOT / "checkpoints/roi_rgb_ae_v1/checkpoint_best.pth"
    ckpt_dir: Path = PROJECT_ROOT / "checkpoints/audio_to_rgb_roi_v1"
    preview_dir: Path = PROJECT_ROOT / "outputs/audio_to_rgb_roi_v1"
    latent_dim: int = 768
    image_size: int = 96
    batch_size: int = 48
    num_workers: int = 0
    audio_align_epochs: int = 80
    joint_decoder_epochs: int = 20
    lr_aud: float = 1e-4
    lr_decoder: float = 5e-5
    weight_decay: float = 0.05
    temp: float = 0.1
    seed: int = 42
    val_ratio: float = 0.1
    test_ratio: float = 0.15
    overwrite_split: bool = False
    max_train_samples: int = 0
    max_val_samples: int = 0
    max_test_samples: int = 0
    video_to_audio_scale: float = 5.0 / 3.0
    lambda_rgb_l1: float = 1.0
    lambda_rgb_mse: float = 0.2
    lambda_pair: float = 0.5
    lambda_teacher: float = 0.5
    lambda_label: float = 0.5
    lambda_anchor: float = 0.5
    preview_count: int = 8
    save_every: int = 10


class AudioRoiTeacherDataset(torch.utils.data.Dataset):
    def __init__(self, cfg: Config, split_name: str, split: Dict[str, object]):
        self.cfg = cfg
        self.split_name = split_name
        self.clip_set = clip_membership(split, split_name)
        self.transform = transforms.Compose(
            [
                LetterboxSquare(cfg.image_size, pad_value=0),
                transforms.ToTensor(),
            ]
        )

        roi_map = build_roi_map(cfg.roi_root)
        audio_map = build_audio_map(cfg.aud_root)
        print(f"[{split_name}] ROI entries: {len(roi_map)} | audio feature files: {len(audio_map)}")

        teacher_labels = np.load(cfg.teacher_label_path, allow_pickle=True).item()
        teacher_embeds = np.load(cfg.teacher_embed_path, allow_pickle=True).item()
        max_samples = {
            "train": cfg.max_train_samples,
            "val": cfg.max_val_samples,
            "test": cfg.max_test_samples,
        }[split_name]

        items: List[Dict[str, object]] = []
        print(f"[{split_name}] Matching audio/ROI/teacher entries...")
        for file_key, label in tqdm(teacher_labels.items()):
            teacher_embed = teacher_embeds.get(file_key)
            if teacher_embed is None:
                continue
            parsed = parse_teacher_key(str(file_key))
            if parsed is None:
                continue
            video_id, frame_idx = parsed
            if video_id not in self.clip_set:
                continue
            roi_path = roi_map.get((video_id, frame_idx))
            aud_path = audio_map.get(video_id) or audio_map.get(f"{video_id}_c")
            if roi_path is None or aud_path is None:
                continue
            items.append(
                {
                    "roi_path": roi_path,
                    "audio_path": aud_path,
                    "video_id": video_id,
                    "frame_idx": frame_idx,
                    "label": int(label),
                    "teacher_embed": np.asarray(teacher_embed, dtype=np.float32),
                }
            )

        if max_samples > 0 and len(items) > max_samples:
            rng = np.random.default_rng(cfg.seed + {"train": 0, "val": 1, "test": 2}[split_name])
            idx = rng.choice(len(items), size=max_samples, replace=False)
            idx = np.sort(idx)
            items = [items[int(i)] for i in idx]

        if not items:
            raise RuntimeError(f"No audio/ROI samples matched for split={split_name}.")

        self.items = items
        print(f"[{split_name}] Matched samples: {len(self.items)}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.items[idx]
        image = self.transform(Image.open(item["roi_path"]).convert("RGB"))
        audio_feat = np.load(item["audio_path"]).astype(np.float32)
        pos = min(int(int(item["frame_idx"]) * self.cfg.video_to_audio_scale), len(audio_feat) - 1)
        audio_vec = audio_feat[pos]
        return {
            "image": image,
            "audio_feat": torch.from_numpy(audio_vec),
            "teacher_embed": torch.from_numpy(item["teacher_embed"]),
            "label": torch.tensor(int(item["label"]), dtype=torch.long),
        }


class AudioToRoiTrainer:
    def __init__(self, cfg: Config, train_ds: AudioRoiTeacherDataset, val_ds: AudioRoiTeacherDataset, test_ds: AudioRoiTeacherDataset):
        self.cfg = cfg
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.vis_model = LipAE(cfg.latent_dim).to(self.device)
        self.aud_projector = AudioProjector(cfg.latent_dim).to(self.device)
        self.supcon = SymmetricSupConLoss(cfg.temp).to(self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")

        self.ckpt_dir = cfg.ckpt_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir = cfg.preview_dir
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.ckpt_dir / "train_history.csv"
        self.config_path = self.ckpt_dir / "config.json"

        self._load_visual_autoencoder()
        self._save_config()

    def _save_config(self) -> None:
        payload = asdict(self.cfg)
        serializable = {k: str(v) if isinstance(v, Path) else v for k, v in payload.items()}
        self.config_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def _load_visual_autoencoder(self) -> None:
        if not self.cfg.roi_ae_checkpoint.exists():
            raise FileNotFoundError(f"ROI AE checkpoint not found: {self.cfg.roi_ae_checkpoint}")
        ckpt = torch.load(self.cfg.roi_ae_checkpoint, map_location=self.device)
        vis_state = ckpt.get("vis") or ckpt.get("model") or ckpt.get("state_dict")
        if vis_state is None:
            raise KeyError(f"Unexpected ROI AE checkpoint keys: {sorted(ckpt.keys())}")
        self.vis_model.load_state_dict(vis_state)

    def _set_stage(self, stage_name: str) -> torch.optim.Optimizer:
        for param in self.vis_model.parameters():
            param.requires_grad = False
        for param in self.aud_projector.parameters():
            param.requires_grad = True

        if stage_name == "align_audio":
            params = [{"params": self.aud_projector.parameters(), "lr": self.cfg.lr_aud}]
        elif stage_name == "joint_decoder":
            for param in self.vis_model.decoder.parameters():
                param.requires_grad = True
            params = [
                {"params": self.aud_projector.parameters(), "lr": self.cfg.lr_aud},
                {"params": self.vis_model.decoder.parameters(), "lr": self.cfg.lr_decoder},
            ]
        else:
            raise ValueError(f"Unknown stage: {stage_name}")

        return torch.optim.AdamW(params, weight_decay=self.cfg.weight_decay)

    def _compute_losses(self, batch: Dict[str, torch.Tensor], stage_name: str) -> Dict[str, torch.Tensor]:
        images = batch["image"].to(self.device, non_blocking=True)
        audio_feat = batch["audio_feat"].to(self.device, non_blocking=True)
        teacher_embed = batch["teacher_embed"].to(self.device, non_blocking=True)
        labels = batch["label"].to(self.device, non_blocking=True)

        teacher_embed = F.normalize(teacher_embed, dim=-1)

        with torch.no_grad():
            z_v = self.vis_model.encoder(images)

        z_a = self.aud_projector(audio_feat)
        recon_a = self.vis_model.decoder(z_a)

        loss_rgb_l1 = F.l1_loss(recon_a, images)
        loss_rgb_mse = F.mse_loss(recon_a, images)
        loss_pair = cosine_distance(z_a, z_v)
        loss_teacher = cosine_distance(z_a, teacher_embed)
        loss_label = self.supcon(z_a, z_v.detach(), labels)

        total = (
            self.cfg.lambda_rgb_l1 * loss_rgb_l1
            + self.cfg.lambda_rgb_mse * loss_rgb_mse
            + self.cfg.lambda_pair * loss_pair
            + self.cfg.lambda_teacher * loss_teacher
            + self.cfg.lambda_label * loss_label
        )

        loss_anchor = torch.tensor(0.0, device=self.device)
        if stage_name == "joint_decoder":
            recon_v = self.vis_model.decoder(z_v.detach())
            loss_anchor = F.l1_loss(recon_v, images)
            total = total + self.cfg.lambda_anchor * loss_anchor

        return {
            "loss": total,
            "rgb_l1": loss_rgb_l1,
            "rgb_mse": loss_rgb_mse,
            "pair": loss_pair,
            "teacher": loss_teacher,
            "label": loss_label,
            "anchor": loss_anchor,
        }

    def _run_epoch(self, loader, optimizer, stage_name: str, train: bool, epoch: int) -> Dict[str, float]:
        self.vis_model.encoder.eval()
        self.vis_model.decoder.train(train and stage_name == "joint_decoder")
        self.aud_projector.train(train)

        totals = {"loss": 0.0, "rgb_l1": 0.0, "rgb_mse": 0.0, "pair": 0.0, "teacher": 0.0, "label": 0.0, "anchor": 0.0}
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
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                        losses = self._compute_losses(batch, stage_name)

            for key in totals:
                totals[key] += float(losses[key].detach().cpu())
            steps += 1
            pbar.set_postfix({"loss": f"{totals['loss'] / steps:.4f}", "rgb_l1": f"{totals['rgb_l1'] / steps:.4f}"})

        metrics = {key: value / max(steps, 1) for key, value in totals.items()}
        metrics["psnr"] = self._psnr_from_mse(metrics["rgb_mse"])
        return metrics

    @staticmethod
    def _psnr_from_mse(mse: float) -> float:
        mse = max(mse, 1e-8)
        return 10.0 * math.log10(1.0 / mse)

    def _append_history(self, global_epoch: int, stage_name: str, train_metrics: Dict[str, float], val_metrics: Dict[str, float]) -> None:
        fieldnames = [
            "global_epoch",
            "stage",
            "train_loss",
            "train_rgb_l1",
            "train_rgb_mse",
            "train_pair",
            "train_teacher",
            "train_label",
            "train_anchor",
            "train_psnr",
            "val_loss",
            "val_rgb_l1",
            "val_rgb_mse",
            "val_pair",
            "val_teacher",
            "val_label",
            "val_anchor",
            "val_psnr",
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
                    "train_pair": train_metrics["pair"],
                    "train_teacher": train_metrics["teacher"],
                    "train_label": train_metrics["label"],
                    "train_anchor": train_metrics["anchor"],
                    "train_psnr": train_metrics["psnr"],
                    "val_loss": val_metrics["loss"],
                    "val_rgb_l1": val_metrics["rgb_l1"],
                    "val_rgb_mse": val_metrics["rgb_mse"],
                    "val_pair": val_metrics["pair"],
                    "val_teacher": val_metrics["teacher"],
                    "val_label": val_metrics["label"],
                    "val_anchor": val_metrics["anchor"],
                    "val_psnr": val_metrics["psnr"],
                }
            )

    def _save_checkpoint(self, tag: str, global_epoch: int, stage_name: str, metrics: Dict[str, float]) -> Path:
        payload = {
            "global_epoch": global_epoch,
            "stage": stage_name,
            "metrics": metrics,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()},
            "vis": self.vis_model.state_dict(),
            "aud": self.aud_projector.state_dict(),
        }
        path = self.ckpt_dir / f"{tag}.pth"
        torch.save(payload, path)
        return path

    def _save_preview(self, dataset: AudioRoiTeacherDataset, out_path: Path) -> None:
        count = min(self.cfg.preview_count, len(dataset))
        items = [dataset[i] for i in range(count)]
        images = torch.stack([it["image"] for it in items], dim=0).to(self.device)
        audios = torch.stack([it["audio_feat"] for it in items], dim=0).to(self.device)

        self.vis_model.eval()
        self.aud_projector.eval()
        with torch.no_grad():
            z_v = self.vis_model.encoder(images)
            recon_v = self.vis_model.decoder(z_v)
            z_a = self.aud_projector(audios)
            recon_a = self.vis_model.decoder(z_a)

        grid = make_grid(torch.cat([images.cpu(), recon_v.cpu(), recon_a.cpu()], dim=0), nrow=count, padding=2)
        save_image(grid, out_path)

    def _evaluate_test(self, best_path: Path) -> Dict[str, float]:
        ckpt = torch.load(best_path, map_location=self.device)
        self.vis_model.load_state_dict(ckpt["vis"])
        self.aud_projector.load_state_dict(ckpt["aud"])
        test_loader = make_loader(self.test_ds, self.cfg.batch_size, False, self.cfg.num_workers, self.cfg.seed + 9)
        return self._run_epoch(test_loader, optimizer=None, stage_name="joint_decoder", train=False, epoch=0)

    def train(self) -> None:
        stage_plan = [
            ("align_audio", self.cfg.audio_align_epochs),
            ("joint_decoder", self.cfg.joint_decoder_epochs),
        ]
        global_epoch = 0
        best_val = float("inf")
        best_path: Optional[Path] = None

        for stage_name, epochs in stage_plan:
            if epochs <= 0:
                continue
            optimizer = self._set_stage(stage_name)
            train_loader = make_loader(self.train_ds, self.cfg.batch_size, True, self.cfg.num_workers, self.cfg.seed + global_epoch)
            val_loader = make_loader(self.val_ds, self.cfg.batch_size, False, self.cfg.num_workers, self.cfg.seed + global_epoch + 1)
            print(f"Starting stage `{stage_name}` for {epochs} epochs")

            for stage_epoch in range(1, epochs + 1):
                global_epoch += 1
                train_metrics = self._run_epoch(train_loader, optimizer, stage_name, train=True, epoch=global_epoch)
                val_metrics = self._run_epoch(val_loader, optimizer, stage_name, train=False, epoch=global_epoch)
                self._append_history(global_epoch, stage_name, train_metrics, val_metrics)
                print(
                    f"Epoch {global_epoch:03d} | stage={stage_name} "
                    f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
                    f"val_l1={val_metrics['rgb_l1']:.4f} val_psnr={val_metrics['psnr']:.2f}"
                )

                if val_metrics["loss"] < best_val:
                    best_val = val_metrics["loss"]
                    best_path = self._save_checkpoint("checkpoint_best", global_epoch, stage_name, val_metrics)
                    self._save_preview(self.val_ds, self.preview_dir / "val_preview_best.png")

                if stage_epoch % self.cfg.save_every == 0 or stage_epoch == epochs:
                    self._save_checkpoint(f"{stage_name}_e{stage_epoch:03d}_g{global_epoch:03d}", global_epoch, stage_name, val_metrics)
                    self._save_preview(self.val_ds, self.preview_dir / f"val_preview_{stage_name}_g{global_epoch:03d}.png")

        if best_path is None:
            raise RuntimeError("Best checkpoint was not saved.")

        test_metrics = self._evaluate_test(best_path)
        (self.preview_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        self._save_preview(self.test_ds, self.preview_dir / "test_preview_best.png")
        print(
            f"Test | loss={test_metrics['loss']:.4f} "
            f"l1={test_metrics['rgb_l1']:.4f} mse={test_metrics['rgb_mse']:.4f} psnr={test_metrics['psnr']:.2f}"
        )


def print_runtime_config(cfg: Config) -> None:
    device_name, vram_gb = get_runtime_device_summary()
    if vram_gb is None:
        print(f"Runtime device: {device_name}")
    else:
        print(f"Runtime device: {device_name} | VRAM={vram_gb:.1f} GB")
    print(
        f"batch_size={cfg.batch_size}, audio_align_epochs={cfg.audio_align_epochs}, "
        f"joint_decoder_epochs={cfg.joint_decoder_epochs}, image_size={cfg.image_size}"
    )
    if vram_gb is not None and vram_gb <= 8.5 and cfg.batch_size > 48:
        print("Warning: batch_size > 48 may be unstable on RTX 3060 Ti class GPUs.")


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Train audio-to-RGB ROI reconstruction with a teacher-aligned latent space.")
    parser.add_argument("--roi-root", type=Path, default=Config.roi_root)
    parser.add_argument("--aud-root", type=Path, default=Config.aud_root)
    parser.add_argument("--teacher-label-path", type=Path, default=Config.teacher_label_path)
    parser.add_argument("--teacher-embed-path", type=Path, default=Config.teacher_embed_path)
    parser.add_argument("--split-path", type=Path, default=Config.split_path)
    parser.add_argument("--roi-ae-checkpoint", type=Path, default=Config.roi_ae_checkpoint)
    parser.add_argument("--ckpt-dir", type=Path, default=Config.ckpt_dir)
    parser.add_argument("--preview-dir", type=Path, default=Config.preview_dir)
    parser.add_argument("--latent-dim", type=int, default=Config.latent_dim)
    parser.add_argument("--image-size", type=int, default=Config.image_size)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--num-workers", type=int, default=Config.num_workers)
    parser.add_argument("--audio-align-epochs", type=int, default=Config.audio_align_epochs)
    parser.add_argument("--joint-decoder-epochs", type=int, default=Config.joint_decoder_epochs)
    parser.add_argument("--lr-aud", type=float, default=Config.lr_aud)
    parser.add_argument("--lr-decoder", type=float, default=Config.lr_decoder)
    parser.add_argument("--weight-decay", type=float, default=Config.weight_decay)
    parser.add_argument("--temp", type=float, default=Config.temp)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--val-ratio", type=float, default=Config.val_ratio)
    parser.add_argument("--test-ratio", type=float, default=Config.test_ratio)
    parser.add_argument("--overwrite-split", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=Config.max_train_samples)
    parser.add_argument("--max-val-samples", type=int, default=Config.max_val_samples)
    parser.add_argument("--max-test-samples", type=int, default=Config.max_test_samples)
    parser.add_argument("--video-to-audio-scale", type=float, default=Config.video_to_audio_scale)
    parser.add_argument("--lambda-rgb-l1", type=float, default=Config.lambda_rgb_l1)
    parser.add_argument("--lambda-rgb-mse", type=float, default=Config.lambda_rgb_mse)
    parser.add_argument("--lambda-pair", type=float, default=Config.lambda_pair)
    parser.add_argument("--lambda-teacher", type=float, default=Config.lambda_teacher)
    parser.add_argument("--lambda-label", type=float, default=Config.lambda_label)
    parser.add_argument("--lambda-anchor", type=float, default=Config.lambda_anchor)
    parser.add_argument("--preview-count", type=int, default=Config.preview_count)
    parser.add_argument("--save-every", type=int, default=Config.save_every)
    args = parser.parse_args()

    return Config(
        roi_root=args.roi_root,
        aud_root=args.aud_root,
        teacher_label_path=args.teacher_label_path,
        teacher_embed_path=args.teacher_embed_path,
        split_path=args.split_path,
        roi_ae_checkpoint=args.roi_ae_checkpoint,
        ckpt_dir=args.ckpt_dir,
        preview_dir=args.preview_dir,
        latent_dim=args.latent_dim,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        audio_align_epochs=args.audio_align_epochs,
        joint_decoder_epochs=args.joint_decoder_epochs,
        lr_aud=args.lr_aud,
        lr_decoder=args.lr_decoder,
        weight_decay=args.weight_decay,
        temp=args.temp,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        overwrite_split=args.overwrite_split,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        video_to_audio_scale=args.video_to_audio_scale,
        lambda_rgb_l1=args.lambda_rgb_l1,
        lambda_rgb_mse=args.lambda_rgb_mse,
        lambda_pair=args.lambda_pair,
        lambda_teacher=args.lambda_teacher,
        lambda_label=args.lambda_label,
        lambda_anchor=args.lambda_anchor,
        preview_count=args.preview_count,
        save_every=args.save_every,
    )


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    print_runtime_config(cfg)
    split = load_or_create_clip_split(
        roi_root=cfg.roi_root,
        split_path=cfg.split_path,
        seed=cfg.seed,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        overwrite=cfg.overwrite_split,
    )
    train_ds = AudioRoiTeacherDataset(cfg, "train", split)
    val_ds = AudioRoiTeacherDataset(cfg, "val", split)
    test_ds = AudioRoiTeacherDataset(cfg, "test", split)
    trainer = AudioToRoiTrainer(cfg, train_ds, val_ds, test_ds)
    trainer.train()


if __name__ == "__main__":
    main()
