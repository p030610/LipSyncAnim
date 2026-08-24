import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.Mapping_network import AudioProjector, LipAE
from multimodal_embedding.roi_av_utils import resolve_default_teacher_artifact_path


PAT_IMG = re.compile(
    r"""[\\/]
        (?P<video>P(?P<sub>\d+)_(?P<clip>\d+))
        [\\/]
        crop_f(?P<frame>\d+)_p(?P<p>\d+)_mask\.jpg$
    """,
    re.VERBOSE | re.IGNORECASE,
)
PAT_VID = re.compile(r"(?<![A-Za-z0-9])P(\d+_\d+)(?![A-Za-z0-9])")
PAT_FRM = re.compile(r"(?:^|[\\/ _-])f(\d+)(?!\d)")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def get_runtime_device_summary() -> Tuple[str, Optional[float]]:
    if not torch.cuda.is_available():
        return "CPU", None
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / float(1024**3)
    return props.name, vram_gb


def build_image_map(img_root: Path) -> Dict[Tuple[str, int], Path]:
    img_map: Dict[Tuple[str, int], Path] = {}
    for path in img_root.rglob("*.jpg"):
        match = PAT_IMG.search(str(path))
        if match is None:
            continue
        video_id = match.group("video")
        frame_idx = int(match.group("frame"))
        img_map[(video_id, frame_idx)] = path
    return img_map


def resolve_audio_map(audio_root: Path) -> Dict[str, Path]:
    audio_map: Dict[str, Path] = {}
    for path in audio_root.rglob("*.npy"):
        audio_map[path.stem] = path
    return audio_map


def parse_teacher_key(file_key: str) -> Optional[Tuple[str, int]]:
    video_match = PAT_VID.search(file_key)
    frame_match = PAT_FRM.search(file_key)
    if video_match is None or frame_match is None:
        return None
    return f"P{video_match.group(1)}", int(frame_match.group(1))


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
    return DataLoader(**kwargs)


@dataclass
class Config:
    root_dir: Path = PROJECT_ROOT
    img_root: Path = PROJECT_ROOT / "data/processed/image_landmarks"
    aud_root: Path = PROJECT_ROOT / "data/processed/features_layer6"
    teacher_label_path: Path = resolve_default_teacher_artifact_path("final_all_labels.npy")
    teacher_embed_path: Path = resolve_default_teacher_artifact_path("final_all_embeds.npy")
    ckpt_dir: Path = PROJECT_ROOT / "checkpoints/collab_v23_viseme_teacher"
    batch_size: int = 64
    num_workers: int = 0
    latent_dim: int = 768
    seed: int = 42
    max_samples: int = 0
    image_size: int = 96
    video_to_audio_scale: float = 5.0 / 3.0
    warmup_visual_epochs: int = 20
    align_audio_epochs: int = 80
    joint_epochs: int = 40
    lr_vis: float = 1e-4
    lr_aud: float = 1e-4
    weight_decay: float = 0.05
    temp: float = 0.1
    lambda_recon: float = 0.3
    lambda_vis_teacher: float = 1.0
    lambda_label: float = 1.0
    lambda_centroid: float = 0.7
    lambda_pair: float = 0.1
    save_every: int = 10


def print_runtime_config(cfg: Config) -> None:
    device_name, vram_gb = get_runtime_device_summary()
    if vram_gb is None:
        print(f"Runtime device: {device_name}")
        print(f"Configured batch_size={cfg.batch_size}, num_workers={cfg.num_workers}")
        return

    print(f"Runtime device: {device_name} | VRAM={vram_gb:.1f} GB")
    print(f"Configured batch_size={cfg.batch_size}, num_workers={cfg.num_workers}")
    if vram_gb <= 8.5 and cfg.batch_size > 64:
        print("Warning: batch_size > 64 may trigger CUDA OOM on an 8 GB class GPU.")
    elif vram_gb <= 8.5 and cfg.batch_size < 48:
        print("Note: batch_size < 48 is safe, but GPU utilization may be lower than necessary on RTX 3060 Ti.")


class JointTeacherDataset(Dataset):
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.transform = transforms.Compose(
            [
                transforms.Resize((cfg.image_size, cfg.image_size)),
                transforms.ToTensor(),
            ]
        )

        print("Building image map...")
        img_map = build_image_map(cfg.img_root)
        print(f"Image entries: {len(img_map)}")

        print("Scanning audio features...")
        audio_map = resolve_audio_map(cfg.aud_root)
        print(f"Audio entries: {len(audio_map)}")

        if not cfg.teacher_label_path.exists():
            raise FileNotFoundError(f"teacher label file not found: {cfg.teacher_label_path}")
        if not cfg.teacher_embed_path.exists():
            raise FileNotFoundError(f"teacher embed file not found: {cfg.teacher_embed_path}")

        teacher_labels = np.load(cfg.teacher_label_path, allow_pickle=True).item()
        teacher_embeds = np.load(cfg.teacher_embed_path, allow_pickle=True).item()

        matched_items: List[Dict[str, object]] = []
        label_to_embeds: Dict[int, List[np.ndarray]] = defaultdict(list)

        print("Matching teacher artifacts to image/audio files...")
        for file_key, label in tqdm(teacher_labels.items()):
            teacher_embed = teacher_embeds.get(file_key)
            if teacher_embed is None:
                continue

            parsed = parse_teacher_key(file_key)
            if parsed is None:
                continue
            video_id, frame_idx = parsed

            img_path = img_map.get((video_id, frame_idx))
            aud_path = audio_map.get(video_id) or audio_map.get(f"{video_id}_c")
            if img_path is None or aud_path is None:
                continue

            teacher_embed = np.asarray(teacher_embed, dtype=np.float32)
            matched_items.append(
                {
                    "teacher_key": file_key,
                    "img_path": img_path,
                    "audio_path": aud_path,
                    "frame_idx": frame_idx,
                    "label": int(label),
                    "teacher_embed": teacher_embed,
                }
            )
            label_to_embeds[int(label)].append(teacher_embed)

        if cfg.max_samples > 0 and len(matched_items) > cfg.max_samples:
            rng = np.random.default_rng(cfg.seed)
            indices = rng.choice(len(matched_items), size=cfg.max_samples, replace=False)
            indices = np.sort(indices)
            matched_items = [matched_items[int(i)] for i in indices]

        if not matched_items:
            raise RuntimeError("No matched image/audio/teacher samples found.")

        self.centroids = self._build_centroids(label_to_embeds)
        self.data_items = matched_items
        self.labels = sorted(self.centroids.keys())
        print(f"Matched samples: {len(self.data_items)} | Labels: {len(self.labels)}")

    @staticmethod
    def _build_centroids(label_to_embeds: Dict[int, List[np.ndarray]]) -> Dict[int, np.ndarray]:
        centroids: Dict[int, np.ndarray] = {}
        for label, embeds in label_to_embeds.items():
            stack = np.stack(embeds, axis=0)
            stack = stack / np.linalg.norm(stack, axis=1, keepdims=True).clip(min=1e-6)
            centroid = stack.mean(axis=0)
            centroid = centroid / np.linalg.norm(centroid).clip(min=1e-6)
            centroids[label] = centroid.astype(np.float32)
        return centroids

    def __len__(self) -> int:
        return len(self.data_items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data_items[idx]
        image = self.transform(Image.open(item["img_path"]).convert("RGB"))
        audio_feat = np.load(item["audio_path"]).astype(np.float32)
        pos = min(int(int(item["frame_idx"]) * self.cfg.video_to_audio_scale), len(audio_feat) - 1)
        audio_vec = audio_feat[pos]
        teacher_embed = item["teacher_embed"]
        centroid = self.centroids[int(item["label"])]
        return {
            "image": image,
            "audio_feat": torch.from_numpy(audio_vec),
            "teacher_embed": torch.from_numpy(teacher_embed),
            "centroid_embed": torch.from_numpy(centroid),
            "label": torch.tensor(int(item["label"]), dtype=torch.long),
        }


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


def cosine_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    return 1.0 - (x * y).sum(dim=-1).mean()


class StageTrainer:
    def __init__(self, cfg: Config, dataset: JointTeacherDataset):
        self.cfg = cfg
        self.dataset = dataset
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vis_model = LipAE(cfg.latent_dim).to(self.device)
        self.aud_projector = AudioProjector(cfg.latent_dim).to(self.device)
        self.supcon = SymmetricSupConLoss(cfg.temp).to(self.device)
        self.recon = nn.MSELoss()
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda")
        self.ckpt_dir = cfg.ckpt_dir
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.ckpt_dir / "train_history.csv"
        self.config_path = self.ckpt_dir / "config.json"
        self._write_config()

    def _write_config(self) -> None:
        payload = asdict(self.cfg)
        serializable = {k: str(v) if isinstance(v, Path) else v for k, v in payload.items()}
        self.config_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def _set_requires_grad(self, module: nn.Module, flag: bool) -> None:
        for param in module.parameters():
            param.requires_grad = flag

    def _make_optimizer(self, stage_name: str) -> torch.optim.Optimizer:
        if stage_name == "warmup_visual":
            self._set_requires_grad(self.vis_model, True)
            self._set_requires_grad(self.aud_projector, False)
            params = [{"params": self.vis_model.parameters(), "lr": self.cfg.lr_vis}]
        elif stage_name == "align_audio":
            self._set_requires_grad(self.vis_model, False)
            self._set_requires_grad(self.aud_projector, True)
            params = [{"params": self.aud_projector.parameters(), "lr": self.cfg.lr_aud}]
        elif stage_name == "joint":
            self._set_requires_grad(self.vis_model, True)
            self._set_requires_grad(self.aud_projector, True)
            params = [
                {"params": self.vis_model.parameters(), "lr": self.cfg.lr_vis},
                {"params": self.aud_projector.parameters(), "lr": self.cfg.lr_aud},
            ]
        else:
            raise ValueError(f"unknown stage: {stage_name}")
        return torch.optim.AdamW(params, weight_decay=self.cfg.weight_decay)

    def _forward_visual(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_v, recon_img = self.vis_model(images)
        return z_v, recon_img

    def _stage_loss(
        self,
        stage_name: str,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        images = batch["image"].to(self.device, non_blocking=True)
        audio_feat = batch["audio_feat"].to(self.device, non_blocking=True)
        teacher_embed = batch["teacher_embed"].to(self.device, non_blocking=True)
        centroid_embed = batch["centroid_embed"].to(self.device, non_blocking=True)
        labels = batch["label"].to(self.device, non_blocking=True)

        teacher_embed = F.normalize(teacher_embed, dim=-1)
        centroid_embed = F.normalize(centroid_embed, dim=-1)

        metrics: Dict[str, float] = {}
        total_loss = torch.tensor(0.0, device=self.device)

        if stage_name == "warmup_visual":
            z_v, recon_img = self._forward_visual(images)
            loss_vis_teacher = cosine_distance(z_v, teacher_embed)
            loss_recon = self.recon(recon_img, images)
            total_loss = self.cfg.lambda_vis_teacher * loss_vis_teacher + self.cfg.lambda_recon * loss_recon
            metrics["vis_teacher"] = float(loss_vis_teacher.detach().cpu())
            metrics["recon"] = float(loss_recon.detach().cpu())
            return total_loss, metrics

        z_a = self.aud_projector(audio_feat)
        metrics["audio_norm"] = float(F.normalize(z_a, dim=-1).norm(dim=-1).mean().detach().cpu())

        if stage_name == "align_audio":
            loss_label = self.supcon(z_a, teacher_embed, labels)
            loss_centroid = cosine_distance(z_a, centroid_embed)
            total_loss = self.cfg.lambda_label * loss_label + self.cfg.lambda_centroid * loss_centroid
            metrics["label"] = float(loss_label.detach().cpu())
            metrics["centroid"] = float(loss_centroid.detach().cpu())
            return total_loss, metrics

        z_v, recon_img = self._forward_visual(images)
        loss_label = self.supcon(z_a, z_v, labels)
        loss_centroid = 0.5 * (cosine_distance(z_a, centroid_embed) + cosine_distance(z_v, centroid_embed))
        loss_pair = cosine_distance(z_a, z_v)
        loss_vis_teacher = cosine_distance(z_v, teacher_embed)
        loss_recon = self.recon(recon_img, images)
        total_loss = (
            self.cfg.lambda_label * loss_label
            + self.cfg.lambda_centroid * loss_centroid
            + self.cfg.lambda_pair * loss_pair
            + self.cfg.lambda_vis_teacher * loss_vis_teacher
            + self.cfg.lambda_recon * loss_recon
        )
        metrics["label"] = float(loss_label.detach().cpu())
        metrics["centroid"] = float(loss_centroid.detach().cpu())
        metrics["pair"] = float(loss_pair.detach().cpu())
        metrics["vis_teacher"] = float(loss_vis_teacher.detach().cpu())
        metrics["recon"] = float(loss_recon.detach().cpu())
        return total_loss, metrics

    def train(self) -> None:
        stage_plan = [
            ("warmup_visual", self.cfg.warmup_visual_epochs),
            ("align_audio", self.cfg.align_audio_epochs),
            ("joint", self.cfg.joint_epochs),
        ]
        history_rows: List[Dict[str, object]] = []
        global_epoch = 0

        for stage_name, stage_epochs in stage_plan:
            if stage_epochs <= 0:
                continue
            optimizer = self._make_optimizer(stage_name)
            loader = make_loader(
                self.dataset,
                batch_size=self.cfg.batch_size,
                shuffle=True,
                num_workers=self.cfg.num_workers,
                seed=self.cfg.seed + global_epoch,
            )
            print(f"Starting stage `{stage_name}` for {stage_epochs} epochs")

            for stage_epoch in range(1, stage_epochs + 1):
                global_epoch += 1
                self.vis_model.train(self._module_train_mode("vis_model"))
                self.aud_projector.train(self._module_train_mode("aud_projector"))
                totals: Dict[str, float] = defaultdict(float)
                steps = 0

                pbar = tqdm(loader, desc=f"{stage_name} {stage_epoch}/{stage_epochs}", leave=False)
                for batch in pbar:
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                        loss, metrics = self._stage_loss(stage_name, batch)
                    self.scaler.scale(loss).backward()
                    self.scaler.step(optimizer)
                    self.scaler.update()

                    totals["loss"] += float(loss.detach().cpu())
                    for key, value in metrics.items():
                        totals[key] += value
                    steps += 1

                    postfix = {"loss": f"{totals['loss'] / steps:.4f}"}
                    if "label" in totals:
                        postfix["label"] = f"{totals['label'] / steps:.4f}"
                    if "centroid" in totals:
                        postfix["centroid"] = f"{totals['centroid'] / steps:.4f}"
                    if "pair" in totals:
                        postfix["pair"] = f"{totals['pair'] / steps:.4f}"
                    pbar.set_postfix(postfix)

                row: Dict[str, object] = {
                    "global_epoch": global_epoch,
                    "stage": stage_name,
                    "stage_epoch": stage_epoch,
                    "loss": totals["loss"] / max(steps, 1),
                }
                for key, value in totals.items():
                    if key == "loss":
                        continue
                    row[key] = value / max(steps, 1)
                history_rows.append(row)
                self._append_history(row)
                print(self._format_row(row))

                if stage_epoch % self.cfg.save_every == 0 or stage_epoch == stage_epochs:
                    self._save_checkpoint(stage_name, stage_epoch, global_epoch)

        self._save_checkpoint("final", 0, global_epoch)
        print(f"Training complete. Checkpoints saved to {self.ckpt_dir}")

    def _append_history(self, row: Dict[str, object]) -> None:
        fieldnames = ["global_epoch", "stage", "stage_epoch", "loss", "label", "centroid", "pair", "vis_teacher", "recon", "audio_norm"]
        exists = self.history_path.exists()
        with self.history_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def _save_checkpoint(self, stage_name: str, stage_epoch: int, global_epoch: int) -> None:
        payload = {
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.cfg).items()},
            "stage": stage_name,
            "stage_epoch": stage_epoch,
            "global_epoch": global_epoch,
            "vis": self.vis_model.state_dict(),
            "aud": self.aud_projector.state_dict(),
        }
        name = f"{stage_name}_e{stage_epoch:03d}_g{global_epoch:03d}.pth" if stage_name != "final" else "checkpoint_final.pth"
        torch.save(payload, self.ckpt_dir / name)

    def _module_train_mode(self, module_name: str) -> bool:
        if module_name == "vis_model":
            return any(param.requires_grad for param in self.vis_model.parameters())
        if module_name == "aud_projector":
            return any(param.requires_grad for param in self.aud_projector.parameters())
        raise ValueError(module_name)

    @staticmethod
    def _format_row(row: Dict[str, object]) -> str:
        ordered = ["loss", "label", "centroid", "pair", "vis_teacher", "recon", "audio_norm"]
        pieces = [f"Epoch {int(row['global_epoch']):03d}", f"stage={row['stage']}"]
        for key in ordered:
            if key in row and row[key] is not None:
                pieces.append(f"{key}={float(row[key]):.4f}")
        return " | ".join(pieces)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Train cross-modal embedding with a viseme teacher.")
    parser.add_argument("--img-root", type=Path, default=Config.img_root)
    parser.add_argument("--aud-root", type=Path, default=Config.aud_root)
    parser.add_argument("--teacher-label-path", type=Path, default=Config.teacher_label_path)
    parser.add_argument("--teacher-embed-path", type=Path, default=Config.teacher_embed_path)
    parser.add_argument("--ckpt-dir", type=Path, default=Config.ckpt_dir)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--num-workers", type=int, default=Config.num_workers)
    parser.add_argument("--max-samples", type=int, default=Config.max_samples)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--warmup-visual-epochs", type=int, default=Config.warmup_visual_epochs)
    parser.add_argument("--align-audio-epochs", type=int, default=Config.align_audio_epochs)
    parser.add_argument("--joint-epochs", type=int, default=Config.joint_epochs)
    parser.add_argument("--lr-vis", type=float, default=Config.lr_vis)
    parser.add_argument("--lr-aud", type=float, default=Config.lr_aud)
    parser.add_argument("--weight-decay", type=float, default=Config.weight_decay)
    parser.add_argument("--temp", type=float, default=Config.temp)
    parser.add_argument("--lambda-recon", type=float, default=Config.lambda_recon)
    parser.add_argument("--lambda-vis-teacher", type=float, default=Config.lambda_vis_teacher)
    parser.add_argument("--lambda-label", type=float, default=Config.lambda_label)
    parser.add_argument("--lambda-centroid", type=float, default=Config.lambda_centroid)
    parser.add_argument("--lambda-pair", type=float, default=Config.lambda_pair)
    parser.add_argument("--save-every", type=int, default=Config.save_every)
    parser.add_argument("--video-to-audio-scale", type=float, default=Config.video_to_audio_scale)
    args = parser.parse_args()

    return Config(
        img_root=args.img_root,
        aud_root=args.aud_root,
        teacher_label_path=args.teacher_label_path,
        teacher_embed_path=args.teacher_embed_path,
        ckpt_dir=args.ckpt_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
        seed=args.seed,
        warmup_visual_epochs=args.warmup_visual_epochs,
        align_audio_epochs=args.align_audio_epochs,
        joint_epochs=args.joint_epochs,
        lr_vis=args.lr_vis,
        lr_aud=args.lr_aud,
        weight_decay=args.weight_decay,
        temp=args.temp,
        lambda_recon=args.lambda_recon,
        lambda_vis_teacher=args.lambda_vis_teacher,
        lambda_label=args.lambda_label,
        lambda_centroid=args.lambda_centroid,
        lambda_pair=args.lambda_pair,
        save_every=args.save_every,
        video_to_audio_scale=args.video_to_audio_scale,
    )


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    print_runtime_config(cfg)
    dataset = JointTeacherDataset(cfg)
    trainer = StageTrainer(cfg, dataset)
    trainer.train()


if __name__ == "__main__":
    main()
