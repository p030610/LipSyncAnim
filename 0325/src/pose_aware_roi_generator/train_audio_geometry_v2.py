from __future__ import annotations

import argparse
import bisect
import json
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, Subset
from tqdm import tqdm

from stage1_0319.models import Stage1StructuredAudioToLandmark

from .audio_conditioning import (
    AudioWindowSpec,
    build_wav2vec_window,
    parse_audio_contexts,
)
from .dataset import load_split
from .train_v3 import seed_everything
from .train_v7_geometry_driven import geometry_regression_loss


@dataclass
class AudioGeometryV2Config:
    audio_feature_root: str = (
        r"C:\LipSyncAnim_HDTF_ProbeData\processed\features_layer6"
    )
    geometry_metadata_root: str = (
        r"C:\LipSyncAnim_HDTF_ProbeData\processed"
        r"\roi_metadata_frontal2d_v2"
    )
    split_path: str = (
        r"C:\LipSyncAnim_HDTF_ProbeData\splits"
        r"\hdtf_identity_split_v1.json"
    )
    out_dir: str = (
        r"0325\runs\hdtf_audio_geometry_frontal2d_v2"
    )
    feature_dim: int = 768
    hidden_dim: int = 256
    latent_dim: int = 256
    node_dim: int = 128
    graph_layers: int = 4
    dropout: float = 0.1
    audio_contexts: str = "1,2,3"
    video_to_audio_scale: float = 2.0
    audio_fusion: str = "learned_gate"
    batch_size: int = 512
    num_workers: int = 4
    prefetch_factor: int = 2
    epochs: int = 30
    lr: float = 0.0002
    weight_decay: float = 0.01
    teeth_weight: float = 0.5
    train_samples_per_epoch: int = 600000
    val_samples_per_epoch: int = 50000
    cache_clips: int = 4
    amp: bool = True
    amp_dtype: str = "fp16"
    save_every: int = 2
    seed: int = 1337
    resume_checkpoint: str = ""


@dataclass(frozen=True)
class AudioGeometryClip:
    clip_id: str
    frame_count: int
    geometry_path: Path
    audio_path: Path


class CompactAudioGeometryDataset(Dataset):
    """Frame-aligned wav2vec windows and unmodified frontalized geometry81."""

    def __init__(
        self,
        cfg: AudioGeometryV2Config,
        split_name: str,
    ) -> None:
        self.cfg = cfg
        self.split_name = split_name
        self.audio_spec = AudioWindowSpec(
            feature_dim=cfg.feature_dim,
            video_to_audio_scale=cfg.video_to_audio_scale,
            contexts=parse_audio_contexts(cfg.audio_contexts),
            speed_aware=False,
        )
        self.cache_clips = max(1, int(cfg.cache_clips))
        self._geometry_cache: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._audio_cache: OrderedDict[Path, np.ndarray] = OrderedDict()

        clip_ids = load_split(Path(cfg.split_path), split_name)
        if not clip_ids:
            raise RuntimeError(
                f"No clips found for split={split_name!r}: {cfg.split_path}"
            )
        geometry_paths = {
            path.parent.name: path
            for path in Path(cfg.geometry_metadata_root).rglob("geometry81.npy")
        }
        audio_paths: dict[str, Path] = {}
        for path in Path(cfg.audio_feature_root).rglob("*.npy"):
            stem = path.stem
            clip_id = stem[:-2] if stem.endswith("_c") else stem
            audio_paths[clip_id] = path

        clips: list[AudioGeometryClip] = []
        for clip_id in sorted(clip_ids):
            geometry_path = geometry_paths.get(clip_id)
            audio_path = audio_paths.get(clip_id)
            if geometry_path is None:
                raise FileNotFoundError(
                    f"Missing compact frontalized geometry for {clip_id}"
                )
            if audio_path is None:
                raise FileNotFoundError(
                    f"Missing wav2vec layer-6 feature for {clip_id}"
                )
            geometry_shape = np.load(geometry_path, mmap_mode="r").shape
            audio_shape = np.load(audio_path, mmap_mode="r").shape
            if len(geometry_shape) != 2 or geometry_shape[1] != 81:
                raise ValueError(
                    f"Expected geometry [T, 81] at {geometry_path}, "
                    f"got {geometry_shape}"
                )
            if len(audio_shape) != 2 or audio_shape[1] != cfg.feature_dim:
                raise ValueError(
                    f"Expected audio [T, {cfg.feature_dim}] at {audio_path}, "
                    f"got {audio_shape}"
                )
            if geometry_shape[0] <= 0 or audio_shape[0] <= 0:
                raise ValueError(f"Empty clip data for {clip_id}")
            clips.append(
                AudioGeometryClip(
                    clip_id=clip_id,
                    frame_count=int(geometry_shape[0]),
                    geometry_path=geometry_path,
                    audio_path=audio_path,
                )
            )
        if not clips:
            raise RuntimeError(f"No valid clips for split={split_name!r}")
        self.clips = clips
        self.clip_ends = np.cumsum(
            [clip.frame_count for clip in clips],
            dtype=np.int64,
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_geometry_cache"] = OrderedDict()
        state["_audio_cache"] = OrderedDict()
        return state

    def __len__(self) -> int:
        return int(self.clip_ends[-1])

    def _cached_array(
        self,
        path: Path,
        cache: OrderedDict[Path, np.ndarray],
    ) -> np.ndarray:
        array = cache.pop(path, None)
        if array is None:
            array = np.load(path, mmap_mode="r")
        cache[path] = array
        while len(cache) > self.cache_clips:
            cache.popitem(last=False)
        return array

    def __getitem__(self, index: int) -> dict[str, object]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        clip_index = bisect.bisect_right(self.clip_ends, index)
        clip_start = (
            0 if clip_index == 0 else int(self.clip_ends[clip_index - 1])
        )
        frame_idx = int(index - clip_start)
        clip = self.clips[clip_index]
        geometry_sequence = self._cached_array(
            clip.geometry_path,
            self._geometry_cache,
        )
        audio_sequence = self._cached_array(
            clip.audio_path,
            self._audio_cache,
        )
        window, audio_center = build_wav2vec_window(
            audio_sequence,
            frame_idx,
            self.audio_spec,
        )
        geometry = np.asarray(
            geometry_sequence[frame_idx],
            dtype=np.float32,
        ).copy()
        return {
            "audio_window": torch.from_numpy(window),
            "geometry": torch.from_numpy(geometry),
            "video_id": clip.clip_id,
            "frame_idx": frame_idx,
            "audio_center_idx": audio_center,
        }

    def coordinate_mean(self) -> np.ndarray:
        total = np.zeros((80,), dtype=np.float64)
        count = 0
        for clip in self.clips:
            geometry = np.load(clip.geometry_path, mmap_mode="r")
            total += np.asarray(geometry[:, :80], dtype=np.float64).sum(axis=0)
            count += len(geometry)
        return (total / max(1, count)).astype(np.float32).reshape(40, 2)


def make_loader(
    cfg: AudioGeometryV2Config,
    split_name: str,
) -> tuple[CompactAudioGeometryDataset, DataLoader]:
    dataset = CompactAudioGeometryDataset(cfg, split_name)
    requested = (
        cfg.train_samples_per_epoch
        if split_name == "train"
        else cfg.val_samples_per_epoch
    )
    sample_count = (
        min(len(dataset), int(requested))
        if int(requested) > 0
        else len(dataset)
    )
    sampler = None
    loader_dataset: Dataset = dataset
    if sample_count < len(dataset):
        if split_name == "train":
            sampler = RandomSampler(
                dataset,
                replacement=False,
                num_samples=sample_count,
            )
        else:
            indices = np.linspace(
                0,
                len(dataset) - 1,
                sample_count,
                dtype=np.int64,
            ).tolist()
            loader_dataset = Subset(dataset, indices)
    kwargs = {
        "batch_size": cfg.batch_size,
        "shuffle": split_name == "train" and sampler is None,
        "sampler": sampler,
        "num_workers": cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": split_name == "train",
    }
    if cfg.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = cfg.prefetch_factor
    return dataset, DataLoader(loader_dataset, **kwargs)


def build_model(cfg: AudioGeometryV2Config) -> Stage1StructuredAudioToLandmark:
    contexts = parse_audio_contexts(cfg.audio_contexts)
    return Stage1StructuredAudioToLandmark(
        feature_dim=cfg.feature_dim,
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        node_dim=cfg.node_dim,
        num_points=40,
        temporal_layers=2,
        graph_layers=cfg.graph_layers,
        dropout=cfg.dropout,
        predict_delta_from_mean=True,
        use_teeth_control=False,
        predict_teeth=True,
        audio_fusion=cfg.audio_fusion,
        audio_fusion_branches=len(contexts),
        audio_fusion_hidden_dim=cfg.hidden_dim,
    )


def amp_context(device: torch.device, cfg: AudioGeometryV2Config):
    if not cfg.amp or device.type != "cuda":
        return nullcontext()
    dtype = torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def run_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    cfg,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {
        "loss": 0.0,
        "coord": 0.0,
        "teeth": 0.0,
        "coord_rmse": 0.0,
        "teeth_mae": 0.0,
    }
    count = 0
    label = "audio_geometry_train" if training else "audio_geometry_val"
    for batch in tqdm(loader, desc=label, leave=False):
        audio = batch["audio_window"].to(device, non_blocking=True)
        target = batch["geometry"].to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            with amp_context(device, cfg):
                output = model(audio)
                prediction = output["geometry"]
            coord, teeth = geometry_regression_loss(
                prediction.float(),
                target.float(),
            )
            loss = coord + cfg.teeth_weight * teeth
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
        batch_size = target.shape[0]
        coord_rmse = torch.sqrt(
            F.mse_loss(
                prediction[:, :80].float(),
                target[:, :80].float(),
            ).clamp_min(1e-12)
        )
        teeth_mae = F.l1_loss(
            prediction[:, 80:81].float(),
            target[:, 80:81].float(),
        )
        totals["loss"] += float(loss.detach()) * batch_size
        totals["coord"] += float(coord.detach()) * batch_size
        totals["teeth"] += float(teeth.detach()) * batch_size
        totals["coord_rmse"] += float(coord_rmse.detach()) * batch_size
        totals["teeth_mae"] += float(teeth_mae.detach()) * batch_size
        count += batch_size
    return {name: value / max(1, count) for name, value in totals.items()}


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scaler,
    scheduler,
    cfg,
    epoch,
    metrics,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": asdict(cfg),
            "epoch": epoch,
            "metrics": metrics,
            "stage": "audio_to_frontalized2d_geometry81_v2",
            "geometry_contract": "frontalized2d_geometry81_v2",
        },
        path,
    )


def parse_args() -> AudioGeometryV2Config:
    parser = argparse.ArgumentParser(
        description="Train audio to true frontalized geometry81 on compact HDTF v2 data."
    )
    for field, value in asdict(AudioGeometryV2Config()).items():
        argument = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(
                argument,
                action=argparse.BooleanOptionalAction,
                default=value,
            )
        else:
            parser.add_argument(argument, type=type(value), default=value)
    return AudioGeometryV2Config(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    torch.set_float32_matmul_precision("high")
    output = Path(cfg.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2),
        encoding="utf-8",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset, train_loader = make_loader(cfg, "train")
    _, val_loader = make_loader(cfg, "val")
    model = build_model(cfg).to(device)
    coordinate_mean = train_dataset.coordinate_mean()
    with torch.no_grad():
        model.decoder.mean_shape.copy_(
            torch.from_numpy(coordinate_mean).to(
                device=model.decoder.mean_shape.device,
                dtype=model.decoder.mean_shape.dtype,
            )
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=bool(
            cfg.amp
            and cfg.amp_dtype == "fp16"
            and device.type == "cuda"
        ),
    )
    start_epoch = 1
    history_path = output / "history.json"
    history = (
        json.loads(history_path.read_text(encoding="utf-8"))
        if history_path.exists()
        else []
    )
    if cfg.resume_checkpoint:
        payload = torch.load(
            cfg.resume_checkpoint,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload["scaler"])
        if "scheduler" in payload:
            scheduler.load_state_dict(payload["scheduler"])
        start_epoch = int(payload.get("epoch", 0)) + 1
    best = min(
        (float(row["val"]["loss"]) for row in history),
        default=float("inf"),
    )
    print(
        f"device={device} train_clips={len(train_dataset.clips)} "
        f"train_frames={len(train_dataset)} "
        f"train_batches={len(train_loader)} "
        f"val_batches={len(val_loader)}",
        flush=True,
    )
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            cfg,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            None,
            None,
            device,
            cfg,
        )
        scheduler.step(val_metrics["loss"])
        history.append(
            {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train": train_metrics,
                "val": val_metrics,
            }
        )
        history_path.write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            save_checkpoint(
                output / "checkpoint_best.pth",
                model,
                optimizer,
                scaler,
                scheduler,
                cfg,
                epoch,
                val_metrics,
            )
        save_checkpoint(
            output / "checkpoint_last.pth",
            model,
            optimizer,
            scaler,
            scheduler,
            cfg,
            epoch,
            val_metrics,
        )
        if epoch % max(1, cfg.save_every) == 0 or epoch == cfg.epochs:
            save_checkpoint(
                output / f"checkpoint_epoch_{epoch:03d}.pth",
                model,
                optimizer,
                scaler,
                scheduler,
                cfg,
                epoch,
                val_metrics,
            )
        print(
            f"epoch={epoch:03d} "
            f"val_loss={val_metrics['loss']:.6f} "
            f"coord_rmse={val_metrics['coord_rmse']:.6f} "
            f"teeth_mae={val_metrics['teeth_mae']:.6f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
