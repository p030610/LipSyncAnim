from __future__ import annotations

import argparse
import bisect
import json
import os
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, Subset
from tqdm import tqdm

from .dataset import PoseAwareRoiDataset, load_image_tensor, load_split
from .geometry import load_geometry81, load_pose6
from .model_v7_geometry_driven import GeometryImageProbe
from .train_v3 import TrainV3Config, seed_everything
from .train_v7_geometry_driven import geometry_regression_loss


@dataclass
class ProbeTrainConfig(TrainV3Config):
    out_dir: str = "/home/ubuntu/LipSyncAnim/0325/runs/geometry_image_probe_spatial_v2"
    image_size: int = 192
    base_channels: int = 24
    batch_size: int = 64
    num_workers: int = 4
    epochs: int = 12
    lr: float = 0.0002
    weight_decay: float = 0.01
    include_color_lip_masks: bool = False
    include_geometry_lip_masks: bool = False
    include_reference_geometry: bool = False
    amp: bool = True
    amp_dtype: str = "fp16"
    channels_last: bool = True
    save_every: int = 3
    resume_checkpoint: str = ""


@dataclass(frozen=True)
class ProbeClip:
    clip_id: str
    frame_count: int
    roi_dir: Path
    geometry_dir: Path
    pose_dir: Path
    compact_geometry_path: Path | None
    compact_pose_path: Path | None


class HDTFGeometryProbeDataset(Dataset):
    """Target-only HDTF loader with O(number of clips) index memory."""

    def __init__(
        self,
        roi_root: str | Path,
        geometry_root: str | Path,
        pose_root: str | Path,
        split_path: str | Path,
        split_name: str,
        image_size: int,
        max_samples: int = 0,
    ) -> None:
        self.roi_root = Path(roi_root)
        self.geometry_root = Path(geometry_root)
        self.pose_root = Path(pose_root)
        self.image_size = int(image_size)
        self.metadata_root = self.roi_root.parent / "roi_metadata"
        self.compact_metadata_root = (
            self.roi_root.parent / "roi_metadata_frontal2d_v2"
        )
        self._geometry_cache: dict[Path, np.ndarray] = {}
        self._pose_cache: dict[Path, np.ndarray] = {}
        clip_ids = load_split(Path(split_path), split_name)
        if not clip_ids:
            raise RuntimeError(f"No clips in {split_name!r}: {split_path}")

        clips: list[ProbeClip] = []
        for clip_id in sorted(clip_ids):
            identity = clip_id.rsplit("_", 1)[0]
            roi_dir = self.roi_root / f"{identity}_roi"
            geometry_dir = self.geometry_root / clip_id
            pose_dir = self.pose_root / clip_id
            compact_dir = (
                self.compact_metadata_root
                / f"{identity}_roi"
                / clip_id
            )
            compact_geometry_path = compact_dir / "geometry81.npy"
            compact_pose_path = compact_dir / "pose6.npy"
            if not compact_geometry_path.exists():
                compact_geometry_path = None
            if not compact_pose_path.exists():
                compact_pose_path = None
            marker = (
                self.metadata_root
                / f"{identity}_roi"
                / clip_id
                / "_COMPLETE.json"
            )
            if not marker.exists():
                raise FileNotFoundError(
                    f"Missing HDTF completion marker for {clip_id}: {marker}"
                )
            payload = json.loads(marker.read_text(encoding="utf-8"))
            frame_count = int(payload["frame_count"])
            if frame_count <= 0:
                raise ValueError(
                    f"Invalid frame count for {clip_id}: {frame_count}"
                )
            first_stem = f"{clip_id}_f000000"
            last_stem = f"{clip_id}_f{frame_count - 1:06d}"
            required = (
                roi_dir / f"{first_stem}.jpg",
                roi_dir / f"{last_stem}.jpg",
            )
            fallback_required: tuple[Path, ...] = ()
            if compact_geometry_path is None:
                fallback_required += (
                    geometry_dir / f"{first_stem}_mask.npy",
                    geometry_dir / f"{last_stem}_mask.npy",
                )
            if compact_pose_path is None:
                fallback_required += (
                    pose_dir / f"{first_stem}_mask.npy",
                    pose_dir / f"{last_stem}_mask.npy",
                )
            missing = [
                path
                for path in required + fallback_required
                if not path.exists()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Incomplete HDTF probe clip {clip_id}: {missing[0]}"
                )
            if compact_geometry_path is not None:
                geometry_shape = np.load(
                    compact_geometry_path,
                    mmap_mode="r",
                ).shape
                if geometry_shape != (frame_count, 81):
                    raise ValueError(
                        f"Invalid compact geometry for {clip_id}: "
                        f"{geometry_shape}"
                    )
            if compact_pose_path is not None:
                pose_shape = np.load(
                    compact_pose_path,
                    mmap_mode="r",
                ).shape
                if pose_shape != (frame_count, 6):
                    raise ValueError(
                        f"Invalid compact pose for {clip_id}: {pose_shape}"
                    )
            clips.append(
                ProbeClip(
                    clip_id=clip_id,
                    frame_count=frame_count,
                    roi_dir=roi_dir,
                    geometry_dir=geometry_dir,
                    pose_dir=pose_dir,
                    compact_geometry_path=compact_geometry_path,
                    compact_pose_path=compact_pose_path,
                )
            )

        self.clips = clips
        self.clip_ends = np.cumsum(
            [clip.frame_count for clip in clips],
            dtype=np.int64,
        )
        total = int(self.clip_ends[-1])
        self.sample_count = (
            min(total, int(max_samples))
            if max_samples and max_samples > 0
            else total
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_geometry_cache"] = {}
        state["_pose_cache"] = {}
        return state

    @staticmethod
    def _cached_compact_array(
        path: Path,
        cache: dict[Path, np.ndarray],
    ) -> np.ndarray:
        array = cache.get(path)
        if array is None:
            array = np.load(path, mmap_mode="r")
            cache[path] = array
        return array

    def __len__(self) -> int:
        return self.sample_count

    def __getitem__(self, index: int) -> dict[str, object]:
        if index < 0:
            index += self.sample_count
        if index < 0 or index >= self.sample_count:
            raise IndexError(index)
        clip_index = bisect.bisect_right(self.clip_ends, index)
        clip_start = (
            0 if clip_index == 0 else int(self.clip_ends[clip_index - 1])
        )
        frame_idx = int(index - clip_start)
        clip = self.clips[clip_index]
        stem = f"{clip.clip_id}_f{frame_idx:06d}"
        roi_path = clip.roi_dir / f"{stem}.jpg"
        geometry_path = clip.geometry_dir / f"{stem}_mask.npy"
        pose_path = clip.pose_dir / f"{stem}_mask.npy"
        if clip.compact_geometry_path is not None:
            geometry = np.asarray(
                self._cached_compact_array(
                    clip.compact_geometry_path,
                    self._geometry_cache,
                )[frame_idx],
                dtype=np.float32,
            ).copy()
        else:
            geometry = load_geometry81(geometry_path)
        if clip.compact_pose_path is not None:
            pose = np.asarray(
                self._cached_compact_array(
                    clip.compact_pose_path,
                    self._pose_cache,
                )[frame_idx],
                dtype=np.float32,
            ).copy()
        else:
            pose = load_pose6(pose_path)
        return {
            "target": load_image_tensor(roi_path, self.image_size),
            "geometry": torch.from_numpy(geometry),
            "pose": torch.from_numpy(pose.astype(np.float32)),
            "video_id": clip.clip_id,
            "frame_idx": frame_idx,
            "target_path": str(roi_path),
        }


def make_loader(
    cfg: ProbeTrainConfig,
    split_name: str,
) -> DataLoader:
    max_samples = (
        cfg.max_train_samples
        if split_name == "train"
        else cfg.max_val_samples
    )
    metadata_root = Path(cfg.roi_root).parent / "roi_metadata"
    if metadata_root.exists():
        dataset: Dataset = HDTFGeometryProbeDataset(
            roi_root=cfg.roi_root,
            geometry_root=cfg.geometry_root,
            pose_root=cfg.pose_root,
            split_path=cfg.split_path,
            split_name=split_name,
            image_size=cfg.image_size,
            max_samples=max_samples,
        )
    else:
        dataset = PoseAwareRoiDataset(
            roi_root=cfg.roi_root,
            geometry_root=cfg.geometry_root,
            pose_root=cfg.pose_root,
            split_path=cfg.split_path,
            split_name=split_name,
            image_size=cfg.image_size,
            allow_missing_pose=cfg.allow_missing_pose,
            max_samples=max_samples,
            include_color_lip_masks=False,
            include_geometry_lip_masks=False,
            include_reference_geometry=False,
        )

    sampler = None
    samples_per_epoch = (
        cfg.train_samples_per_epoch
        if split_name == "train"
        else cfg.val_samples_per_epoch
    )
    if samples_per_epoch > 0:
        sample_count = min(int(samples_per_epoch), len(dataset))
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
            dataset = Subset(dataset, indices)

    loader_kwargs = {
        "batch_size": cfg.batch_size,
        "shuffle": split_name == "train" and sampler is None,
        "sampler": sampler,
        "num_workers": cfg.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": split_name == "train",
    }
    if cfg.num_workers > 0:
        is_windows = os.name == "nt"
        loader_kwargs["persistent_workers"] = not is_windows
        loader_kwargs["prefetch_factor"] = (
            min(cfg.prefetch_factor, 1) if is_windows else cfg.prefetch_factor
        )
    return DataLoader(dataset, **loader_kwargs)


def amp_context(device: torch.device, cfg: ProbeTrainConfig):
    if not cfg.amp or device.type != "cuda":
        return nullcontext()
    dtype = torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def run_epoch(model, loader, optimizer, scaler, device, cfg) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "coord": 0.0, "teeth": 0.0}
    count = 0
    for batch in tqdm(loader, desc="probe_train" if training else "probe_val", leave=False):
        image = batch["target"].to(device, non_blocking=True)
        pose = batch["pose"].to(device, non_blocking=True)
        geometry = batch["geometry"].to(device, non_blocking=True)
        if cfg.channels_last and device.type == "cuda":
            image = image.contiguous(memory_format=torch.channels_last)
        with torch.set_grad_enabled(training):
            with amp_context(device, cfg):
                prediction = model(image, pose)
            coord, teeth = geometry_regression_loss(prediction.float(), geometry.float())
            loss = coord + 0.25 * teeth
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
        n = image.shape[0]
        totals["loss"] += float(loss.detach()) * n
        totals["coord"] += float(coord.detach()) * n
        totals["teeth"] += float(teeth.detach()) * n
        count += n
    return {key: value / max(1, count) for key, value in totals.items()}


def save_checkpoint(path, model, optimizer, scaler, cfg, epoch, metrics) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": asdict(cfg),
            "epoch": epoch,
            "metrics": metrics,
            "stage": "geometry_image_probe_spatial_v2",
            "probe_architecture": "spatial_6x6_v2",
        },
        path,
    )


def parse_args() -> ProbeTrainConfig:
    parser = argparse.ArgumentParser(description="Pretrain RGB+pose to canonical geometry81 probe.")
    for field, value in asdict(ProbeTrainConfig()).items():
        argument = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(argument, action=argparse.BooleanOptionalAction, default=value)
        else:
            parser.add_argument(argument, type=type(value), default=value)
    return ProbeTrainConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    output = Path(cfg.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader(cfg, "train")
    val_loader = make_loader(cfg, "val")
    model = GeometryImageProbe(cfg.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(cfg.amp and cfg.amp_dtype == "fp16" and device.type == "cuda")
    )
    start_epoch = 1
    if cfg.resume_checkpoint:
        payload = torch.load(cfg.resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload["scaler"])
        start_epoch = int(payload.get("epoch", 0)) + 1
    if cfg.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    history_path = output / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    best = min((float(row["val"]["loss"]) for row in history), default=float("inf"))
    print(
        f"device={device} train_samples={len(train_loader.dataset)} "
        f"val_samples={len(val_loader.dataset)}",
        flush=True,
    )
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, scaler, device, cfg)
        val_metrics = run_epoch(model, val_loader, None, None, device, cfg)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            save_checkpoint(output / "checkpoint_best.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        save_checkpoint(output / "checkpoint_last.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        if epoch % max(1, cfg.save_every) == 0 or epoch == cfg.epochs:
            save_checkpoint(output / f"checkpoint_epoch_{epoch:03d}.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        print(
            f"epoch={epoch:03d} val_loss={val_metrics['loss']:.6f} "
            f"coord={val_metrics['coord']:.6f} teeth={val_metrics['teeth']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
