from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    Dataset,
    RandomSampler,
    Subset,
    WeightedRandomSampler,
)
from tqdm import tqdm

from .audio_conditioning import AudioWindowSpec, parse_audio_contexts
from .dataset_v8_audio import (
    AudioConditionedRoiClipDataset,
    AudioConditionedRoiDataset,
)
from .losses_v2 import (
    VggPerceptualLoss,
    high_frequency_loss,
    laplacian_pyramid_loss,
    masked_gradient_loss,
)
from .model_v7_geometry_driven import GeometryImageProbe
from .model_v8_audio_film import AudioFiLMDINetGenerator, load_visual_weights
from .model_v3 import PatchDiscriminator
from .stable_syncnet_loss import StableSyncNetLoss, composite_generated_rois
from .train_v3 import seed_everything
from .train_v5_dinet import (
    TrainV5Config,
    autocast_context,
    deformation_regularizer,
    masked_charbonnier,
)


@dataclass
class TrainV8Config(TrainV5Config):
    out_dir: str = "/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v8_audio_film"
    audio_feature_root: str = "/home/ubuntu/data/lipsync/processed/features_layer6"
    mouth_alignment_root: str = ""
    require_mouth_alignment: bool = False
    mouth_projection_root: str = ""
    require_mouth_projection: bool = False
    audio_feature_dim: int = 768
    audio_hidden_dim: int = 256
    audio_dropout: float = 0.1
    audio_contexts: str = "1,2,3"
    audio_speed_aware: bool = True
    audio_fusion: str = "learned_gate"
    audio_fusion_hidden_dim: int = 256
    video_to_audio_scale: float = 1.6666667
    film_scale: float = 0.25
    geometry_sigma: float = 2.4
    geometry_scale: float = 0.92
    spatial_gain_init: float = 0.15
    source_swap_probability: float = 1.0
    min_source_frame_gap: int = 8
    source_candidate_count: int = 24
    pose_candidate_fraction: float = 0.5
    reference_count: int = 5
    lambda_lip_mask: float = 0.2
    lambda_audio_rank: float = 0.1
    audio_rank_margin: float = 0.02
    audio_rank_max_samples: int = 0
    audio_rank_warmup_epochs: int = 5
    audio_rank_ramp_epochs: int = 5
    geometry_probe_checkpoint: str = ""
    geometry_probe_base_channels: int = 24
    lambda_geometry_cycle: float = 0.0
    geometry_cycle_warmup_epochs: int = 5
    geometry_cycle_ramp_epochs: int = 5
    geometry_cycle_teeth_weight: float = 0.25
    train_samples_per_epoch: int = 0
    val_samples_per_epoch: int = 0
    freeze_motion_conditioning: bool = False
    secondary_dataset_name: str = "secondary"
    secondary_roi_root: str = ""
    secondary_geometry_root: str = ""
    secondary_pose_root: str = ""
    secondary_audio_feature_root: str = ""
    secondary_mouth_alignment_root: str = ""
    secondary_mouth_projection_root: str = ""
    secondary_split_path: str = ""
    secondary_mix_fraction: float = 0.0
    secondary_rgb_quality_weighting: bool = False
    secondary_rgb_quality_floor: float = 0.25
    secondary_hq_threshold: float = 0.999
    secondary_quality_max_upscale: float = 2.0
    secondary_quality_lip_width: float = 48.0
    secondary_quality_lip_height: float = 24.0
    use_mouth_gan: bool = False
    mouth_gan_crop_size: int = 96
    mouth_gan_crop_expansion: float = 1.5
    eval_only: bool = False
    eval_checkpoint: str = ""


class NamedDataset(Dataset):
    def __init__(self, dataset: Dataset, name: str) -> None:
        self.dataset = dataset
        self.name = str(name)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = dict(self.dataset[index])
        sample["dataset_name"] = self.name
        return sample


def audio_spec_from_config(cfg: TrainV8Config) -> AudioWindowSpec:
    return AudioWindowSpec(
        feature_dim=cfg.audio_feature_dim,
        video_to_audio_scale=cfg.video_to_audio_scale,
        contexts=parse_audio_contexts(cfg.audio_contexts),
        speed_aware=cfg.audio_speed_aware,
    )


def _frame_dataset_kwargs(
    cfg: TrainV8Config,
    split_name: str,
    *,
    secondary: bool,
) -> dict[str, object]:
    prefix = "secondary_" if secondary else ""
    max_samples = cfg.max_train_samples if split_name == "train" else cfg.max_val_samples
    return {
        "roi_root": getattr(cfg, f"{prefix}roi_root"),
        "geometry_root": getattr(cfg, f"{prefix}geometry_root"),
        "pose_root": getattr(cfg, f"{prefix}pose_root"),
        "audio_feature_root": getattr(cfg, f"{prefix}audio_feature_root"),
        "mouth_alignment_root": getattr(cfg, f"{prefix}mouth_alignment_root"),
        "mouth_projection_root": getattr(cfg, f"{prefix}mouth_projection_root"),
        "split_path": getattr(cfg, f"{prefix}split_path"),
        "split_name": split_name,
        "image_size": cfg.image_size,
        "allow_missing_pose": cfg.allow_missing_pose,
        "max_samples": max_samples,
        "audio_spec": audio_spec_from_config(cfg),
        "source_swap_probability": cfg.source_swap_probability,
        "min_source_frame_gap": cfg.min_source_frame_gap,
        "source_candidate_count": cfg.source_candidate_count,
        "pose_candidate_fraction": cfg.pose_candidate_fraction,
        "reference_count": cfg.reference_count,
        "require_mouth_alignment": cfg.require_mouth_alignment,
        "require_mouth_projection": cfg.require_mouth_projection,
        "include_rgb_quality": cfg.secondary_rgb_quality_weighting,
    }


def _even_subset(dataset: Dataset, count: int) -> Dataset:
    count = min(max(0, int(count)), len(dataset))
    if count == len(dataset):
        return dataset
    if count <= 0:
        return Subset(dataset, [])
    indices = np.linspace(0, len(dataset) - 1, count, dtype=np.int64).tolist()
    return Subset(dataset, indices)


def _mixed_validation_counts(
    total: int,
    primary_length: int,
    secondary_length: int,
    secondary_fraction: float,
) -> tuple[int, int]:
    total = min(max(0, int(total)), primary_length + secondary_length)
    secondary_count = min(
        secondary_length,
        int(round(total * secondary_fraction)),
    )
    primary_count = min(primary_length, total - secondary_count)
    remaining = total - primary_count - secondary_count
    if remaining > 0:
        add_primary = min(remaining, primary_length - primary_count)
        primary_count += add_primary
        remaining -= add_primary
    if remaining > 0:
        secondary_count += min(
            remaining,
            secondary_length - secondary_count,
        )
    return primary_count, secondary_count


def make_v8_loader(cfg: TrainV8Config, split_name: str) -> DataLoader:
    dataset_kwargs = _frame_dataset_kwargs(
        cfg,
        split_name,
        secondary=False,
    )
    secondary_enabled = bool(cfg.secondary_roi_root)
    if secondary_enabled:
        required_secondary = {
            "secondary_geometry_root": cfg.secondary_geometry_root,
            "secondary_pose_root": cfg.secondary_pose_root,
            "secondary_audio_feature_root": cfg.secondary_audio_feature_root,
            "secondary_split_path": cfg.secondary_split_path,
        }
        if cfg.require_mouth_alignment:
            required_secondary["secondary_mouth_alignment_root"] = (
                cfg.secondary_mouth_alignment_root
            )
        if cfg.require_mouth_projection:
            required_secondary["secondary_mouth_projection_root"] = (
                cfg.secondary_mouth_projection_root
            )
        missing = [name for name, value in required_secondary.items() if not value]
        if missing:
            raise ValueError(
                "Secondary dataset is enabled but paths are missing: "
                + ", ".join(missing)
            )
        if not 0.0 < cfg.secondary_mix_fraction < 1.0:
            raise ValueError(
                "secondary_mix_fraction must be between 0 and 1 when a "
                "secondary dataset is enabled"
            )
        if cfg.lambda_sync > 0:
            raise ValueError(
                "Mixed-dataset training currently supports frame training only; "
                "set lambda_sync=0."
            )
    if cfg.lambda_sync > 0:
        required_paths = {
            "sync_face_root": cfg.sync_face_root,
            "sync_roi_metadata_root": cfg.sync_roi_metadata_root,
            "sync_audio_root": cfg.sync_audio_root,
        }
        missing = [
            name
            for name, value in required_paths.items()
            if not value or not Path(value).exists()
        ]
        if missing:
            raise FileNotFoundError(
                "Stable SyncNet clip training requires valid paths: "
                + ", ".join(missing)
            )
        dataset = AudioConditionedRoiClipDataset(
            **dataset_kwargs,
            face_root=cfg.sync_face_root,
            roi_metadata_root=cfg.sync_roi_metadata_root,
            audio_root=cfg.sync_audio_root,
            audio_mel_cache_dir=cfg.sync_mel_cache_dir,
            num_frames=cfg.sync_num_frames,
            source_fps=cfg.sync_source_fps,
            sync_fps=cfg.sync_fps,
            clip_stride=cfg.sync_clip_stride,
        )
    else:
        dataset = AudioConditionedRoiDataset(**dataset_kwargs)
    if secondary_enabled:
        secondary_dataset = AudioConditionedRoiDataset(
            **_frame_dataset_kwargs(
                cfg,
                split_name,
                secondary=True,
            )
        )
        primary_named = NamedDataset(dataset, "hdtf")
        secondary_named = NamedDataset(
            secondary_dataset,
            cfg.secondary_dataset_name,
        )
        primary_length = len(primary_named)
        secondary_length = len(secondary_named)
        print(
            f"{split_name}_datasets "
            f"hdtf={primary_length:,} "
            f"{cfg.secondary_dataset_name}={secondary_length:,} "
            f"secondary_fraction={cfg.secondary_mix_fraction:.3f}",
            flush=True,
        )
        if split_name == "train":
            dataset = ConcatDataset([primary_named, secondary_named])
            primary_weight = (
                1.0 - cfg.secondary_mix_fraction
            ) / float(primary_length)
            secondary_weight = cfg.secondary_mix_fraction / float(
                secondary_length
            )
            weights = torch.cat(
                (
                    torch.full(
                        (primary_length,),
                        primary_weight,
                        dtype=torch.double,
                    ),
                    torch.full(
                        (secondary_length,),
                        secondary_weight,
                        dtype=torch.double,
                    ),
                )
            )
            sample_count = (
                int(cfg.train_samples_per_epoch)
                if cfg.train_samples_per_epoch > 0
                else len(dataset)
            )
            sampler = WeightedRandomSampler(
                weights,
                num_samples=sample_count,
                replacement=True,
            )
        else:
            sample_count = (
                int(cfg.val_samples_per_epoch)
                if cfg.val_samples_per_epoch > 0
                else primary_length + secondary_length
            )
            primary_count, secondary_count = _mixed_validation_counts(
                sample_count,
                primary_length,
                secondary_length,
                cfg.secondary_mix_fraction,
            )
            dataset = ConcatDataset(
                [
                    _even_subset(primary_named, primary_count),
                    _even_subset(secondary_named, secondary_count),
                ]
            )
            sampler = None
            print(
                f"{split_name}_selected "
                f"hdtf={primary_count:,} "
                f"{cfg.secondary_dataset_name}={secondary_count:,}",
                flush=True,
            )
    else:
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
                dataset = _even_subset(dataset, sample_count)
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
            min(cfg.prefetch_factor, 1)
            if is_windows
            else cfg.prefetch_factor
        )
    return DataLoader(dataset, **loader_kwargs)


def build_model(cfg: TrainV8Config) -> AudioFiLMDINetGenerator:
    contexts = parse_audio_contexts(cfg.audio_contexts)
    return AudioFiLMDINetGenerator(
        image_size=cfg.image_size,
        base_channels=cfg.base_channels,
        hole_width_ratio=cfg.hole_width_ratio,
        hole_height_ratio=cfg.hole_height_ratio,
        hole_center_y_ratio=cfg.hole_center_y_ratio,
        feather_radius=cfg.feather_radius,
        geometry_sigma=cfg.geometry_sigma,
        geometry_scale=cfg.geometry_scale,
        spatial_gain_init=cfg.spatial_gain_init,
        audio_feature_dim=cfg.audio_feature_dim,
        audio_hidden_dim=cfg.audio_hidden_dim,
        audio_dropout=cfg.audio_dropout,
        audio_window_branches=len(contexts),
        audio_fusion=cfg.audio_fusion,
        audio_fusion_hidden_dim=cfg.audio_fusion_hidden_dim,
        film_scale=cfg.film_scale,
        reference_count=cfg.reference_count,
    )


def rgb_quality_weights(
    batch: dict[str, object],
    cfg: TrainV8Config,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = torch.ones(batch_size, device=device, dtype=torch.float32)
    secondary = torch.zeros(batch_size, device=device, dtype=torch.bool)
    if not cfg.secondary_rgb_quality_weighting:
        return weights, secondary
    names = [str(name) for name in batch.get("dataset_name", [])]
    if len(names) != batch_size:
        return weights, secondary
    secondary = torch.as_tensor(
        [name != "hdtf" for name in names],
        device=device,
        dtype=torch.bool,
    )
    if not secondary.any():
        return weights, secondary
    required = (
        "rgb_resize_scale",
        "rgb_native_lip_width",
        "rgb_native_lip_height",
    )
    if any(name not in batch for name in required):
        return weights, secondary
    resize_scale = torch.as_tensor(
        batch["rgb_resize_scale"], device=device, dtype=torch.float32
    )
    native_width = torch.as_tensor(
        batch["rgb_native_lip_width"], device=device, dtype=torch.float32
    )
    native_height = torch.as_tensor(
        batch["rgb_native_lip_height"], device=device, dtype=torch.float32
    )
    scale_score = cfg.secondary_quality_max_upscale / resize_scale.clamp_min(1e-3)
    width_score = native_width / max(cfg.secondary_quality_lip_width, 1e-3)
    height_score = native_height / max(cfg.secondary_quality_lip_height, 1e-3)
    quality = torch.minimum(scale_score, torch.minimum(width_score, height_score))
    quality = quality.clamp(cfg.secondary_rgb_quality_floor, 1.0)
    weights = torch.where(secondary, quality, weights)
    return weights, secondary


def weighted_masked_charbonnier(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_weights: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    error = torch.sqrt((pred - target).square() + eps * eps)
    numerator = (error * mask).flatten(1).sum(dim=1)
    denominator = mask.expand_as(error).flatten(1).sum(dim=1).clamp_min(1.0)
    per_sample = numerator / denominator
    return (per_sample * sample_weights).sum() / sample_weights.sum().clamp_min(1e-6)


def crop_perioral(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    size: int,
    expansion: float,
) -> torch.Tensor:
    crops: list[torch.Tensor] = []
    height, width = tensor.shape[-2:]
    for index in range(tensor.shape[0]):
        points = torch.nonzero(mask[index, 0] > 0.05, as_tuple=False)
        if points.numel() == 0:
            y0, y1, x0, x1 = 0, height, 0, width
        else:
            y0 = int(points[:, 0].min().item())
            y1 = int(points[:, 0].max().item()) + 1
            x0 = int(points[:, 1].min().item())
            x1 = int(points[:, 1].max().item()) + 1
            center_y = 0.5 * (y0 + y1)
            center_x = 0.5 * (x0 + x1)
            side = max(y1 - y0, x1 - x0) * max(1.0, float(expansion))
            y0 = max(0, int(round(center_y - side * 0.5)))
            y1 = min(height, int(round(center_y + side * 0.5)))
            x0 = max(0, int(round(center_x - side * 0.5)))
            x1 = min(width, int(round(center_x + side * 0.5)))
        crop = tensor[index : index + 1, :, y0:y1, x0:x1]
        crops.append(
            F.interpolate(
                crop,
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            )
        )
    return torch.cat(crops, dim=0)


def build_mouth_disc_input(
    image: torch.Tensor,
    outer_mask: torch.Tensor,
    lip_mask: torch.Tensor,
    inner_mask: torch.Tensor,
    cfg: TrainV8Config,
) -> torch.Tensor:
    conditioned = torch.cat([image, lip_mask, inner_mask], dim=1)
    return crop_perioral(
        conditioned,
        outer_mask,
        cfg.mouth_gan_crop_size,
        cfg.mouth_gan_crop_expansion,
    )


def d_hinge_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()


def g_hinge_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


def feature_matching_loss(
    real_features: list[torch.Tensor],
    fake_features: list[torch.Tensor],
) -> torch.Tensor:
    losses = [
        F.l1_loss(fake, real.detach())
        for real, fake in zip(real_features, fake_features)
    ]
    return torch.stack(losses).mean()


def set_requires_grad(module: torch.nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def save_preview(
    path: Path,
    batch: dict[str, torch.Tensor],
    out: dict[str, torch.Tensor],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source_preview = (
        batch["source"].flatten(0, 1)
        if batch["source"].ndim == 5
        else batch["source"]
    )
    target_preview = (
        batch["target"].flatten(0, 1)
        if batch["target"].ndim == 5
        else batch["target"]
    )
    if batch["reference"].ndim == 6:
        reference_preview = batch["reference"].flatten(0, 1)[:, 0]
    elif batch["reference"].ndim == 5:
        reference_preview = batch["reference"][:, 0]
    else:
        reference_preview = batch["reference"][:, :3]
    tensors = [
        source_preview,
        out["masked_source"],
        reference_preview,
        out["geometry_lip_mask"].repeat(1, 3, 1, 1),
        out["geometry_inner_mouth_mask"].repeat(1, 3, 1, 1),
        out["synthesis_rgb"],
        out["rgb"],
        target_preview,
    ]
    labels = (
        "swapped source | masked source | reference 1/5 | geometry lip | "
        "inner mouth | synthesis | V8 audio-FiLM | target"
    )
    rows: list[Image.Image] = []
    for index in range(min(4, out["rgb"].shape[0])):
        tiles: list[Image.Image] = []
        for tensor in tensors:
            tile = tensor[index].detach().float().cpu().clamp(0.0, 1.0)
            tile = F.interpolate(
                tile[None],
                size=target_preview.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[0]
            tiles.append(Image.fromarray(np.uint8(tile.permute(1, 2, 0).numpy() * 255)))
        row = Image.new("RGB", (tiles[0].width * len(tiles), tiles[0].height), "black")
        for tile_index, tile in enumerate(tiles):
            row.paste(tile, (tile_index * tile.width, 0))
        rows.append(row)
    canvas = Image.new("RGB", (rows[0].width, rows[0].height * len(rows)), "black")
    for row_index, row in enumerate(rows):
        canvas.paste(row, (0, row_index * row.height))
    ImageDraw.Draw(canvas).text((8, 8), labels, fill=(255, 255, 255))
    canvas.save(path)


def run_epoch(
    model: AudioFiLMDINetGenerator,
    discriminator: PatchDiscriminator | None,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    d_optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    cfg: TrainV8Config,
    perceptual: VggPerceptualLoss | None,
    stable_syncnet: StableSyncNetLoss | None,
    geometry_probe: GeometryImageProbe | None,
    scaler: torch.amp.GradScaler | None,
    d_scaler: torch.amp.GradScaler | None,
    epoch: int,
) -> tuple[dict[str, float], tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None]:
    training = optimizer is not None
    model.train(training)
    if discriminator is not None:
        discriminator.train(training)
    if cfg.freeze_motion_conditioning:
        model.geometry_encoder.eval()
        model.audio_encoder.eval()
        model.motion_fusion.eval()
        model.spatial_encoder.eval()
    if perceptual is not None:
        perceptual.eval()
    if stable_syncnet is not None:
        stable_syncnet.eval()
    if geometry_probe is not None:
        geometry_probe.eval()
    metric_names = [
        "loss",
        "recon",
        "hole",
        "edge",
        "laplacian",
        "high_frequency",
        "perceptual",
        "outside",
        "alpha_sparse",
        "confidence_sparse",
        "deformation",
        "lip_mask",
        "audio_rank",
        "audio_rank_correct",
        "audio_rank_wrong",
        "audio_rank_samples",
        "audio_effect",
        "sync",
        "sync_similarity",
        "geometry_cycle",
        "geometry_cycle_coord",
        "geometry_cycle_teeth",
        "adv",
        "feature_matching",
        "d_loss",
        "rgb_quality_weight",
        "hq_fraction",
        "mse",
    ]
    totals = {name: 0.0 for name in metric_names}
    total_count = 0
    dataset_counts: dict[str, int] = {}
    domain_sums: dict[str, dict[str, float]] = {}
    preview = None
    if cfg.audio_rank_ramp_epochs > 0:
        audio_rank_ramp = min(
            1.0,
            max(
                0.0,
                (epoch - cfg.audio_rank_warmup_epochs)
                / float(cfg.audio_rank_ramp_epochs),
            ),
        )
    else:
        audio_rank_ramp = (
            1.0 if epoch > cfg.audio_rank_warmup_epochs else 0.0
        )
    effective_audio_rank_weight = cfg.lambda_audio_rank * audio_rank_ramp
    if cfg.geometry_cycle_ramp_epochs > 0:
        geometry_cycle_ramp = min(
            1.0,
            max(
                0.0,
                (epoch - cfg.geometry_cycle_warmup_epochs)
                / float(cfg.geometry_cycle_ramp_epochs),
            ),
        )
    else:
        geometry_cycle_ramp = (
            1.0 if epoch > cfg.geometry_cycle_warmup_epochs else 0.0
        )
    effective_geometry_cycle_weight = (
        cfg.lambda_geometry_cycle * geometry_cycle_ramp
    )
    gan_active = bool(
        discriminator is not None
        and cfg.use_mouth_gan
        and cfg.lambda_adv > 0
        and epoch > cfg.gan_warmup_epochs
    )
    accumulation_steps = max(1, int(cfg.gradient_accumulation_steps))
    if training:
        optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(
        tqdm(loader, desc="train_v8_audio" if training else "val_v8_audio", leave=False)
    ):
        for dataset_name in batch.get("dataset_name", []):
            dataset_counts[str(dataset_name)] = (
                dataset_counts.get(str(dataset_name), 0) + 1
            )
        source = batch["source"].to(device, non_blocking=True)
        reference = batch["reference"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        geometry = batch["geometry"].to(device, non_blocking=True)
        pose = batch["pose"].to(device, non_blocking=True)
        audio_window = batch["audio_window"].to(device, non_blocking=True)
        mouth_alignment5 = batch.get("mouth_alignment5")
        if mouth_alignment5 is not None:
            mouth_alignment5 = mouth_alignment5.to(device, non_blocking=True)
        mouth_projection63 = batch.get("mouth_projection63")
        if mouth_projection63 is not None:
            mouth_projection63 = mouth_projection63.to(
                device,
                non_blocking=True,
            )
        clip_shape: tuple[int, int] | None = None
        if target.ndim == 5:
            clip_shape = (target.shape[0], target.shape[1])
            source = source.flatten(0, 1)
            reference = reference.flatten(0, 1)
            target = target.flatten(0, 1)
            geometry = geometry.flatten(0, 1)
            pose = pose.flatten(0, 1)
            audio_window = audio_window.flatten(0, 1)
            if mouth_alignment5 is not None:
                mouth_alignment5 = mouth_alignment5.flatten(0, 1)
            if mouth_projection63 is not None:
                mouth_projection63 = mouth_projection63.flatten(0, 1)
        if reference.ndim == 5:
            reference = reference.flatten(1, 2)
        if cfg.channels_last and device.type == "cuda":
            source = source.contiguous(memory_format=torch.channels_last)
            reference = reference.contiguous(memory_format=torch.channels_last)
            target = target.contiguous(memory_format=torch.channels_last)

        with torch.set_grad_enabled(training):
            with autocast_context(device, cfg):
                out = model(
                    source,
                    reference,
                    geometry,
                    pose,
                    audio_window,
                    mouth_alignment5=mouth_alignment5,
                    mouth_projection63=mouth_projection63,
                )
            pred = out["rgb"].float()
            synthesis = out["synthesis_rgb"].float()
            target_f = target.float()
            hole = out["hole_mask"].float()
            outer = F.max_pool2d(
                hole,
                kernel_size=cfg.feather_radius * 2 + 1,
                stride=1,
                padding=cfg.feather_radius,
            )
            outside = 1.0 - outer
            quality_weights, secondary_mask = rgb_quality_weights(
                batch,
                cfg,
                device,
                pred.shape[0],
            )
            hq_mask = (~secondary_mask) | (
                quality_weights >= cfg.secondary_hq_threshold
            )
            hq_indices = torch.nonzero(hq_mask, as_tuple=False).flatten()
            loss_recon = weighted_masked_charbonnier(
                pred,
                target_f,
                torch.ones_like(hole),
                quality_weights,
            )
            loss_hole = weighted_masked_charbonnier(
                synthesis,
                target_f,
                hole,
                quality_weights,
            )
            loss_edge = pred.new_tensor(0.0)
            loss_lap = pred.new_tensor(0.0)
            loss_hf = pred.new_tensor(0.0)
            if hq_indices.numel() > 0:
                detail_pred = pred.index_select(0, hq_indices)
                detail_target = target_f.index_select(0, hq_indices)
                detail_outer = outer.index_select(0, hq_indices)
                loss_edge = masked_gradient_loss(
                    detail_pred,
                    detail_target,
                    detail_outer,
                )
                loss_lap = laplacian_pyramid_loss(
                    detail_pred,
                    detail_target,
                    mask=detail_outer,
                    levels=cfg.laplacian_levels,
                    high_weight=cfg.laplacian_high_weight,
                )
                loss_hf = high_frequency_loss(
                    detail_pred,
                    detail_target,
                    mask=detail_outer,
                )
            loss_perc = pred.new_tensor(0.0)
            if (
                perceptual is not None
                and cfg.lambda_perceptual > 0
                and hq_indices.numel() > 0
            ):
                with autocast_context(device, cfg):
                    loss_perc = perceptual(
                        pred.index_select(0, hq_indices),
                        target_f.index_select(0, hq_indices),
                    ).float()
            loss_outside = weighted_masked_charbonnier(
                pred,
                target_f,
                outside,
                quality_weights,
            )
            loss_alpha_sparse = (out["learned_alpha"].float() * outside).mean()
            confidence_outside = F.interpolate(
                outside,
                size=out["feature_confidence"].shape[-2:],
                mode="nearest",
            )
            loss_confidence_sparse = (
                out["feature_confidence"].float() * confidence_outside
            ).mean()
            loss_deformation = deformation_regularizer(out)
            loss_lip_mask = F.binary_cross_entropy_with_logits(
                out["predicted_lip_logits"].float(),
                out["geometry_lip_mask"].float(),
            )

            loss_audio_rank = pred.new_tensor(0.0)
            correct_distance = pred.new_tensor(0.0)
            wrong_distance = pred.new_tensor(0.0)
            audio_rank_samples = pred.new_tensor(0.0)
            audio_effect = pred.new_tensor(0.0)
            evaluate_wrong_audio = (
                cfg.lambda_audio_rank > 0
                and source.shape[0] > 1
                and (not training or effective_audio_rank_weight > 0)
            )
            if evaluate_wrong_audio:
                rank_count = source.shape[0]
                if cfg.audio_rank_max_samples > 0:
                    rank_count = min(rank_count, cfg.audio_rank_max_samples)
                audio_rank_samples = pred.new_tensor(float(rank_count))
                rank_indices = torch.arange(rank_count, device=source.device)
                wrong_audio = torch.roll(
                    audio_window,
                    shifts=max(1, source.shape[0] // 2),
                    dims=0,
                ).index_select(0, rank_indices)
                with autocast_context(device, cfg):
                    wrong_out = model(
                        source.index_select(0, rank_indices),
                        reference.index_select(0, rank_indices),
                        geometry.index_select(0, rank_indices),
                        pose.index_select(0, rank_indices),
                        wrong_audio,
                        mouth_alignment5=(
                            mouth_alignment5.index_select(0, rank_indices)
                            if mouth_alignment5 is not None
                            else None
                        ),
                        mouth_projection63=(
                            mouth_projection63.index_select(0, rank_indices)
                            if mouth_projection63 is not None
                            else None
                        ),
                    )
                rank_mask = out["geometry_inner_mouth_mask"].float().index_select(
                    0, rank_indices
                )
                correct_distance = masked_charbonnier(
                    synthesis.index_select(0, rank_indices),
                    target_f.index_select(0, rank_indices),
                    rank_mask,
                )
                wrong_distance = masked_charbonnier(
                    wrong_out["synthesis_rgb"].float(),
                    target_f.index_select(0, rank_indices),
                    rank_mask,
                )
                audio_effect = masked_charbonnier(
                    wrong_out["synthesis_rgb"].float(),
                    synthesis.detach().index_select(0, rank_indices),
                    rank_mask,
                )
                loss_audio_rank = F.relu(
                    cfg.audio_rank_margin + correct_distance - wrong_distance
                )

            loss_sync = pred.new_tensor(0.0)
            sync_similarity = pred.new_tensor(0.0)
            if stable_syncnet is not None:
                if clip_shape is None:
                    raise RuntimeError("Stable SyncNet loss requires clip batches")
                clip_batch, clip_frames = clip_shape
                generated_clip = pred.reshape(
                    clip_batch,
                    clip_frames,
                    *pred.shape[1:],
                )
                composite_faces = composite_generated_rois(
                    generated_clip,
                    batch["face"].to(device, non_blocking=True),
                    batch["roi_box"],
                )
                loss_sync, sync_similarity = stable_syncnet(
                    composite_faces,
                    batch["mel"].to(device, non_blocking=True),
                )

            loss_geometry_cycle_coord = pred.new_tensor(0.0)
            loss_geometry_cycle_teeth = pred.new_tensor(0.0)
            loss_geometry_cycle = pred.new_tensor(0.0)
            if geometry_probe is not None:
                with autocast_context(device, cfg):
                    generated_geometry = geometry_probe(
                        out["rgb"],
                        pose,
                    )
                loss_geometry_cycle_coord = F.smooth_l1_loss(
                    generated_geometry[:, :80].float(),
                    geometry[:, :80].float(),
                    beta=0.01,
                )
                loss_geometry_cycle_teeth = F.smooth_l1_loss(
                    generated_geometry[:, 80:81].float(),
                    geometry[:, 80:81].float(),
                    beta=0.05,
                )
                loss_geometry_cycle = (
                    loss_geometry_cycle_coord
                    + cfg.geometry_cycle_teeth_weight
                    * loss_geometry_cycle_teeth
                )

            loss_adv = pred.new_tensor(0.0)
            loss_feature_matching = pred.new_tensor(0.0)
            loss_d = pred.new_tensor(0.0)
            if gan_active and hq_indices.numel() > 0 and discriminator is not None:
                gan_pred = pred.index_select(0, hq_indices)
                gan_target = target_f.index_select(0, hq_indices)
                gan_outer = outer.index_select(0, hq_indices)
                gan_lip = out["geometry_lip_mask"].float().index_select(
                    0, hq_indices
                )
                gan_inner = out["geometry_inner_mouth_mask"].float().index_select(
                    0, hq_indices
                )
                real_disc_input = build_mouth_disc_input(
                    gan_target,
                    gan_outer,
                    gan_lip,
                    gan_inner,
                    cfg,
                )
                fake_disc_input = build_mouth_disc_input(
                    gan_pred,
                    gan_outer,
                    gan_lip,
                    gan_inner,
                    cfg,
                )
                if training and d_optimizer is not None:
                    set_requires_grad(discriminator, True)
                    d_optimizer.zero_grad(set_to_none=True)
                    with autocast_context(device, cfg):
                        real_logits, _ = discriminator(real_disc_input.detach())
                        fake_logits, _ = discriminator(fake_disc_input.detach())
                        loss_d = d_hinge_loss(
                            real_logits.float(), fake_logits.float()
                        )
                    if d_scaler is not None and d_scaler.is_enabled():
                        d_scaler.scale(loss_d).backward()
                        d_scaler.unscale_(d_optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            discriminator.parameters(), 1.0
                        )
                        d_scaler.step(d_optimizer)
                        d_scaler.update()
                    else:
                        loss_d.backward()
                        torch.nn.utils.clip_grad_norm_(
                            discriminator.parameters(), 1.0
                        )
                        d_optimizer.step()
                set_requires_grad(discriminator, False)
                with autocast_context(device, cfg):
                    fake_logits_g, fake_features = discriminator(fake_disc_input)
                with torch.no_grad():
                    _, real_features = discriminator(real_disc_input)
                loss_adv = g_hinge_loss(fake_logits_g.float())
                loss_feature_matching = feature_matching_loss(
                    real_features,
                    fake_features,
                ).float()
            if cfg.sync_warmup_epochs > 0:
                sync_ramp = min(
                    1.0,
                    max(0.0, (epoch - 1) / float(cfg.sync_warmup_epochs)),
                )
            else:
                sync_ramp = 1.0

            loss = (
                cfg.lambda_recon * loss_recon
                + cfg.lambda_hole * loss_hole
                + cfg.lambda_edge * loss_edge
                + cfg.lambda_laplacian * loss_lap
                + cfg.lambda_high_frequency * loss_hf
                + cfg.lambda_perceptual * loss_perc
                + cfg.lambda_outside * loss_outside
                + cfg.lambda_alpha_sparse * loss_alpha_sparse
                + cfg.lambda_confidence_sparse * loss_confidence_sparse
                + cfg.lambda_deformation * loss_deformation
                + cfg.lambda_lip_mask * loss_lip_mask
                + (cfg.lambda_adv * loss_adv if gan_active else 0.0)
                + (
                    cfg.lambda_feature_matching * loss_feature_matching
                    if gan_active
                    else 0.0
                )
                + effective_audio_rank_weight * loss_audio_rank
                + cfg.lambda_sync * sync_ramp * loss_sync
                + effective_geometry_cycle_weight * loss_geometry_cycle
            )
            if training:
                backward_loss = loss / accumulation_steps
                should_step = (step + 1) % accumulation_steps == 0 or (step + 1) == len(loader)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(backward_loss).backward()
                    if should_step:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    backward_loss.backward()
                    if should_step:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

        values = {
            "loss": loss,
            "recon": loss_recon,
            "hole": loss_hole,
            "edge": loss_edge,
            "laplacian": loss_lap,
            "high_frequency": loss_hf,
            "perceptual": loss_perc,
            "outside": loss_outside,
            "alpha_sparse": loss_alpha_sparse,
            "confidence_sparse": loss_confidence_sparse,
            "deformation": loss_deformation,
            "lip_mask": loss_lip_mask,
            "audio_rank": loss_audio_rank,
            "audio_rank_correct": correct_distance,
            "audio_rank_wrong": wrong_distance,
            "audio_rank_samples": audio_rank_samples,
            "audio_effect": audio_effect,
            "sync": loss_sync,
            "sync_similarity": sync_similarity,
            "geometry_cycle": loss_geometry_cycle,
            "geometry_cycle_coord": loss_geometry_cycle_coord,
            "geometry_cycle_teeth": loss_geometry_cycle_teeth,
            "adv": loss_adv,
            "feature_matching": loss_feature_matching,
            "d_loss": loss_d,
            "rgb_quality_weight": quality_weights.mean(),
            "hq_fraction": hq_mask.float().mean(),
            "mse": F.mse_loss(pred.detach(), target_f),
        }
        batch_size = target.shape[0]
        for name, value in values.items():
            totals[name] += float(value.detach()) * batch_size
        total_count += batch_size
        domain_names = [str(name) for name in batch.get("dataset_name", [])]
        if len(domain_names) != batch_size:
            domain_names = ["all"] * batch_size
        full_mse = (pred.detach() - target_f).square().flatten(1).mean(dim=1)
        mouth_error = (pred.detach() - target_f).square() * outer
        mouth_mse = mouth_error.flatten(1).sum(dim=1) / outer.expand_as(
            mouth_error
        ).flatten(1).sum(dim=1).clamp_min(1.0)
        for index, domain_name in enumerate(domain_names):
            labels = [domain_name]
            if bool(secondary_mask[index]):
                labels.append(
                    f"{domain_name}_hq"
                    if bool(hq_mask[index])
                    else f"{domain_name}_lq"
                )
            for label in labels:
                domain = domain_sums.setdefault(
                    label,
                    {"count": 0.0, "mse": 0.0, "mouth_mse": 0.0},
                )
                domain["count"] += 1.0
                domain["mse"] += float(full_mse[index])
                domain["mouth_mse"] += float(mouth_mse[index])
        if preview is None:
            preview_batch = {
                key: value.detach().cpu() if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            preview_batch["source"] = source.detach().cpu()
            preview_batch["reference"] = reference.detach().cpu()
            preview_batch["target"] = target.detach().cpu()
            preview = (
                preview_batch,
                {
                    key: value.detach().cpu()
                    for key, value in out.items()
                    if torch.is_tensor(value)
                },
            )

    metrics = {name: value / max(1, total_count) for name, value in totals.items()}
    metrics["psnr"] = -10.0 * float(np.log10(max(metrics["mse"], 1e-12)))
    metrics["effective_audio_rank_weight"] = effective_audio_rank_weight
    metrics["effective_geometry_cycle_weight"] = (
        effective_geometry_cycle_weight
    )
    for dataset_name, count in sorted(dataset_counts.items()):
        metrics[f"dataset_fraction_{dataset_name}"] = count / max(
            1,
            sum(dataset_counts.values()),
        )
    for domain_name, domain in sorted(domain_sums.items()):
        safe_name = domain_name.lower().replace(" ", "_")
        count = max(1.0, domain["count"])
        domain_mse = domain["mse"] / count
        domain_mouth_mse = domain["mouth_mse"] / count
        metrics[f"samples_{safe_name}"] = domain["count"]
        metrics[f"psnr_{safe_name}"] = -10.0 * float(
            np.log10(max(domain_mse, 1e-12))
        )
        metrics[f"mouth_psnr_{safe_name}"] = -10.0 * float(
            np.log10(max(domain_mouth_mse, 1e-12))
        )
    metrics["gan_active"] = float(gan_active)
    return metrics, preview


def save_checkpoint(
    path: Path,
    model: AudioFiLMDINetGenerator,
    discriminator: PatchDiscriminator | None,
    optimizer: torch.optim.Optimizer,
    d_optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    d_scaler: torch.amp.GradScaler | None,
    cfg: TrainV8Config,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "discriminator": (
                discriminator.state_dict() if discriminator is not None else None
            ),
            "optimizer": optimizer.state_dict(),
            "d_optimizer": (
                d_optimizer.state_dict() if d_optimizer is not None else None
            ),
            "scaler": scaler.state_dict(),
            "d_scaler": d_scaler.state_dict() if d_scaler is not None else None,
            "config": asdict(cfg),
            "epoch": epoch,
            "metrics": metrics,
            "stage": "pose_aware_roi_generator_v8_audio_film",
        },
        path,
    )


def parse_args() -> TrainV8Config:
    parser = argparse.ArgumentParser(
        description="Train source-swapped geometry/pose/audio-conditioned DINet V8."
    )
    for field, value in asdict(TrainV8Config()).items():
        argument = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(
                argument,
                action=argparse.BooleanOptionalAction,
                default=value,
            )
        else:
            parser.add_argument(argument, type=type(value), default=value)
    return TrainV8Config(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    output_dir = Path(cfg.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2),
        encoding="utf-8",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = None
    if not cfg.eval_only:
        print("building_train_loader...", flush=True)
        train_loader = make_v8_loader(cfg, "train")
    print("building_val_loader...", flush=True)
    val_loader = make_v8_loader(cfg, "val")
    print("data_loaders_ready", flush=True)
    model = build_model(cfg).to(device)
    discriminator = (
        PatchDiscriminator(in_channels=5, base_channels=cfg.disc_channels).to(device)
        if cfg.use_mouth_gan
        else None
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    d_optimizer = (
        torch.optim.AdamW(
            discriminator.parameters(),
            lr=cfg.disc_lr,
            betas=(0.0, 0.99),
            weight_decay=0.0,
        )
        if discriminator is not None
        else None
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=bool(cfg.amp and cfg.amp_dtype == "fp16" and device.type == "cuda"),
    )
    d_scaler = torch.amp.GradScaler(
        "cuda",
        enabled=bool(
            discriminator is not None
            and cfg.amp
            and cfg.amp_dtype == "fp16"
            and device.type == "cuda"
        ),
    )
    start_epoch = 1
    if cfg.init_checkpoint and cfg.resume_checkpoint:
        raise ValueError("Use only one of --init-checkpoint and --resume-checkpoint")
    if cfg.init_checkpoint:
        missing, unexpected = load_visual_weights(model, cfg.init_checkpoint, device)
        print(
            f"initialized_visual_weights={cfg.init_checkpoint} "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        )
    if cfg.resume_checkpoint:
        payload = torch.load(
            cfg.resume_checkpoint,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        if "scaler" in payload:
            scaler.load_state_dict(payload["scaler"])
        if discriminator is not None and payload.get("discriminator") is not None:
            discriminator.load_state_dict(payload["discriminator"], strict=True)
        if d_optimizer is not None and payload.get("d_optimizer") is not None:
            d_optimizer.load_state_dict(payload["d_optimizer"])
        if payload.get("d_scaler") is not None:
            d_scaler.load_state_dict(payload["d_scaler"])
        start_epoch = int(payload.get("epoch", 0)) + 1
    if (
        not cfg.init_checkpoint
        and not cfg.resume_checkpoint
        and not cfg.eval_only
    ):
        print("initialized_visual_weights=random", flush=True)
    if cfg.eval_only:
        if not cfg.eval_checkpoint:
            raise ValueError("--eval-only requires --eval-checkpoint")
        payload = torch.load(
            cfg.eval_checkpoint,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(payload.get("model", payload), strict=True)
        if discriminator is not None and payload.get("discriminator") is not None:
            discriminator.load_state_dict(payload["discriminator"], strict=True)
        start_epoch = int(payload.get("epoch", 0))
    if cfg.freeze_motion_conditioning:
        frozen_modules = (
            model.geometry_encoder,
            model.audio_encoder,
            model.motion_fusion,
            model.spatial_encoder,
        )
        for module in frozen_modules:
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        print(
            "frozen_motion_conditioning="
            "geometry_encoder,audio_encoder,motion_fusion,spatial_encoder"
        )
    if cfg.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        if discriminator is not None:
            discriminator = discriminator.to(memory_format=torch.channels_last)
    perceptual = (
        VggPerceptualLoss().to(device).eval()
        if cfg.lambda_perceptual > 0
        else None
    )
    stable_syncnet = None
    if cfg.lambda_sync > 0:
        if (
            cfg.sync_num_frames != StableSyncNetLoss.num_frames
            or cfg.sync_fps != 25.0
        ):
            raise ValueError(
                "The released Stable SyncNet requires exactly 16 frames sampled at 25 fps"
            )
        sync_checkpoint = Path(cfg.sync_checkpoint)
        if not sync_checkpoint.exists():
            raise FileNotFoundError(
                f"Stable SyncNet checkpoint is missing: {sync_checkpoint}"
            )
        sync_dtype = (
            torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
        )
        stable_syncnet = StableSyncNetLoss(
            checkpoint_path=sync_checkpoint,
            device=device,
            dtype=sync_dtype,
            gradient_checkpointing=cfg.sync_gradient_checkpointing,
        ).eval()

    geometry_probe = None
    if cfg.lambda_geometry_cycle > 0:
        probe_checkpoint = Path(cfg.geometry_probe_checkpoint)
        if not probe_checkpoint.exists():
            raise FileNotFoundError(
                "Frozen RGB-to-geometry consistency requires a pretrained "
                f"probe checkpoint: {probe_checkpoint}"
            )
        probe_payload = torch.load(
            probe_checkpoint,
            map_location=device,
            weights_only=False,
        )
        geometry_probe = GeometryImageProbe(
            cfg.geometry_probe_base_channels
        ).to(device)
        geometry_probe.load_state_dict(
            probe_payload.get("model", probe_payload),
            strict=True,
        )
        geometry_probe.eval()
        for parameter in geometry_probe.parameters():
            parameter.requires_grad_(False)
        print(
            f"frozen_geometry_probe={probe_checkpoint} "
            f"cycle_weight={cfg.lambda_geometry_cycle} "
            f"cycle_warmup={cfg.geometry_cycle_warmup_epochs}"
        )

    if cfg.eval_only:
        val_metrics, preview = run_epoch(
            model,
            discriminator,
            val_loader,
            None,
            None,
            device,
            cfg,
            perceptual,
            stable_syncnet,
            geometry_probe,
            None,
            None,
            start_epoch,
        )
        eval_path = output_dir / "evaluation.json"
        eval_path.write_text(
            json.dumps(val_metrics, indent=2),
            encoding="utf-8",
        )
        if preview is not None:
            save_preview(output_dir / "evaluation_preview.jpg", preview[0], preview[1])
        print(json.dumps(val_metrics, indent=2), flush=True)
        print(f"evaluation_saved={eval_path}", flush=True)
        return

    history_path = output_dir / "history.json"
    history = (
        json.loads(history_path.read_text(encoding="utf-8"))
        if history_path.exists()
        else []
    )
    prior_scores = [
        float(row["val"][cfg.best_metric])
        for row in history
        if cfg.best_metric in row.get("val", {})
    ]
    if prior_scores:
        best = max(prior_scores) if cfg.best_mode == "max" else min(prior_scores)
    else:
        best = -float("inf") if cfg.best_mode == "max" else float("inf")
    print(
        f"device={device} train_samples="
        f"{len(train_loader.dataset) if train_loader is not None else 0} "
        f"val_samples={len(val_loader.dataset)} "
        f"references={cfg.reference_count} "
        f"audio_contexts={parse_audio_contexts(cfg.audio_contexts)} "
        f"source_swap={cfg.source_swap_probability} audio_rank={cfg.lambda_audio_rank} "
        f"audio_rank_warmup={cfg.audio_rank_warmup_epochs} "
        f"geometry_cycle={cfg.lambda_geometry_cycle}"
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    discriminator_parameters = (
        sum(parameter.numel() for parameter in discriminator.parameters())
        if discriminator is not None
        else 0
    )
    print(
        f"model_parameters={total_parameters:,} "
        f"trainable_parameters={trainable_parameters:,} "
        f"discriminator_parameters={discriminator_parameters:,}",
        flush=True,
    )
    if start_epoch > cfg.epochs:
        checkpoint_epoch = start_epoch - 1
        raise ValueError(
            f"Nothing to train: resume checkpoint is already at epoch "
            f"{checkpoint_epoch}, but --epochs={cfg.epochs}. Set --epochs "
            f"to at least {start_epoch} to continue."
        )

    for epoch in range(start_epoch, cfg.epochs + 1):
        if train_loader is None:
            raise RuntimeError("Training loader was not initialized")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_metrics, _ = run_epoch(
            model,
            discriminator,
            train_loader,
            optimizer,
            d_optimizer,
            device,
            cfg,
            perceptual,
            stable_syncnet,
            geometry_probe,
            scaler,
            d_scaler,
            epoch,
        )
        val_metrics, preview = run_epoch(
            model,
            discriminator,
            val_loader,
            None,
            None,
            device,
            cfg,
            perceptual,
            stable_syncnet,
            geometry_probe,
            None,
            None,
            epoch,
        )
        if device.type == "cuda":
            val_metrics["cuda_peak_allocated_gb"] = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
            )
            val_metrics["cuda_peak_reserved_gb"] = (
                torch.cuda.max_memory_reserved(device) / (1024**3)
            )
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        score = float(val_metrics[cfg.best_metric])
        improved = score > best if cfg.best_mode == "max" else score < best
        if improved:
            best = score
            save_checkpoint(
                output_dir / "checkpoint_best.pth",
                model,
                discriminator,
                optimizer,
                d_optimizer,
                scaler,
                d_scaler,
                cfg,
                epoch,
                val_metrics,
            )
        save_checkpoint(
            output_dir / "checkpoint_last.pth",
            model,
            discriminator,
            optimizer,
            d_optimizer,
            scaler,
            d_scaler,
            cfg,
            epoch,
            val_metrics,
        )
        if epoch % max(1, cfg.save_every) == 0 or epoch == cfg.epochs:
            save_checkpoint(
                output_dir / f"checkpoint_epoch_{epoch:03d}.pth",
                model,
                discriminator,
                optimizer,
                d_optimizer,
                scaler,
                d_scaler,
                cfg,
                epoch,
                val_metrics,
            )
            if preview is not None:
                save_preview(
                    output_dir / "previews" / f"epoch_{epoch:03d}.jpg",
                    preview[0],
                    preview[1],
                )
        print(
            f"epoch={epoch:03d} val_loss={val_metrics['loss']:.5f} "
            f"val_psnr={val_metrics['psnr']:.2f} "
            f"hdtf_psnr={val_metrics.get('psnr_hdtf', 0.0):.2f} "
            f"vox_psnr={val_metrics.get('psnr_voxceleb2', 0.0):.2f} "
            f"vox_hq_mouth_psnr="
            f"{val_metrics.get('mouth_psnr_voxceleb2_hq', 0.0):.2f} "
            f"vox_lq_mouth_psnr="
            f"{val_metrics.get('mouth_psnr_voxceleb2_lq', 0.0):.2f} "
            f"adv={train_metrics['adv']:.5f} "
            f"d_loss={train_metrics['d_loss']:.5f} "
            f"hq_fraction={train_metrics['hq_fraction']:.3f} "
            f"train_audio_rank={train_metrics['audio_rank']:.5f} "
            f"rank_samples={train_metrics['audio_rank_samples']:.1f} "
            f"audio_effect={val_metrics['audio_effect']:.5f} "
            f"rank_weight={train_metrics['effective_audio_rank_weight']:.4f} "
            f"val_sync={val_metrics['sync_similarity']:.5f} "
            f"cuda_peak_allocated_gb="
            f"{val_metrics.get('cuda_peak_allocated_gb', 0.0):.2f} "
            f"cuda_peak_reserved_gb="
            f"{val_metrics.get('cuda_peak_reserved_gb', 0.0):.2f}"
        )


if __name__ == "__main__":
    main()
