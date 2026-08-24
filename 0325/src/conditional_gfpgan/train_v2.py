from __future__ import annotations

import argparse
import json
import math
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, RandomSampler, Subset
from tqdm import tqdm

from pose_aware_roi_generator.audio_conditioning import AudioWindowSpec
from pose_aware_roi_generator.stable_syncnet_loss import StableSyncNetLoss

from .dataset_v2 import ConditionalGFPGANV2Dataset
from .losses import charbonnier, edge_loss, laplacian_loss, masked_mean
from .model_v2 import ConditionalGFPGANEnhancerV2, load_gfpgan_prior
from .sync_dataset_v2 import ConditionalGFPGANSyncClipDataset
from .train import crop_rois, load_probe


@dataclass
class TrainConfig:
    train_manifest: str
    val_manifest: str
    out_dir: str
    vendor_root: str
    gfpgan_checkpoint: str
    geometry_probe_checkpoint: str
    init_checkpoint: str = ""
    resume_checkpoint: str = ""
    stage: str = "adapters"
    epochs: int = 5
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_workers: int = 0
    prefetch_factor: int = 4
    sync_num_workers: int = 2
    sync_prefetch_factor: int = 2
    sync_frame_chunk: int = 4
    train_samples_per_epoch: int = 2500
    val_samples: int = 250
    channels_last: bool = True
    fused_optimizer: bool = True
    lr: float = 1e-4
    weight_decay: float = 1e-4
    amp: bool = True
    seed: int = 42
    rank_every: int = 2
    rank_margin: float = 0.002
    sync_checkpoint: str = "0325/checkpoints/latentsync/stable_syncnet.pt"
    sync_probe_root: str = r"C:\LipSyncAnim_HDTF_ProbeData"
    sync_hdtf_root: str = r"D:\LipSyncAnim_HDTF"
    sync_every: int = 8
    sync_train_clips: int = 2000
    sync_val_clips: int = 8
    sync_clip_stride: int = 8
    sync_rank_margin: float = 0.05
    sync_counterfactual_every: int = 4
    lambda_recon: float = 1.0
    lambda_mouth: float = 4.0
    lambda_edge: float = 1.0
    lambda_laplacian: float = 1.0
    lambda_outside: float = 2.0
    lambda_geometry: float = 2.0
    lambda_teeth: float = 1.0
    lambda_condition_decode: float = 0.25
    lambda_geometry_rank: float = 0.5
    lambda_teeth_rank: float = 0.5
    lambda_audio_rank: float = 0.5
    lambda_sync: float = 0.10
    lambda_sync_rank: float = 0.10
    lambda_sync_input_rank: float = 0.10
    lambda_sync_recon: float = 1.0
    save_every: int = 1


def make_dataset(path: str, training: bool) -> ConditionalGFPGANV2Dataset:
    return ConditionalGFPGANV2Dataset(
        path,
        training=training,
        audio_spec=AudioWindowSpec(
            video_to_audio_scale=2.0,
            contexts=(1, 2, 3),
            speed_aware=True,
        ),
    )


def make_loader(dataset, cfg: TrainConfig, training: bool) -> DataLoader:
    sampler = None
    shuffle = training
    if training and 0 < cfg.train_samples_per_epoch < len(dataset):
        generator = torch.Generator().manual_seed(cfg.seed)
        sampler = RandomSampler(
            dataset,
            replacement=False,
            num_samples=cfg.train_samples_per_epoch,
            generator=generator,
        )
        shuffle = False
    elif not training and 0 < cfg.val_samples < len(dataset):
        indices = np.linspace(0, len(dataset) - 1, cfg.val_samples, dtype=np.int64)
        dataset = Subset(dataset, indices.tolist())
    options = {}
    if cfg.num_workers > 0:
        options["prefetch_factor"] = cfg.prefetch_factor
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        drop_last=training and len(dataset) >= cfg.batch_size,
        **options,
    )


def make_sync_loader(cfg: TrainConfig, training: bool) -> DataLoader:
    dataset = ConditionalGFPGANSyncClipDataset(
        probe_root=cfg.sync_probe_root,
        hdtf_root=cfg.sync_hdtf_root,
        split_name="train" if training else "val",
        max_samples=cfg.sync_train_clips if training else cfg.sync_val_clips,
        clip_stride=cfg.sync_clip_stride,
        seed=cfg.seed + (0 if training else 1),
    )
    options = {}
    if cfg.sync_num_workers > 0:
        options["prefetch_factor"] = cfg.sync_prefetch_factor
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=training,
        num_workers=cfg.sync_num_workers,
        pin_memory=True,
        persistent_workers=cfg.sync_num_workers > 0,
        **options,
    )


def autocast_context(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def set_convolution_channels_last(module: torch.nn.Module) -> None:
    """Convert only rank-4 tensors; StyleGAN also owns non-image parameters."""
    with torch.no_grad():
        for parameter in module.parameters():
            if parameter.ndim == 4:
                parameter.data = parameter.data.contiguous(
                    memory_format=torch.channels_last
                )
        for child in module.modules():
            for name, buffer in child._buffers.items():
                if buffer is not None and buffer.ndim == 4:
                    child._buffers[name] = buffer.contiguous(
                        memory_format=torch.channels_last
                    )


def per_sample_masked_l1(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    expanded = mask.expand_as(prediction)
    numerator = ((prediction - target).abs() * expanded).flatten(1).sum(1)
    denominator = expanded.flatten(1).sum(1).clamp_min(1.0)
    return numerator / denominator


def wrong_geometry(geometry: torch.Tensor) -> torch.Tensor:
    if geometry.shape[0] > 1:
        wrong = torch.roll(geometry, shifts=1, dims=0).clone()
    else:
        wrong = geometry.clone()
        points = wrong[:, :80].reshape(-1, 40, 2).clone()
        center = points.mean(dim=1, keepdim=True)
        points[..., 1] = center[..., 1] + 0.60 * (points[..., 1] - center[..., 1])
        wrong[:, :80] = points.flatten(1)
    wrong[:, 80] = 1.0 - geometry[:, 80]
    return wrong


def wrong_audio(audio: torch.Tensor) -> torch.Tensor:
    if audio.shape[0] > 1:
        return torch.roll(audio, shifts=1, dims=0)
    # Time reversal preserves feature scale while invalidating local phonetic order.
    return torch.flip(audio, dims=[-2])


def forward_model(model, batch, geometry=None, audio=None):
    return model(
        batch["raw_face"],
        batch["raw_alpha"],
        batch["geometry81"] if geometry is None else geometry,
        batch["pose6"],
        batch["projection63"],
        batch["roi_box"],
        batch["audio_window"] if audio is None else audio,
    )


def prepare_sync_batch(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    boxes_xyxy_cpu = batch["roi_box_xyxy"] * 2
    box_values = boxes_xyxy_cpu.tolist()
    target = batch["target_face"].to(device, non_blocking=True)
    batch_size, frames = target.shape[:2]
    target_512 = F.interpolate(
        target.flatten(0, 1), (512, 512), mode="bicubic", align_corners=False
    ).view(batch_size, frames, 3, 512, 512).clamp(0.0, 1.0)
    boxes_xyxy = boxes_xyxy_cpu.to(device, non_blocking=True)
    boxes_xywh = boxes_xyxy.clone()
    boxes_xywh[..., 2] = boxes_xyxy[..., 2] - boxes_xyxy[..., 0]
    boxes_xywh[..., 3] = boxes_xyxy[..., 3] - boxes_xyxy[..., 1]
    raw = target_512.clone()
    alpha = target_512.new_zeros((batch_size, frames, 1, 512, 512))

    # Shift real mouth patches by four frames. The raw clip is visually valid
    # but temporally/phonemically wrong, so target audio and geometry are needed.
    for batch_index in range(batch_size):
        for frame_index in range(frames):
            source_index = (frame_index + 4) % frames
            sx1, sy1, sx2, sy2 = [
                int(value) for value in box_values[batch_index][source_index]
            ]
            tx1, ty1, tx2, ty2 = [
                int(value) for value in box_values[batch_index][frame_index]
            ]
            source_patch = target_512[
                batch_index : batch_index + 1,
                source_index,
                :,
                sy1:sy2,
                sx1:sx2,
            ]
            source_patch = F.interpolate(
                source_patch,
                size=(ty2 - ty1, tx2 - tx1),
                mode="bicubic",
                align_corners=False,
            )[0]
            raw[batch_index, frame_index, :, ty1:ty2, tx1:tx2] = source_patch
            alpha[batch_index, frame_index, :, ty1:ty2, tx1:tx2] = 1.0
    return {
        "raw_face": raw.flatten(0, 1),
        "raw_alpha": alpha.flatten(0, 1),
        "target_face": target_512,
        "geometry81": batch["geometry81"].to(device, non_blocking=True).flatten(0, 1),
        "pose6": batch["pose6"].to(device, non_blocking=True).flatten(0, 1),
        "projection63": batch["projection63"].to(device, non_blocking=True).flatten(0, 1),
        "roi_box": boxes_xywh.flatten(0, 1),
        "audio_window": batch["audio_window"].to(device, non_blocking=True).flatten(0, 1),
        "mel": batch["mel"].to(device, non_blocking=True),
        "clip_shape": (batch_size, frames),
    }


def checkpointed_sync_forward(
    model: ConditionalGFPGANEnhancerV2,
    batch: dict[str, torch.Tensor],
    training: bool,
    frame_chunk: int,
    channels_last: bool,
) -> torch.Tensor:
    keys = (
        "raw_face",
        "raw_alpha",
        "geometry81",
        "pose6",
        "projection63",
        "roi_box",
        "audio_window",
    )

    def enhanced_only(*values):
        if channels_last:
            values = list(values)
            values[0] = values[0].contiguous(memory_format=torch.channels_last)
            values[1] = values[1].contiguous(memory_format=torch.channels_last)
        return model(*values)["enhanced"]

    frames = []
    chunk_size = max(1, int(frame_chunk))
    for frame_index in range(0, batch["raw_face"].shape[0], chunk_size):
        frame_end = min(frame_index + chunk_size, batch["raw_face"].shape[0])
        values = tuple(batch[key][frame_index:frame_end] for key in keys)
        if training:
            enhanced = checkpoint(
                enhanced_only,
                *values,
                use_reentrant=False,
                preserve_rng_state=True,
            )
        else:
            enhanced = enhanced_only(*values)
        frames.append(enhanced)
    batch_size, clip_frames = batch["clip_shape"]
    return torch.cat(frames, dim=0).view(batch_size, clip_frames, 3, 512, 512)


def stable_sync_losses(
    model: ConditionalGFPGANEnhancerV2,
    stable_syncnet: StableSyncNetLoss,
    raw_batch: dict,
    device: torch.device,
    cfg: TrainConfig,
    training: bool,
    input_counterfactual: bool,
) -> dict[str, torch.Tensor]:
    batch = prepare_sync_batch(raw_batch, device)
    enhanced = checkpointed_sync_forward(
        model, batch, training, cfg.sync_frame_chunk, cfg.channels_last
    )
    vision = stable_syncnet.visual_embedding(enhanced)
    audio = stable_syncnet.audio_embedding(batch["mel"])
    similarity = F.cosine_similarity(vision, audio, dim=1)
    wrong_mel = (
        torch.roll(batch["mel"], shifts=1, dims=0)
        if batch["mel"].shape[0] > 1
        else torch.roll(batch["mel"], shifts=16, dims=-1)
    )
    wrong_audio_embedding = stable_syncnet.audio_embedding(wrong_mel)
    wrong_similarity = F.cosine_similarity(vision, wrong_audio_embedding, dim=1)
    loss_sync = (1.0 - similarity).mean()
    loss_sync_rank = F.relu(
        cfg.sync_rank_margin + wrong_similarity - similarity
    ).mean()
    loss_sync_input_rank = similarity.new_tensor(0.0)
    input_wrong_similarity = similarity.detach()
    input_audio_effect = similarity.new_tensor(0.0)
    if input_counterfactual:
        batch_size, clip_frames = batch["clip_shape"]
        wrong_batch = dict(batch)
        audio_shape = batch["audio_window"].shape[1:]
        clip_audio = batch["audio_window"].view(
            batch_size, clip_frames, *audio_shape
        )
        wrong_batch["audio_window"] = torch.roll(
            clip_audio, shifts=4, dims=1
        ).flatten(0, 1)
        wrong_enhanced = checkpointed_sync_forward(
            model,
            wrong_batch,
            training,
            cfg.sync_frame_chunk,
            cfg.channels_last,
        )
        wrong_vision = stable_syncnet.visual_embedding(wrong_enhanced)
        input_wrong_similarity = F.cosine_similarity(
            wrong_vision, audio, dim=1
        )
        loss_sync_input_rank = F.relu(
            cfg.sync_rank_margin + input_wrong_similarity - similarity
        ).mean()
        alpha_flat = batch["raw_alpha"]
        input_audio_effect = per_sample_masked_l1(
            wrong_enhanced.flatten(0, 1),
            enhanced.detach().flatten(0, 1),
            alpha_flat,
        ).mean()
    target = batch["target_face"]
    alpha = batch["raw_alpha"].view(*target.shape[:2], 1, 512, 512)
    loss_sync_recon = charbonnier(
        enhanced.flatten(0, 1), target.flatten(0, 1), alpha.flatten(0, 1)
    )
    return {
        "loss": (
            cfg.lambda_sync * loss_sync
            + cfg.lambda_sync_rank * loss_sync_rank
            + cfg.lambda_sync_input_rank * loss_sync_input_rank
            + cfg.lambda_sync_recon * loss_sync_recon
        ),
        "sync": loss_sync,
        "sync_rank": loss_sync_rank,
        "sync_input_rank": loss_sync_input_rank,
        "sync_recon": loss_sync_recon,
        "sync_similarity": similarity.mean(),
        "sync_wrong_similarity": wrong_similarity.mean(),
        "sync_advantage": (similarity - wrong_similarity).mean(),
        "sync_input_wrong_similarity": input_wrong_similarity.mean(),
        "sync_input_advantage": (similarity - input_wrong_similarity).mean(),
        "sync_input_audio_effect": input_audio_effect,
    }


def save_preview(path: Path, batch: dict, output: dict) -> None:
    residual = (output["residual"][0] * 2.0 + 0.5).clamp(0.0, 1.0)
    masks = output["alpha"][0].expand(3, -1, -1)
    tiles = [
        batch["raw_face_clean"][0],
        batch["raw_face"][0],
        output["prior"][0],
        residual,
        output["enhanced"][0],
        batch["target_face"][0],
        output["core"][0].expand(3, -1, -1),
        masks,
    ]
    images = []
    for tensor in tiles:
        image = np.uint8(
            np.clip(tensor.detach().cpu().permute(1, 2, 0).numpy(), 0, 1) * 255 + 0.5
        )
        images.append(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    canvas = np.concatenate(
        [np.concatenate(images[:4], axis=1), np.concatenate(images[4:], axis=1)],
        axis=0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])


def run_epoch(
    model: ConditionalGFPGANEnhancerV2,
    loader: DataLoader,
    probe,
    optimizer,
    scaler,
    device: torch.device,
    cfg: TrainConfig,
    epoch: int,
    stable_syncnet: StableSyncNetLoss | None = None,
    sync_loader: DataLoader | None = None,
):
    training = optimizer is not None
    model.train(training)
    probe.eval()
    totals: dict[str, torch.Tensor] = {}
    sync_totals: dict[str, torch.Tensor] = {}
    sync_count = 0
    count = 0
    preview = None
    sync_iterator = iter(sync_loader) if sync_loader is not None else None
    accumulation = max(1, cfg.gradient_accumulation_steps)
    if training:
        optimizer.zero_grad(set_to_none=True)
    grad_context = nullcontext() if training else torch.no_grad()
    with grad_context:
        for step, batch in enumerate(
            tqdm(loader, desc="enhancer_v2_train" if training else "enhancer_v2_val", leave=False)
        ):
            tensor_keys = (
                "raw_face",
                "raw_face_clean",
                "raw_alpha",
                "target_face",
                "geometry81",
                "pose6",
                "projection63",
                "roi_box",
                "audio_window",
            )
            for key in tensor_keys:
                batch[key] = batch[key].to(device, non_blocking=True)
            if cfg.channels_last:
                for key in (
                    "raw_face",
                    "raw_face_clean",
                    "raw_alpha",
                    "target_face",
                ):
                    batch[key] = batch[key].contiguous(
                        memory_format=torch.channels_last
                    )
            with autocast_context(device, cfg.amp):
                output = forward_model(model, batch)
                prediction = output["enhanced"]
                target = batch["target_face"]
                support = output["support"].detach()
                outside = 1.0 - support
                loss_recon = charbonnier(prediction, target)
                loss_mouth = charbonnier(prediction, target, support)
                loss_edge = edge_loss(prediction, target, support)
                loss_laplacian_value = laplacian_loss(prediction, target, support)
                loss_outside = masked_mean(
                    (prediction - batch["raw_face"]).abs(), outside
                )

                enhanced_roi = crop_rois(prediction, batch["roi_box"])
                if cfg.channels_last:
                    enhanced_roi = enhanced_roi.contiguous(
                        memory_format=torch.channels_last
                    )
                predicted_geometry = probe(enhanced_roi, batch["pose6"])
                geometry_coord = F.smooth_l1_loss(
                    predicted_geometry[:, :80].float(),
                    batch["geometry81"][:, :80].float(),
                    beta=0.01,
                )
                teeth_loss = F.smooth_l1_loss(
                    predicted_geometry[:, 80:81].float(),
                    batch["geometry81"][:, 80:81].float(),
                    beta=0.05,
                )
                decode_coord = F.smooth_l1_loss(
                    output["decoded_geometry81"][:, :80].float(),
                    batch["geometry81"][:, :80].float(),
                    beta=0.01,
                )
                decode_teeth = F.smooth_l1_loss(
                    output["decoded_geometry81"][:, 80:81].float(),
                    batch["geometry81"][:, 80:81].float().clamp(0.0, 1.0),
                    beta=0.05,
                )
                condition_decode = decode_coord + 0.25 * decode_teeth

                zero = prediction.new_tensor(0.0)
                geometry_rank = zero
                teeth_rank = zero
                audio_rank = zero
                geometry_advantage = zero
                teeth_advantage = zero
                audio_advantage = zero
                audio_effect = zero
                do_rank = cfg.rank_every > 0 and step % cfg.rank_every == 0
                if do_rank:
                    rank_phase = (step // cfg.rank_every) % 2
                    if rank_phase == 0:
                        negative = forward_model(
                            model, batch, geometry=wrong_geometry(batch["geometry81"])
                        )
                        negative_probe = probe(
                            crop_rois(negative["enhanced"], batch["roi_box"]),
                            batch["pose6"],
                        )
                        positive_coord_error = (
                            predicted_geometry[:, :80] - batch["geometry81"][:, :80]
                        ).abs().mean(1)
                        negative_coord_error = (
                            negative_probe[:, :80] - batch["geometry81"][:, :80]
                        ).abs().mean(1)
                        positive_teeth_error = (
                            predicted_geometry[:, 80] - batch["geometry81"][:, 80]
                        ).abs()
                        negative_teeth_error = (
                            negative_probe[:, 80] - batch["geometry81"][:, 80]
                        ).abs()
                        geometry_rank = F.relu(
                            cfg.rank_margin + positive_coord_error - negative_coord_error
                        ).mean()
                        teeth_rank = F.relu(
                            cfg.rank_margin + positive_teeth_error - negative_teeth_error
                        ).mean()
                        geometry_advantage = (negative_coord_error - positive_coord_error).mean()
                        teeth_advantage = (negative_teeth_error - positive_teeth_error).mean()
                    else:
                        negative = forward_model(
                            model, batch, audio=wrong_audio(batch["audio_window"])
                        )
                        positive_error = per_sample_masked_l1(prediction, target, support)
                        negative_error = per_sample_masked_l1(
                            negative["enhanced"], target, support
                        )
                        audio_rank = F.relu(
                            cfg.rank_margin + positive_error - negative_error
                        ).mean()
                        audio_advantage = (negative_error - positive_error).mean()
                        audio_effect = per_sample_masked_l1(
                            negative["enhanced"], prediction, support
                        ).mean()

                loss = (
                    cfg.lambda_recon * loss_recon
                    + cfg.lambda_mouth * loss_mouth
                    + cfg.lambda_edge * loss_edge
                    + cfg.lambda_laplacian * loss_laplacian_value
                    + cfg.lambda_outside * loss_outside
                    + cfg.lambda_geometry * geometry_coord
                    + cfg.lambda_teeth * teeth_loss
                    + cfg.lambda_condition_decode * condition_decode
                    + cfg.lambda_geometry_rank * geometry_rank
                    + cfg.lambda_teeth_rank * teeth_rank
                    + cfg.lambda_audio_rank * audio_rank
                )
                sync_values = {
                    name: zero
                    for name in (
                        "sync",
                        "sync_rank",
                        "sync_input_rank",
                        "sync_recon",
                        "sync_similarity",
                        "sync_wrong_similarity",
                        "sync_advantage",
                        "sync_input_wrong_similarity",
                        "sync_input_advantage",
                        "sync_input_audio_effect",
                    )
                }
                do_sync = stable_syncnet is not None and sync_iterator is not None and (
                    (training and (step + 1) % max(1, cfg.sync_every) == 0)
                    or (not training and step < cfg.sync_val_clips)
                )
                if do_sync and not training:
                    try:
                        sync_batch = next(sync_iterator)
                    except StopIteration:
                        sync_iterator = iter(sync_loader)
                        sync_batch = next(sync_iterator)
                    sync_values = stable_sync_losses(
                        model,
                        stable_syncnet,
                        sync_batch,
                        device,
                        cfg,
                        training,
                        input_counterfactual=(
                            not training
                            or sync_count % max(1, cfg.sync_counterfactual_every) == 0
                        ),
                    )
                    loss = loss + sync_values["loss"]
                    for name in (
                        "sync",
                        "sync_rank",
                        "sync_input_rank",
                        "sync_recon",
                        "sync_similarity",
                        "sync_wrong_similarity",
                        "sync_advantage",
                        "sync_input_wrong_similarity",
                        "sync_input_advantage",
                        "sync_input_audio_effect",
                    ):
                        sync_totals[name] = sync_totals.get(
                            name, sync_values[name].new_zeros(())
                        ) + sync_values[name].detach()
                    sync_count += 1

            if training:
                backward = loss / accumulation
                should_step = (step + 1) % accumulation == 0 or step + 1 == len(loader)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(backward).backward()
                else:
                    backward.backward()

                # Backpropagate the long SyncNet clip after the regular graph has
                # been released. Gradients still accumulate into the same step.
                if do_sync:
                    try:
                        sync_batch = next(sync_iterator)
                    except StopIteration:
                        sync_iterator = iter(sync_loader)
                        sync_batch = next(sync_iterator)
                    with autocast_context(device, cfg.amp):
                        sync_values = stable_sync_losses(
                            model,
                            stable_syncnet,
                            sync_batch,
                            device,
                            cfg,
                            True,
                            input_counterfactual=(
                                sync_count
                                % max(1, cfg.sync_counterfactual_every)
                                == 0
                            ),
                        )
                        sync_backward = sync_values["loss"] / accumulation
                    if scaler is not None and scaler.is_enabled():
                        scaler.scale(sync_backward).backward()
                    else:
                        sync_backward.backward()
                    loss = loss.detach() + sync_values["loss"].detach()
                    for name in (
                        "sync",
                        "sync_rank",
                        "sync_input_rank",
                        "sync_recon",
                        "sync_similarity",
                        "sync_wrong_similarity",
                        "sync_advantage",
                        "sync_input_wrong_similarity",
                        "sync_input_advantage",
                        "sync_input_audio_effect",
                    ):
                        sync_totals[name] = sync_totals.get(
                            name, sync_values[name].new_zeros(())
                        ) + sync_values[name].detach()
                    sync_count += 1

                if should_step:
                    if scaler is not None and scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0
                    )
                    if scaler is not None and scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            mse = (prediction.detach() - target).square().mean()
            values = {
                "loss": loss,
                "recon": loss_recon,
                "mouth": loss_mouth,
                "edge": loss_edge,
                "laplacian": loss_laplacian_value,
                "outside": loss_outside,
                "geometry": geometry_coord,
                "teeth": teeth_loss,
                "condition_decode": condition_decode,
                "geometry_rank": geometry_rank,
                "teeth_rank": teeth_rank,
                "audio_rank": audio_rank,
                "geometry_advantage": geometry_advantage,
                "teeth_advantage": teeth_advantage,
                "audio_advantage": audio_advantage,
                "audio_effect": audio_effect,
                "sync": sync_values["sync"],
                "sync_rank": sync_values["sync_rank"],
                "sync_input_rank": sync_values["sync_input_rank"],
                "sync_recon": sync_values["sync_recon"],
                "sync_similarity": sync_values["sync_similarity"],
                "sync_wrong_similarity": sync_values["sync_wrong_similarity"],
                "sync_advantage": sync_values["sync_advantage"],
                "sync_input_wrong_similarity": sync_values["sync_input_wrong_similarity"],
                "sync_input_advantage": sync_values["sync_input_advantage"],
                "sync_input_audio_effect": sync_values["sync_input_audio_effect"],
                "mse": mse,
            }
            batch_size = prediction.shape[0]
            for name, value in values.items():
                totals[name] = totals.get(name, value.new_zeros(())) + value.detach() * batch_size
            count += batch_size
            if preview is None:
                preview = (batch, output)
    metrics = {
        name: float((value / max(1, count)).cpu()) for name, value in totals.items()
    }
    if sync_count:
        for name, value in sync_totals.items():
            metrics[name] = float((value / sync_count).cpu())
    metrics["psnr"] = -10.0 * math.log10(max(metrics.get("mse", 1.0), 1e-12))
    metrics["selection_loss"] = (
        metrics["loss"]
        + cfg.lambda_sync * metrics.get("sync", 0.0)
        + cfg.lambda_sync_rank * metrics.get("sync_rank", 0.0)
        + cfg.lambda_sync_input_rank * metrics.get("sync_input_rank", 0.0)
        - 0.05 * metrics.get("sync_advantage", 0.0)
        - 0.05 * metrics.get("sync_input_advantage", 0.0)
    )
    return metrics, preview


def save_checkpoint(path, model, optimizer, scaler, cfg, epoch, metrics):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "config": asdict(cfg),
            "epoch": epoch,
            "metrics": metrics,
            "stage": ConditionalGFPGANEnhancerV2.architecture_version,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train condition-required GFPGAN mouth enhancer V2")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--vendor-root", default="0325/vendor/videoretalking/GFPGAN")
    parser.add_argument("--gfpgan-checkpoint", default=r"C:\VideoRetalking\checkpoints\GFPGANv1.3.pth")
    parser.add_argument("--geometry-probe-checkpoint", default="0325/runs/hdtf_geometry_image_probe_frontal2d_v2/checkpoint_best.pth")
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument("--resume-checkpoint", default="")
    parser.add_argument("--stage", choices=("adapters", "sft", "decoder_high"), default="adapters")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--sync-num-workers", type=int, default=2)
    parser.add_argument("--sync-prefetch-factor", type=int, default=2)
    parser.add_argument("--sync-frame-chunk", type=int, default=4)
    parser.add_argument("--train-samples-per-epoch", type=int, default=2500)
    parser.add_argument("--val-samples", type=int, default=250)
    parser.add_argument("--no-channels-last", action="store_true")
    parser.add_argument("--no-fused-optimizer", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank-every", type=int, default=2)
    parser.add_argument("--rank-margin", type=float, default=0.002)
    parser.add_argument("--sync-checkpoint", default="0325/checkpoints/latentsync/stable_syncnet.pt")
    parser.add_argument("--sync-probe-root", default=r"C:\LipSyncAnim_HDTF_ProbeData")
    parser.add_argument("--sync-hdtf-root", default=r"D:\LipSyncAnim_HDTF")
    parser.add_argument("--sync-every", type=int, default=8)
    parser.add_argument("--sync-train-clips", type=int, default=2000)
    parser.add_argument("--sync-val-clips", type=int, default=8)
    parser.add_argument("--sync-clip-stride", type=int, default=8)
    parser.add_argument("--sync-rank-margin", type=float, default=0.05)
    parser.add_argument("--sync-counterfactual-every", type=int, default=4)
    parser.add_argument("--lambda-sync", type=float, default=0.10)
    parser.add_argument("--lambda-sync-rank", type=float, default=0.10)
    parser.add_argument("--lambda-sync-input-rank", type=float, default=0.10)
    parser.add_argument("--lambda-sync-recon", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    cfg = TrainConfig(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        out_dir=args.out_dir,
        vendor_root=args.vendor_root,
        gfpgan_checkpoint=args.gfpgan_checkpoint,
        geometry_probe_checkpoint=args.geometry_probe_checkpoint,
        init_checkpoint=args.init_checkpoint,
        resume_checkpoint=args.resume_checkpoint,
        stage=args.stage,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        sync_num_workers=args.sync_num_workers,
        sync_prefetch_factor=args.sync_prefetch_factor,
        sync_frame_chunk=args.sync_frame_chunk,
        train_samples_per_epoch=args.train_samples_per_epoch,
        val_samples=args.val_samples,
        channels_last=not args.no_channels_last,
        fused_optimizer=not args.no_fused_optimizer,
        lr=args.lr,
        rank_every=args.rank_every,
        rank_margin=args.rank_margin,
        sync_checkpoint=args.sync_checkpoint,
        sync_probe_root=args.sync_probe_root,
        sync_hdtf_root=args.sync_hdtf_root,
        sync_every=args.sync_every,
        sync_train_clips=args.sync_train_clips,
        sync_val_clips=args.sync_val_clips,
        sync_clip_stride=args.sync_clip_stride,
        sync_rank_margin=args.sync_rank_margin,
        sync_counterfactual_every=args.sync_counterfactual_every,
        lambda_sync=args.lambda_sync,
        lambda_sync_rank=args.lambda_sync_rank,
        lambda_sync_input_rank=args.lambda_sync_input_rank,
        lambda_sync_recon=args.lambda_sync_recon,
        amp=not args.no_amp,
    )
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    model = ConditionalGFPGANEnhancerV2(cfg.vendor_root).to(device)
    if cfg.channels_last:
        set_convolution_channels_last(model)
    start_epoch = 1
    resume_payload = None
    if cfg.resume_checkpoint:
        resume_payload = torch.load(cfg.resume_checkpoint, map_location=device, weights_only=False)
        if resume_payload.get("stage") != ConditionalGFPGANEnhancerV2.architecture_version:
            raise ValueError("Resume checkpoint is not a Conditional GFPGAN V2 checkpoint")
        model.load_state_dict(resume_payload["model"], strict=True)
        start_epoch = int(resume_payload["epoch"]) + 1
    elif cfg.init_checkpoint:
        init_payload = torch.load(cfg.init_checkpoint, map_location=device, weights_only=False)
        if init_payload.get("stage") != ConditionalGFPGANEnhancerV2.architecture_version:
            raise ValueError("Init checkpoint is not a Conditional GFPGAN V2 checkpoint")
        model.load_state_dict(init_payload["model"], strict=True)
    else:
        load_gfpgan_prior(model, cfg.gfpgan_checkpoint)
    model.set_train_stage(cfg.stage)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        fused=cfg.fused_optimizer and device.type == "cuda",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    if resume_payload is not None:
        optimizer.load_state_dict(resume_payload["optimizer"])
        if resume_payload.get("scaler"):
            scaler.load_state_dict(resume_payload["scaler"])

    train_loader = make_loader(make_dataset(cfg.train_manifest, True), cfg, True)
    val_loader = make_loader(make_dataset(cfg.val_manifest, False), cfg, False)
    probe = load_probe(cfg.geometry_probe_checkpoint, device)
    if probe is None:
        raise ValueError("V2 requires a frozen geometry/teeth probe")
    stable_syncnet = None
    sync_train_loader = None
    sync_val_loader = None
    if cfg.lambda_sync > 0 or cfg.lambda_sync_rank > 0:
        sync_checkpoint = Path(cfg.sync_checkpoint)
        if not sync_checkpoint.exists():
            raise FileNotFoundError(f"Stable SyncNet checkpoint is missing: {sync_checkpoint}")
        stable_syncnet = StableSyncNetLoss(
            checkpoint_path=sync_checkpoint,
            device=device,
            dtype=torch.float16 if cfg.amp and device.type == "cuda" else torch.float32,
            gradient_checkpointing=True,
        ).eval()
        sync_train_loader = make_sync_loader(cfg, True)
        sync_val_loader = make_sync_loader(cfg, False)
    print(
        f"device={device} architecture=v2 stage={cfg.stage} "
        f"train={len(train_loader.sampler)} val={len(val_loader.dataset)} "
        f"trainable={sum(p.numel() for p in trainable):,} rank_every={cfg.rank_every} "
        f"workers={cfg.num_workers}/{cfg.sync_num_workers} prefetch="
        f"{cfg.prefetch_factor}/{cfg.sync_prefetch_factor} "
        f"channels_last={cfg.channels_last} fused_optimizer={cfg.fused_optimizer} "
        f"sync_every={cfg.sync_every} sync_frame_chunk={cfg.sync_frame_chunk} sync_train_clips="
        f"{0 if sync_train_loader is None else len(sync_train_loader.dataset)}",
        flush=True,
    )
    history_path = out_dir / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    best_loss = min(
        (row["val"].get("selection_loss", row["val"]["loss"]) for row in history),
        default=math.inf,
    )
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics, _ = run_epoch(
            model, train_loader, probe, optimizer, scaler, device, cfg, epoch,
            stable_syncnet, sync_train_loader,
        )
        val_metrics, preview = run_epoch(
            model, val_loader, probe, None, None, device, cfg, epoch,
            stable_syncnet, sync_val_loader,
        )
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        save_checkpoint(out_dir / "checkpoint_last.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        if epoch % cfg.save_every == 0:
            save_checkpoint(out_dir / f"checkpoint_epoch_{epoch:03d}.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        if val_metrics["selection_loss"] < best_loss:
            best_loss = val_metrics["selection_loss"]
            save_checkpoint(out_dir / "checkpoint_best.pth", model, optimizer, scaler, cfg, epoch, val_metrics)
        if preview is not None:
            save_preview(out_dir / f"preview_epoch_{epoch:03d}.jpg", *preview)
        print(
            f"epoch={epoch:03d} train_loss={train_metrics['loss']:.5f} "
            f"val_loss={val_metrics['loss']:.5f} val_psnr={val_metrics['psnr']:.3f} "
            f"geom_adv={val_metrics['geometry_advantage']:.6f} "
            f"teeth_adv={val_metrics['teeth_advantage']:.6f} "
            f"audio_adv={val_metrics['audio_advantage']:.6f} "
            f"sync_sim={val_metrics['sync_similarity']:.4f} "
            f"sync_adv={val_metrics['sync_advantage']:.4f} "
            f"sync_input_adv={val_metrics['sync_input_advantage']:.4f} "
            f"select={val_metrics['selection_loss']:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
