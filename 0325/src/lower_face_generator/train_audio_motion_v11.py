from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .audio_motion import ANCHOR, CHIN, GEOMETRY, JAW, PCA
from .audio_motion_dataset_v11 import IdentityFactoredAudioMotionDataset
from .audio_motion_v11 import (
    IdentityFactoredAudioMotionConfig,
    IdentityFactoredAudioMotionModel,
    identity_factored_audio_motion_loss,
)
from .train_audio_motion import DEFAULT_TRAIN, DEFAULT_VAL, split_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train identity-factored temporal audio-to-lower-face motion V1.1."
    )
    parser.add_argument("--train-clips", default=DEFAULT_TRAIN)
    parser.add_argument("--val-clips", default=DEFAULT_VAL)
    parser.add_argument(
        "--wav2vec-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\features_layer6"),
    )
    parser.add_argument(
        "--prosody-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\prosody50_v1"),
    )
    parser.add_argument(
        "--lower-face-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\lower_face_v1"),
    )
    parser.add_argument(
        "--motion-probe",
        type=Path,
        default=Path(
            r"0325\runs\lower_face_motion_probe_v1\lower_face_motion_probe_v1.npz"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"0325\runs\lower_face_audio_motion_v11_smoke"),
    )
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--sequence-stride", type=int, default=2)
    parser.add_argument("--model-dim", type=int, default=192)
    parser.add_argument("--conv-layers", type=int, default=3)
    parser.add_argument("--transformer-layers", type=int, default=3)
    parser.add_argument("--attention-heads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--rank-weight", type=float, default=0.10)
    parser.add_argument("--rank-margin", type=float, default=0.05)
    parser.add_argument("--rank-every", type=int, default=2)
    parser.add_argument("--consistency-weight", type=float, default=0.10)
    parser.add_argument("--variance-weight", type=float, default=0.05)
    parser.add_argument(
        "--identity-conditioning",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def amp_context(device: torch.device, enabled: bool):
    if device.type != "cuda" or not enabled:
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.float16)


def run_epoch(
    model: IdentityFactoredAudioMotionModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    dynamic_mean: torch.Tensor,
    dynamic_scale: torch.Tensor,
    pca_components: torch.Tensor,
    pca_mean: torch.Tensor,
    chin_regional_index: int,
    args: argparse.Namespace,
    max_batches: int,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    samples = 0
    for step, batch in enumerate(
        tqdm(loader, desc="train" if training else "val", leave=False)
    ):
        if max_batches > 0 and step >= max_batches:
            break
        wav2vec = batch["wav2vec"].to(device, non_blocking=True)
        prosody = batch["prosody"].to(device, non_blocking=True)
        identity = batch["identity"].to(device, non_blocking=True)
        identity_raw = batch["identity_raw"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            with amp_context(device, args.amp):
                prediction = model(wav2vec, prosody, identity)["dynamic120"]
                loss, parts = identity_factored_audio_motion_loss(
                    prediction.float(),
                    target.float(),
                    dynamic_mean,
                    dynamic_scale,
                    identity_raw.float(),
                    pca_components,
                    pca_mean,
                    chin_regional_index,
                    variance_weight=args.variance_weight,
                    consistency_weight=args.consistency_weight,
                )
                rank = prediction.new_zeros(())
                correct_error = (prediction.float() - target.float()).square().mean(
                    dim=(1, 2)
                )
                wrong_error = correct_error.detach()
                if len(wav2vec) > 1 and step % max(1, args.rank_every) == 0:
                    wrong = model(
                        torch.roll(wav2vec, 1, 0),
                        torch.roll(prosody, 1, 0),
                        identity,
                    )["dynamic120"]
                    wrong_error = (wrong.float() - target.float()).square().mean(
                        dim=(1, 2)
                    )
                    rank = torch.relu(
                        args.rank_margin + correct_error - wrong_error
                    ).mean()
                    loss = loss + args.rank_weight * rank
            if training:
                optimizer.zero_grad(set_to_none=True)
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
        batch_size = len(target)
        pred_dynamic = prediction.float() * dynamic_scale + dynamic_mean
        target_dynamic = target.float() * dynamic_scale + dynamic_mean
        values = {
            "loss": loss.detach(),
            **{name: value.detach() for name, value in parts.items()},
            "rank": rank.detach(),
            "audio_advantage": (wrong_error - correct_error).mean().detach(),
            "geometry_mae": (
                pred_dynamic[..., GEOMETRY] - target_dynamic[..., GEOMETRY]
            ).abs().mean().detach(),
            "anchor_mae": (
                pred_dynamic[..., ANCHOR] - target_dynamic[..., ANCHOR]
            ).abs().mean().detach(),
            "chin_mae": (
                pred_dynamic[..., CHIN] - target_dynamic[..., CHIN]
            ).abs().mean().detach(),
            "jaw_mae": (
                pred_dynamic[..., JAW] - target_dynamic[..., JAW]
            ).abs().mean().detach(),
            "pca_mae": (
                pred_dynamic[..., PCA] - target_dynamic[..., PCA]
            ).abs().mean().detach(),
        }
        for name, value in values.items():
            totals[name] = totals.get(name, 0.0) + float(value) * batch_size
        samples += batch_size
    return {name: value / max(samples, 1) for name, value in totals.items()} | {
        "samples": samples
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = IdentityFactoredAudioMotionDataset(
        split_ids(args.train_clips),
        args.wav2vec_root,
        args.prosody_root,
        args.lower_face_root,
        args.sequence_length,
        args.sequence_stride,
    )
    stats = (
        train_dataset.dynamic_mean,
        train_dataset.dynamic_scale,
        train_dataset.identity_mean,
        train_dataset.identity_scale,
    )
    val_dataset = IdentityFactoredAudioMotionDataset(
        split_ids(args.val_clips),
        args.wav2vec_root,
        args.prosody_root,
        args.lower_face_root,
        args.sequence_length,
        args.sequence_stride,
        *stats,
    )
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset, shuffle=True, drop_last=True, **loader_kwargs
    )
    val_loader = DataLoader(
        val_dataset, shuffle=False, drop_last=False, **loader_kwargs
    )
    cfg = IdentityFactoredAudioMotionConfig(
        model_dim=args.model_dim,
        conv_layers=args.conv_layers,
        transformer_layers=args.transformer_layers,
        attention_heads=args.attention_heads,
        max_sequence_length=max(128, args.sequence_length),
        use_identity_conditioning=args.identity_conditioning,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IdentityFactoredAudioMotionModel(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and args.amp
    )
    dynamic_mean = torch.from_numpy(train_dataset.dynamic_mean).to(device)[
        None, None
    ]
    dynamic_scale = torch.from_numpy(train_dataset.dynamic_scale).to(device)[
        None, None
    ]
    probe = np.load(args.motion_probe)
    pca_components = torch.from_numpy(
        probe["pca_components"].astype(np.float32)
    ).to(device)
    pca_mean = torch.from_numpy(probe["pca_mean"].astype(np.float32)).to(device)
    regional_ids = np.asarray(probe["regional_landmark_ids"]).reshape(-1)
    matches = np.flatnonzero(regional_ids == 152)
    if len(matches) != 1:
        raise ValueError("Motion probe must contain one chin landmark 152")
    chin_regional_index = int(matches[0])
    start_epoch = 1
    history = []
    if args.resume_checkpoint:
        payload = torch.load(
            args.resume_checkpoint, map_location=device, weights_only=False
        )
        if payload.get("stage") != model.architecture_version:
            raise ValueError("Resume checkpoint is not an audio-motion V1.1 model")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start_epoch = int(payload["epoch"]) + 1
        history = list(payload.get("history", []))
    print(
        f"device={device} parameters={sum(p.numel() for p in model.parameters()):,} "
        f"train_sequences={len(train_dataset)} val_sequences={len(val_dataset)}"
    )
    best = min((row["val"]["loss"] for row in history), default=float("inf"))
    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            dynamic_mean,
            dynamic_scale,
            pca_components,
            pca_mean,
            chin_regional_index,
            args,
            args.max_train_batches,
        )
        with torch.inference_mode():
            val_metrics = run_epoch(
                model,
                val_loader,
                None,
                None,
                device,
                dynamic_mean,
                dynamic_scale,
                pca_components,
                pca_mean,
                chin_regional_index,
                args,
                args.max_val_batches,
            )
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(row)
        payload = {
            "stage": model.architecture_version,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": asdict(cfg),
            "training_config": {
                "variance_weight": args.variance_weight,
                "consistency_weight": args.consistency_weight,
                "rank_weight": args.rank_weight,
                "rank_margin": args.rank_margin,
            },
            "dynamic_mean": train_dataset.dynamic_mean,
            "dynamic_scale": train_dataset.dynamic_scale,
            "identity_mean": train_dataset.identity_mean,
            "identity_scale": train_dataset.identity_scale,
            "train_clips": split_ids(args.train_clips),
            "val_clips": split_ids(args.val_clips),
            "history": history,
        }
        torch.save(payload, args.out_dir / "checkpoint_last.pth")
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            torch.save(payload, args.out_dir / "checkpoint_best.pth")
        (args.out_dir / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(json.dumps(row, indent=2), flush=True)


if __name__ == "__main__":
    main()
