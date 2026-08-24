from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    IdentityBalancedSequenceSampler,
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
    LowerFaceGeometryProbeV2,
    Mixed50RendererDataset,
    MixedSequenceRendererDataset,
    TemporalLossV2Config,
    TemporalLowerFaceConfig,
    TemporalLowerFaceGeneratorV2,
    deterministic_validation_sequence_indices,
    temporal_lower_face_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 9 causal 16-frame temporal adaptation.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--frame-checkpoint", type=Path, required=True)
    parser.add_argument("--probe", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth")
    parser.add_argument("--transition-cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--samples-per-epoch", type=int, default=1000)
    parser.add_argument("--val-samples-per-identity", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--temporal-channels", type=int, default=16)
    parser.add_argument("--frame-chunk", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--temporal-rgb-weight", type=float, default=0.5)
    parser.add_argument("--landmark-velocity-weight", type=float, default=0.1)
    parser.add_argument("--flow-acceleration-weight", type=float, default=0.01)
    parser.add_argument("--alpha-temporal-weight", type=float, default=0.05)
    parser.add_argument("--correction-regularization-weight", type=float, default=0.01)
    parser.add_argument("--lip-laplacian-weight", type=float, default=0.0)
    parser.add_argument("--base-detail-distillation-weight", type=float, default=0.0)
    parser.add_argument("--perceptual-weight", type=float, default=0.0)
    parser.add_argument("--perceptual-frames", type=int, default=4)
    parser.add_argument("--max-temporal-flow-px", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--initialize-temporal",
        type=Path,
        default=None,
        help="Warm-start temporal weights only while resetting optimizer and epoch.",
    )
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def load_probe(path: Path, device: torch.device) -> LowerFaceGeometryProbeV2:
    state = torch.load(path, map_location="cpu", weights_only=False)
    probe = LowerFaceGeometryProbeV2(int(state.get("base_channels", 24)))
    probe.load_state_dict(state["model"])
    return probe.eval().requires_grad_(False).to(device)


def load_model(args: argparse.Namespace, device: torch.device) -> tuple[TemporalLowerFaceGeneratorV2, dict]:
    state = torch.load(args.frame_checkpoint, map_location="cpu", weights_only=False)
    frame_config = LowerFaceGeneratorV2Config(**state["config"])
    frame = LowerFaceGeneratorV2(frame_config)
    frame.load_state_dict(state["model"])
    temporal_config = TemporalLowerFaceConfig(
        sequence_length=args.sequence_length,
        temporal_channels=args.temporal_channels,
        frame_chunk=args.frame_chunk,
        max_flow_px=args.max_temporal_flow_px,
    )
    model = TemporalLowerFaceGeneratorV2(frame, temporal_config, freeze_frame_renderer=True).to(device)
    metadata = {
        "frame_checkpoint": str(args.frame_checkpoint.resolve()),
        "frame_epoch": state.get("epoch"),
        "frame_global_step": state.get("global_step"),
        "frame_config": state["config"],
        "temporal_config": temporal_config.__dict__,
    }
    return model, metadata


def move(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def image(value: torch.Tensor) -> np.ndarray:
    rgb = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(rgb * 255 + 0.5), cv2.COLOR_RGB2BGR)


def label(value: np.ndarray, text: str) -> np.ndarray:
    result = value.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (12, 12, 12), -1)
    cv2.putText(result, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def build_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader, IdentityBalancedSequenceSampler]:
    common = dict(
        index_path=args.index,
        split_path=args.split,
        reference_count=5,
        upper_boundary_mode="tracked_transition_v4",
        upper_overlap_px=14,
        boundary_tracking_correction=0.05,
        transition_safety_dilate_px=3,
        transition_cache_dir=args.transition_cache_dir,
    )
    train_frames = Mixed50RendererDataset(split="train", seed=args.seed, **common)
    val_frames = Mixed50RendererDataset(split="val", seed=args.seed + 1, **common)
    train_dataset = MixedSequenceRendererDataset(train_frames, args.sequence_length)
    val_dataset = MixedSequenceRendererDataset(val_frames, args.sequence_length)
    sampler = IdentityBalancedSequenceSampler(train_dataset, args.samples_per_epoch, args.seed)
    val_indices = deterministic_validation_sequence_indices(
        val_dataset, args.val_samples_per_identity
    )
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    if args.num_workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    train_loader = DataLoader(train_dataset, sampler=sampler, drop_last=True, **options)
    val_loader = DataLoader(Subset(val_dataset, val_indices), shuffle=False, **options)
    return train_loader, val_loader, sampler


def aggregate(values: dict[str, dict[str, float]]) -> dict:
    report = {}
    total = defaultdict(float)
    count_total = 0
    for domain, metrics in sorted(values.items()):
        count = int(metrics["count"])
        report[domain] = {key: value / count for key, value in metrics.items() if key != "count"}
        report[domain]["sequences"] = count
        for key, value in metrics.items():
            if key != "count":
                total[key] += value
        count_total += count
    report["aggregate"] = {key: value / count_total for key, value in total.items()}
    report["aggregate"]["sequences"] = count_total
    return report


def run_epoch(
    model: TemporalLowerFaceGeneratorV2,
    probe: LowerFaceGeometryProbeV2,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
    loss_config: TemporalLossV2Config,
    optimizer: AdamW | None,
    scaler: torch.amp.GradScaler,
    preview_path: Path | None = None,
    perceptual: torch.nn.Module | None = None,
    perceptual_weight: float = 0.0,
    perceptual_frames: int = 4,
) -> dict:
    training = optimizer is not None
    model.train(training)
    accum: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    preview_rows = []
    progress = tqdm(loader, desc="temporal_train" if training else "temporal_val", leave=False)
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch in progress:
            batch = move(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                prediction = model(**batch)
                loss, metrics = temporal_lower_face_loss(prediction, batch, probe, loss_config)
                if perceptual is not None and perceptual_weight > 0:
                    frame_count = prediction["output"].shape[1]
                    selected = torch.linspace(
                        0,
                        frame_count - 1,
                        min(max(1, perceptual_frames), frame_count),
                        device=device,
                    ).round().long().unique()
                    output = prediction["output"][:, selected]
                    target = batch["target_rgb"][:, selected]
                    edit = batch["edit_mask"][:, selected]
                    isolated = output * edit + target * (1.0 - edit)
                    perceptual_loss = perceptual(
                        isolated.flatten(0, 1) * 2 - 1,
                        target.flatten(0, 1) * 2 - 1,
                    ).mean()
                    loss = loss + perceptual_weight * perceptual_loss
                    metrics["perceptual"] = perceptual_loss.detach()
                metrics["total"] = loss.detach()
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.temporal_adapter.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            for index, domain in enumerate(batch["domain"]):
                values = accum[str(domain)]
                values["count"] += 1
                for key, value in metrics.items():
                    values[key] += float(value.detach())
            progress.set_postfix(
                loss=f"{float(loss.detach()):.4f}",
                motion=f"{float(metrics['motion_amplitude_ratio']):.3f}",
            )
            if preview_path is not None and len(preview_rows) < 8:
                center = prediction["output"].shape[1] // 2
                preview_rows.append(np.concatenate([
                    label(image(batch["source_rgb"][0, center]), "source"),
                    label(image(batch["target_rgb"][0, center]), "target GT"),
                    label(image(prediction["base_output"][0, center]), "M8 frame"),
                    label(image(prediction["output"][0, center]), "temporal"),
                ], axis=1))
    if preview_path is not None and preview_rows:
        cv2.imwrite(str(preview_path), np.concatenate(preview_rows, axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return aggregate(accum)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    print("startup=building_sequence_loaders", flush=True)
    train_loader, val_loader, sampler = build_loaders(args)
    print("startup=loading_m8_and_probe", flush=True)
    model, initialization = load_model(args, device)
    probe = load_probe(args.probe, device)
    optimizer = AdamW(model.temporal_adapter.parameters(), lr=args.learning_rate, betas=(0.9, 0.99), weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_config = TemporalLossV2Config(
        temporal_rgb_weight=args.temporal_rgb_weight,
        landmark_velocity_weight=args.landmark_velocity_weight,
        flow_acceleration_weight=args.flow_acceleration_weight,
        alpha_temporal_weight=args.alpha_temporal_weight,
        correction_regularization_weight=args.correction_regularization_weight,
        lip_laplacian_weight=args.lip_laplacian_weight,
        base_detail_distillation_weight=args.base_detail_distillation_weight,
    )
    start_epoch = 0
    best_score = -math.inf
    history = []
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state.get("scaler", {}))
        start_epoch = int(state["epoch"])
        best_score = float(state.get("best_score", -math.inf))
        history_path = args.output_dir / "history.json"
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
    elif args.initialize_temporal:
        state = torch.load(args.initialize_temporal, map_location="cpu", weights_only=False)
        incompatible = model.load_state_dict(state["model"], strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise ValueError(f"Incompatible temporal initialization: {incompatible}")
        print(
            f"initialized_temporal={args.initialize_temporal} source_epoch={state.get('epoch')}",
            flush=True,
        )
    perceptual = None
    if args.perceptual_weight > 0:
        perceptual = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False).to(device)
    trainable = sum(value.numel() for value in model.parameters() if value.requires_grad)
    frozen = sum(value.numel() for value in model.parameters() if not value.requires_grad)
    print(
        f"device={device} amp={amp} sequence={args.sequence_length} "
        f"train_sequences/epoch={len(sampler):,} val_sequences={len(val_loader.dataset):,} "
        f"trainable={trainable:,} frozen={frozen:,}",
        flush=True,
    )
    for epoch in range(start_epoch + 1, args.epochs + 1):
        sampler.set_epoch(epoch)
        train_metrics = run_epoch(
            model, probe, train_loader, device, amp, loss_config, optimizer, scaler,
            perceptual=perceptual,
            perceptual_weight=args.perceptual_weight,
            perceptual_frames=args.perceptual_frames,
        )
        validation = run_epoch(
            model, probe, val_loader, device, amp, loss_config, None, scaler,
            args.output_dir / f"preview_epoch_{epoch:03d}.jpg",
            perceptual=perceptual, perceptual_weight=args.perceptual_weight,
            perceptual_frames=args.perceptual_frames,
        )
        domain_scores = {
            domain: -float(validation[domain]["total"])
            for domain in ("hdtf", "voxceleb2")
        }
        score = min(domain_scores.values())
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation,
            "domain_selection_scores": domain_scores,
            "selection_score": score,
        }
        history.append(row)
        state = {
            "architecture": model.architecture_version,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "best_score": max(best_score, score),
            "initialization": initialization,
            "temporal_config": model.config.__dict__,
            "loss_config": loss_config.__dict__,
            "metrics": validation,
            "args": vars(args),
        }
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        if score > best_score:
            best_score = score
            state["best_score"] = best_score
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2, default=str) + "\n", encoding="utf-8")
        (args.output_dir / "evaluation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
        print(
            f"epoch={epoch:03d} score={score:.6f} "
            f"val_temporal_rgb={validation['aggregate']['temporal_rgb']:.6f} "
            f"val_velocity={validation['aggregate']['landmark_velocity']:.6f} "
            f"motion_ratio={validation['aggregate']['motion_amplitude_ratio']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
