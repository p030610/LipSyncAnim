from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
for path in (SRC_ROOT, Path(__file__).parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lower_face_generator_v2 import (  # noqa: E402
    COORDINATE_CONTRACT_VERSION,
    LowerFaceTemporalAuthorityV4K,
    LowerFaceTemporalAuthorityV4KConfig,
    StableSyncSequenceDatasetV4J,
)
from lower_face_generator_v2.causal_controls import coarse_lip_geometry  # noqa: E402
from pose_aware_roi_generator.stable_syncnet_loss import StableSyncNetLoss  # noqa: E402
from render_lower_face_v4_r5_alignment import load_detail_model, load_model  # noqa: E402
from train_lower_face_sync_authority_v4j import (  # noqa: E402
    choose_indices, choose_training_indices, counterfactual_sync,
    eligible_indices, masked_error, move, temporal_residual_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R7E explicit temporal sequence authority pilot.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7e_sequence_cache")
    parser.add_argument("--texture-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth")
    parser.add_argument("--base-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_audio_authority_v4i_coarse_pilot/checkpoint_best.pth")
    parser.add_argument("--syncnet-checkpoint", type=Path, default=PROJECT_ROOT / "0325/checkpoints/latentsync/stable_syncnet.pt")
    parser.add_argument("--train-calibration", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7e_calibration/train.json")
    parser.add_argument("--val-calibration", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7e_calibration/val.json")
    parser.add_argument("--mel-cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7d_mel_cache")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_temporal_authority_v4k_pilot")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train-sequences", type=int, default=59)
    parser.add_argument("--val-sequences-per-domain", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--frame-chunk", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--residual-scale", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--preservation-weight", type=float, default=0.20)
    parser.add_argument("--audio-rank-weight", type=float, default=0.75)
    parser.add_argument("--audio-rank-margin", type=float, default=0.0005)
    parser.add_argument("--temporal-weight", type=float, default=0.10)
    parser.add_argument("--sync-weight", type=float, default=0.10)
    parser.add_argument("--sync-rank-weight", type=float, default=0.20)
    parser.add_argument("--sync-rank-margin", type=float, default=0.01)
    parser.add_argument("--hdtf-sync-multiplier", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=815)
    parser.add_argument("--resume-checkpoint", type=Path)
    return parser.parse_args()


def flatten(value: torch.Tensor) -> torch.Tensor:
    return value.flatten(0, 1)


@torch.no_grad()
def frozen_r7c_sequence(base_model, batch: dict, audio_key: str, chunk: int) -> dict[str, torch.Tensor]:
    geometry, points = coarse_lip_geometry(flatten(batch["geometry81"]), flatten(batch["target_points_px"]))
    inputs = {
        "source_rgb": flatten(batch["source_rgb"]),
        "source_masked": flatten(batch["source_masked"]),
        "references_rgb": flatten(batch["references_rgb"]),
        "target_points_px": points,
        "reference_points_px": flatten(batch["reference_points_px"]),
        "geometry81": geometry,
        "audio_window": flatten(batch[audio_key]),
    }
    outputs: dict[str, list[torch.Tensor]] = defaultdict(list)
    total = inputs["source_rgb"].shape[0]
    for start in range(0, total, max(1, chunk)):
        prediction = base_model(**{
            key: value[start:start + chunk] for key, value in inputs.items()
        })
        for key in ("output", "audio_residual", "audio_code"):
            outputs[key].append(prediction[key].detach())
    batch_size, frames = batch["source_rgb"].shape[:2]
    return {
        key: torch.cat(values).reshape(batch_size, frames, *values[0].shape[1:])
        for key, values in outputs.items()
    }


def refine(model, baseline: dict, batch: dict) -> dict[str, torch.Tensor]:
    return model.refine_sequence(
        baseline, batch["source_rgb"], batch["edit_mask"],
        batch["lip_oral_mask"], batch["motion_mask"],
    )


@torch.no_grad()
def evaluate(model, syncnet, dataset, indices, device, frame_chunk: int) -> dict:
    model.eval()
    rows = defaultdict(lambda: defaultdict(list))
    for index in tqdm(indices, desc="r7e_val", leave=False):
        raw = dataset[index]
        batch = move({key: value[None] if torch.is_tensor(value) else [value] for key, value in raw.items()}, device)
        with torch.autocast("cuda", dtype=torch.float16):
            matched_base = frozen_r7c_sequence(model.base_model, batch, "audio_window", frame_chunk)
            shifted_base = frozen_r7c_sequence(model.base_model, batch, "shifted_audio_window", frame_chunk)
            matched = refine(model, matched_base, batch)
            shifted = refine(model, shifted_base, batch)
            _, matched_sync = syncnet(matched["output"], batch["matched_mel"])
            shifted_sync = counterfactual_sync(syncnet, matched["output"], batch["shifted_mels"])
            cross_sync = counterfactual_sync(syncnet, matched["output"], batch["cross_mels"])
        target, mask = batch["target_rgb"], batch["edit_mask"]
        matched_error = masked_error(matched["output"], target, mask)
        shifted_error = masked_error(shifted["output"], target, mask)
        base_error = masked_error(matched_base["output"], target, mask)
        domain = str(raw["domain"][0])
        for key, value in {
            "matched_error": matched_error, "shifted_input_error": shifted_error,
            "base_error": base_error, "matched_sync": matched_sync,
            "shifted_sync": shifted_sync, "cross_sync": cross_sync,
        }.items():
            rows[domain][key].append(float(value))
    domains = {}
    for domain, values in rows.items():
        row = {key: float(np.mean(value)) for key, value in values.items()}
        row["audio_input_advantage"] = row["shifted_input_error"] - row["matched_error"]
        row["sync_offset_margin"] = row["matched_sync"] - row["shifted_sync"]
        row["sync_cross_margin"] = row["matched_sync"] - row["cross_sync"]
        row["quality_delta_db"] = -20 * math.log10(max(row["matched_error"], 1e-8)) + 20 * math.log10(max(row["base_error"], 1e-8))
        domains[domain] = row
    gate = {
        "matched_input_beats_shifted": all(row["audio_input_advantage"] > 0 for row in domains.values()),
        "matched_sync_beats_shifted": all(row["sync_offset_margin"] > 0 for row in domains.values()),
        "matched_sync_beats_cross": all(row["sync_cross_margin"] > 0 for row in domains.values()),
        "quality_regression_below_0_2db": all(row["quality_delta_db"] >= -0.2 for row in domains.values()),
    }
    return {"domains": domains, "gate": {**gate, "passed": all(gate.values())}}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("R7E training requires CUDA")
    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    texture = load_model(args.texture_checkpoint, device)
    base_model = load_detail_model(args.base_checkpoint, texture, device)
    audio_dim = int(base_model.config.base_channels) * 2
    resume_state = None
    if args.resume_checkpoint is not None:
        resume_state = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        if resume_state.get("architecture") != LowerFaceTemporalAuthorityV4K.architecture_version:
            raise ValueError(f"Not an R7E checkpoint: {args.resume_checkpoint}")
        temporal_config = LowerFaceTemporalAuthorityV4KConfig(**resume_state["temporal_config"])
    else:
        temporal_config = LowerFaceTemporalAuthorityV4KConfig(
            audio_code_dim=audio_dim, base_channels=args.base_channels,
            residual_scale=args.residual_scale,
        )
    model = LowerFaceTemporalAuthorityV4K(base_model, temporal_config).to(device)
    if resume_state is not None:
        model.load_state_dict(resume_state["model"], strict=True)
    syncnet = StableSyncNetLoss(
        args.syncnet_checkpoint, device, torch.float16, gradient_checkpointing=True
    )
    train_dataset = StableSyncSequenceDatasetV4J(
        args.index, args.split, "train", args.cache, seed=args.seed,
        sequence_stride=16, shift_frames=8, mel_cache_dir=args.mel_cache,
    )
    val_dataset = StableSyncSequenceDatasetV4J(
        args.index, args.split, "val", args.cache, seed=args.seed + 1,
        sequence_stride=16, shift_frames=8, mel_cache_dir=args.mel_cache,
    )
    train_allowed = eligible_indices(train_dataset, args.train_calibration)
    val_allowed = eligible_indices(val_dataset, args.val_calibration)
    selected = choose_training_indices(train_dataset, args.train_sequences, args.seed, train_allowed)
    val_indices = choose_indices(val_dataset, args.val_sequences_per_domain, val_allowed)
    loader = DataLoader(
        Subset(train_dataset, selected), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0,
    )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(parameters, lr=args.learning_rate, weight_decay=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    history, best_score = [], -math.inf
    start_epoch = int(resume_state.get("epoch", 0)) if resume_state is not None else 0
    print(
        f"device=cuda stage=R7E trainable={sum(p.numel() for p in parameters):,} "
        f"train={len(selected)} val={len(val_indices)} temporal_channels={args.base_channels}",
        flush=True,
    )
    for local_epoch in range(1, args.epochs + 1):
        epoch = start_epoch + local_epoch
        model.train()
        running = defaultdict(float)
        progress = tqdm(loader, desc=f"r7e_train {local_epoch:02d}/{args.epochs} total={epoch:02d}")
        for step, raw in enumerate(progress, 1):
            batch = move(raw, device)
            with torch.autocast("cuda", dtype=torch.float16):
                matched_base = frozen_r7c_sequence(model.base_model, batch, "audio_window", args.frame_chunk)
                shifted_base = frozen_r7c_sequence(model.base_model, batch, "shifted_audio_window", args.frame_chunk)
                matched = refine(model, matched_base, batch)
                shifted = refine(model, shifted_base, batch)
                target, mask = batch["target_rgb"], batch["edit_mask"]
                matched_error = masked_error(matched["output"], target, mask)
                shifted_error = masked_error(shifted["output"], target, mask)
                reconstruction = matched_error.mean()
                audio_rank = F.relu(args.audio_rank_margin + matched_error - shifted_error).mean()
                preservation = masked_error(
                    matched["output"], matched_base["output"], mask
                ).mean()
                temporal = temporal_residual_loss(matched["output"], target, mask)
                sync_loss, matched_sync = syncnet(matched["output"], batch["matched_mel"])
                shifted_sync = counterfactual_sync(syncnet, matched["output"], batch["shifted_mels"])
                cross_sync = counterfactual_sync(syncnet, matched["output"], batch["cross_mels"])
                sync_rank = (
                    F.relu(args.sync_rank_margin + shifted_sync - matched_sync)
                    + F.relu(args.sync_rank_margin + cross_sync - matched_sync)
                )
                domain_sync_multiplier = (
                    args.hdtf_sync_multiplier
                    if "hdtf" in str(batch.get("domain", "")).lower()
                    else 1.0
                )
                loss = (
                    args.reconstruction_weight * reconstruction
                    + args.preservation_weight * preservation
                    + args.audio_rank_weight * audio_rank
                    + args.temporal_weight * temporal
                    + domain_sync_multiplier * args.sync_weight * sync_loss
                    + domain_sync_multiplier * args.sync_rank_weight * sync_rank
                )
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            scaler.step(optimizer)
            scaler.update()
            metrics = {
                "loss": loss, "reconstruction": reconstruction,
                "preservation": preservation, "audio_rank": audio_rank,
                "audio_advantage": (shifted_error - matched_error).mean(),
                "temporal": temporal, "matched_sync": matched_sync,
                "shifted_sync": shifted_sync, "cross_sync": cross_sync,
                "sync_rank": sync_rank,
            }
            for key, value in metrics.items():
                running[key] += float(value.detach())
            progress.set_postfix(loss=f"{running['loss']/step:.4f}", sync=f"{running['matched_sync']/step:.3f}")
        report = evaluate(model, syncnet, val_dataset, val_indices, device, args.frame_chunk)
        report["epoch"] = epoch
        report["train"] = {key: value / len(loader) for key, value in running.items()}
        history.append(report)
        score = float(np.mean([
            row["sync_offset_margin"] + row["sync_cross_margin"]
            + row["audio_input_advantage"] + 0.01 * row["quality_delta_db"]
            for row in report["domains"].values()
        ]))
        state = {
            "architecture": model.architecture_version,
            "coordinate_contract_version": COORDINATE_CONTRACT_VERSION,
            "temporal_config": vars(temporal_config),
            "base_checkpoint": str(args.base_checkpoint), "config": vars(args),
            "epoch": epoch, "model": model.state_dict(), "metrics": report,
        }
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        if report["gate"]["passed"] and score > best_score:
            best_score = score
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2, default=str) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    summary = {
        "stage": "lower_face_temporal_authority_v4k_r7e",
        "trainable_parameters": sum(p.numel() for p in parameters),
        "best_checkpoint": str(args.output_dir / "checkpoint_best.pth") if (args.output_dir / "checkpoint_best.pth").is_file() else None,
        "last_metrics": history[-1],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
