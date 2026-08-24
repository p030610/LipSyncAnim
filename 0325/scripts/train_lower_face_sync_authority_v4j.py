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
    StableSyncSequenceDatasetV4J,
)
from lower_face_generator_v2.causal_controls import coarse_lip_geometry  # noqa: E402
from pose_aware_roi_generator.stable_syncnet_loss import StableSyncNetLoss  # noqa: E402
from render_lower_face_v4_r5_alignment import load_detail_model, load_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R7D 16-frame Stable SyncNet authority training.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7d_sequence_cache")
    parser.add_argument("--texture-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth")
    parser.add_argument("--base-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_audio_authority_v4i_coarse_pilot/checkpoint_best.pth")
    parser.add_argument("--syncnet-checkpoint", type=Path, default=PROJECT_ROOT / "0325/checkpoints/latentsync/stable_syncnet.pt")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_sync_authority_v4j_pilot")
    parser.add_argument("--mel-cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7d_mel_cache")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-sequences", type=int, default=64)
    parser.add_argument("--val-sequences-per-domain", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sequence-stride", type=int, default=16)
    parser.add_argument("--shift-frames", type=int, default=8)
    parser.add_argument("--frame-chunk", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--audio-rank-weight", type=float, default=0.5)
    parser.add_argument("--audio-rank-margin", type=float, default=0.0005)
    parser.add_argument("--sync-weight", type=float, default=0.05)
    parser.add_argument("--sync-rank-weight", type=float, default=0.10)
    parser.add_argument("--sync-rank-margin", type=float, default=0.01)
    parser.add_argument("--temporal-weight", type=float, default=0.05)
    parser.add_argument("--train-calibration", type=Path)
    parser.add_argument("--val-calibration", type=Path)
    parser.add_argument("--seed", type=int, default=814)
    return parser.parse_args()


def move(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def flatten(value: torch.Tensor) -> torch.Tensor:
    return value.flatten(0, 1)


def render_sequence(model, batch: dict, audio_key: str, chunk: int) -> dict[str, torch.Tensor]:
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
        current = {key: value[start:start + chunk] for key, value in inputs.items()}
        prediction = model(**current)
        for key in ("output", "completion", "base_output", "audio_residual"):
            outputs[key].append(prediction[key])
    batch_size, frames = batch["source_rgb"].shape[:2]
    return {key: torch.cat(values).reshape(batch_size, frames, *values[0].shape[1:]) for key, values in outputs.items()}


def masked_error(output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((output - target).abs() * mask).sum((1, 2, 3, 4)) / (
        mask.sum((1, 2, 3, 4)) * output.shape[2]
    ).clamp_min(1.0)


def temporal_residual_loss(output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    output_delta = output[:, 1:] - output[:, :-1]
    target_delta = target[:, 1:] - target[:, :-1]
    support = torch.maximum(mask[:, 1:], mask[:, :-1])
    return ((output_delta - target_delta).abs() * support).sum() / (
        support.sum() * output.shape[2]
    ).clamp_min(1.0)


def counterfactual_sync(syncnet, face: torch.Tensor, mels: torch.Tensor) -> torch.Tensor:
    """Mean SyncNet score over K counterfactual mels for each visual clip."""
    batch, negatives = mels.shape[:2]
    repeated_face = face[:, None].expand(-1, negatives, -1, -1, -1, -1).flatten(0, 1)
    flat_mels = mels.flatten(0, 1)
    _, similarity = syncnet(repeated_face, flat_mels)
    return similarity


def choose_indices(dataset, count_per_domain: int, allowed: set[int] | None = None) -> list[int]:
    result: list[int] = []
    for domain in sorted(dataset.domain_to_indices):
        values = [value for value in dataset.domain_to_indices[domain] if allowed is None or value in allowed]
        if not values:
            continue
        positions = np.linspace(0, len(values) - 1, min(count_per_domain, len(values))).round().astype(int)
        result.extend(values[position] for position in positions)
    return result


def choose_training_indices(
    dataset, total: int, seed: int, allowed: set[int] | None = None
) -> list[int]:
    rng = np.random.default_rng(seed)
    domains = sorted(dataset.domain_to_indices)
    result: list[int] = []
    per_domain = max(1, int(math.ceil(total / max(len(domains), 1))))
    for domain in domains:
        values = np.asarray([
            value for value in dataset.domain_to_indices[domain]
            if allowed is None or value in allowed
        ], dtype=np.int64)
        if not len(values):
            continue
        count = min(per_domain, len(values))
        result.extend(int(value) for value in rng.choice(values, size=count, replace=False))
    rng.shuffle(result)
    return result[:total]


def eligible_indices(dataset, calibration_path: Path | None) -> set[int] | None:
    if calibration_path is None:
        return None
    payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    keys = {row["sequence_key"] for row in payload["rows"] if row["eligible"]}
    return {
        index for index, (clip_index, start, _) in enumerate(dataset.sequences)
        if f"{dataset.frames.rows[clip_index]['clip_id']}:{start}" in keys
    }


@torch.no_grad()
def evaluate(model, syncnet, dataset, indices, device, frame_chunk: int) -> dict:
    model.eval()
    rows = defaultdict(lambda: defaultdict(list))
    for index in tqdm(indices, desc="r7d_val", leave=False):
        raw = dataset[index]
        batch = move({key: value[None] if torch.is_tensor(value) else [value] for key, value in raw.items()}, device)
        with torch.autocast("cuda", dtype=torch.float16):
            matched = render_sequence(model, batch, "audio_window", frame_chunk)
            shifted = render_sequence(model, batch, "shifted_audio_window", frame_chunk)
            _, matched_similarity = syncnet(matched["output"], batch["matched_mel"])
            shifted_similarity = counterfactual_sync(syncnet, matched["output"], batch["shifted_mels"])
            cross_similarity = counterfactual_sync(syncnet, matched["output"], batch["cross_mels"])
            _, target_matched_sync = syncnet(target := batch["target_rgb"], batch["matched_mel"])
            target_shifted_sync = counterfactual_sync(syncnet, target, batch["shifted_mels"])
            target_cross_sync = counterfactual_sync(syncnet, target, batch["cross_mels"])
        target, mask = batch["target_rgb"], batch["edit_mask"]
        domain = str(raw["domain"][0])
        matched_error = masked_error(matched["output"], target, mask)
        shifted_error = masked_error(shifted["output"], target, mask)
        rows[domain]["matched_error"].append(float(matched_error))
        rows[domain]["shifted_input_error"].append(float(shifted_error))
        rows[domain]["matched_sync"].append(float(matched_similarity))
        rows[domain]["shifted_sync"].append(float(shifted_similarity))
        rows[domain]["cross_sync"].append(float(cross_similarity))
        rows[domain]["target_matched_sync"].append(float(target_matched_sync))
        rows[domain]["target_shifted_sync"].append(float(target_shifted_sync))
        rows[domain]["target_cross_sync"].append(float(target_cross_sync))
    domains = {}
    for domain, values in rows.items():
        row = {key: float(np.mean(value)) for key, value in values.items()}
        row["audio_input_advantage"] = row["shifted_input_error"] - row["matched_error"]
        row["sync_offset_margin"] = row["matched_sync"] - row["shifted_sync"]
        row["sync_cross_margin"] = row["matched_sync"] - row["cross_sync"]
        row["target_sync_offset_margin"] = row["target_matched_sync"] - row["target_shifted_sync"]
        row["target_sync_cross_margin"] = row["target_matched_sync"] - row["target_cross_sync"]
        domains[domain] = row
    gate = {
        "matched_input_beats_shifted": all(row["audio_input_advantage"] > 0 for row in domains.values()),
        "matched_sync_beats_shifted": all(row["sync_offset_margin"] > 0 for row in domains.values()),
        "matched_sync_beats_cross": all(row["sync_cross_margin"] > 0 for row in domains.values()),
        "critic_calibrated_on_gt": all(
            row["target_sync_offset_margin"] > 0 and row["target_sync_cross_margin"] > 0
            for row in domains.values()
        ),
    }
    return {"domains": domains, "gate": {**gate, "passed": all(gate.values())}}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("R7D training requires CUDA")
    device = torch.device("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    texture = load_model(args.texture_checkpoint, device)
    model = load_detail_model(args.base_checkpoint, texture, device).to(memory_format=torch.channels_last)
    syncnet = StableSyncNetLoss(
        args.syncnet_checkpoint, device=device, dtype=torch.float16, gradient_checkpointing=True
    )
    train_dataset = StableSyncSequenceDatasetV4J(
        args.index, args.split, "train", args.cache, seed=args.seed,
        sequence_stride=args.sequence_stride, shift_frames=args.shift_frames,
        mel_cache_dir=args.mel_cache,
    )
    val_dataset = StableSyncSequenceDatasetV4J(
        args.index, args.split, "val", args.cache, seed=args.seed + 1,
        sequence_stride=args.sequence_stride, shift_frames=args.shift_frames,
        mel_cache_dir=args.mel_cache,
    )
    train_eligible = eligible_indices(train_dataset, args.train_calibration)
    selected = choose_training_indices(
        train_dataset, min(args.train_sequences, len(train_dataset)), args.seed, train_eligible
    )
    if not selected:
        raise RuntimeError("GT SyncNet calibration rejected every selected training sequence")
    loader = DataLoader(
        Subset(train_dataset, selected), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0,
    )
    val_eligible = eligible_indices(val_dataset, args.val_calibration)
    val_indices = choose_indices(val_dataset, args.val_sequences_per_domain, val_eligible)
    if not val_indices:
        raise RuntimeError("GT SyncNet calibration rejected every selected validation sequence")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(parameters, lr=args.learning_rate, weight_decay=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    history, best_score = [], -math.inf
    print(
        f"device=cuda stage=R7D trainable={sum(p.numel() for p in parameters):,} "
        f"sequences={len(selected):,}/{len(train_dataset):,} val={len(val_indices)}",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = defaultdict(float)
        progress = tqdm(loader, desc=f"r7d_train {epoch:02d}/{args.epochs}")
        for step, raw in enumerate(progress, 1):
            batch = move(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                matched = render_sequence(model, batch, "audio_window", args.frame_chunk)
                shifted = render_sequence(model, batch, "shifted_audio_window", args.frame_chunk)
                target, mask = batch["target_rgb"], batch["edit_mask"]
                matched_error = masked_error(matched["output"], target, mask)
                shifted_error = masked_error(shifted["output"], target, mask)
                reconstruction = matched_error.mean()
                audio_rank = F.relu(args.audio_rank_margin + matched_error - shifted_error).mean()
                temporal = temporal_residual_loss(matched["output"], target, mask)
                sync_loss, matched_sync = syncnet(matched["output"], batch["matched_mel"])
                shifted_sync = counterfactual_sync(syncnet, matched["output"], batch["shifted_mels"])
                cross_sync = counterfactual_sync(syncnet, matched["output"], batch["cross_mels"])
                sync_rank = (
                    F.relu(args.sync_rank_margin + shifted_sync - matched_sync)
                    + F.relu(args.sync_rank_margin + cross_sync - matched_sync)
                )
                loss = (
                    args.reconstruction_weight * reconstruction
                    + args.audio_rank_weight * audio_rank
                    + args.sync_weight * sync_loss
                    + args.sync_rank_weight * sync_rank
                    + args.temporal_weight * temporal
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            scaler.step(optimizer)
            scaler.update()
            metrics = {
                "loss": loss, "reconstruction": reconstruction, "audio_rank": audio_rank,
                "audio_advantage": (shifted_error - matched_error).mean(), "temporal": temporal,
                "matched_sync": matched_sync, "shifted_sync": shifted_sync,
                "cross_sync": cross_sync, "sync_rank": sync_rank,
            }
            for key, value in metrics.items():
                running[key] += float(value.detach())
            progress.set_postfix(loss=f"{running['loss']/step:.4f}", sync=f"{running['matched_sync']/step:.3f}")
        report = evaluate(model, syncnet, val_dataset, val_indices, device, args.frame_chunk)
        report["epoch"] = epoch
        report["train"] = {key: value / len(loader) for key, value in running.items()}
        history.append(report)
        score = float(np.mean([
            row["sync_offset_margin"] + row["sync_cross_margin"] + row["audio_input_advantage"]
            for row in report["domains"].values()
        ]))
        base_state = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
        state = {
            **{key: base_state[key] for key in ("architecture", "coordinate_contract_version", "audio_config", "base_checkpoint")},
            "stage": "lower_face_sync_authority_v4j_r7d", "r7c_checkpoint": str(args.base_checkpoint),
            "config": vars(args), "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "metrics": report,
        }
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        if report["gate"]["passed"] and score > best_score:
            best_score = score
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2, default=str) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    summary = {
        "stage": "lower_face_sync_authority_v4j_r7d",
        "best_checkpoint": str(args.output_dir / "checkpoint_best.pth") if (args.output_dir / "checkpoint_best.pth").is_file() else None,
        "last_metrics": history[-1],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
