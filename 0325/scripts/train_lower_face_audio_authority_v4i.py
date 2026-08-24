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
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
for path in (SRC_ROOT, Path(__file__).parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lower_face_generator_v2 import (  # noqa: E402
    COORDINATE_CONTRACT_VERSION,
    AudioCachedTextureDatasetV4I,
    DomainIdentityBalancedStructureSamplerV4,
    LowerFaceAudioAuthorityV4I,
    LowerFaceAudioAuthorityV4IConfig,
)
from render_lower_face_v4_r5_alignment import load_detail_model, load_model  # noqa: E402
from lower_face_generator_v2.causal_controls import coarse_lip_geometry  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R7C temporal wav2vec authority pilot.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--texture-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth")
    parser.add_argument("--base-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_authority_v4h_teeth_branch_pilot/checkpoint_best.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_audio_authority_v4i_pilot")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--samples-per-epoch", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--audio-window-size", type=int, default=17)
    parser.add_argument("--audio-channels", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=20)
    parser.add_argument("--residual-scale", type=float, default=0.08)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--rank-weight", type=float, default=1.0)
    parser.add_argument("--rank-margin", type=float, default=0.0008)
    parser.add_argument("--preservation-weight", type=float, default=0.35)
    parser.add_argument("--audio-response-weight", type=float, default=0.05)
    parser.add_argument("--minimum-response", type=float, default=0.001)
    parser.add_argument("--coarse-reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--val-samples-per-domain", type=int, default=12)
    parser.add_argument("--seed", type=int, default=752)
    return parser.parse_args()


def move(raw: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in raw.items()}


def model_inputs(batch: dict, audio=None) -> dict:
    return {
        "source_rgb": batch["source_rgb"], "source_masked": batch["source_masked"],
        "references_rgb": batch["references_rgb"], "target_points_px": batch["target_points_px"],
        "reference_points_px": batch["reference_points_px"], "geometry81": batch["geometry81"],
        "audio_window": batch["audio_window"] if audio is None else audio,
    }


def coarse_inputs(batch: dict, audio=None) -> dict:
    geometry, points = coarse_lip_geometry(
        batch["geometry81"], batch["target_points_px"]
    )
    result = model_inputs(batch, audio)
    result["geometry81"] = geometry
    result["target_points_px"] = points
    return result


def sample_error(output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((output - target).abs() * mask).sum((1, 2, 3)) / (
        mask.sum((1, 2, 3)) * output.shape[1]
    ).clamp_min(1.0)


def validation_indices(dataset, count: int) -> list[int]:
    result = []
    for domain in ("hdtf", "voxceleb2"):
        values = [
            index for index, (clip_index, _, _) in enumerate(dataset.records)
            if str(dataset.rows[clip_index]["domain"]) == domain
        ]
        positions = np.linspace(0, len(values) - 1, min(count, len(values))).round().astype(int)
        result.extend(values[position] for position in positions)
    return result


@torch.no_grad()
def evaluate(model, dataset, indices, device) -> dict:
    model.eval()
    rows = defaultdict(lambda: defaultdict(list))
    for index in tqdm(indices, desc="r7c_val", leave=False):
        sample = dataset[index]
        batch = move({key: value[None] if torch.is_tensor(value) else [value] for key, value in sample.items()}, device)
        # A distant window from another domain/identity is a deterministic counterfactual.
        wrong_index = indices[(indices.index(index) + len(indices) // 2) % len(indices)]
        wrong_audio = dataset[wrong_index]["audio_window"][None].to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            matched = model(**model_inputs(batch))
            coarse_matched = model(**coarse_inputs(batch))
            coarse_shuffled = model(**coarse_inputs(batch, wrong_audio))
        mask = batch["edit_mask"]
        matched_error = sample_error(matched["output"], batch["target_rgb"], mask)
        coarse_matched_error = sample_error(coarse_matched["output"], batch["target_rgb"], mask)
        shuffled_error = sample_error(coarse_shuffled["output"], batch["target_rgb"], mask)
        base_error = sample_error(matched["base_output"], batch["target_rgb"], mask)
        response = sample_error(coarse_matched["output"], coarse_shuffled["output"], mask)
        domain = str(sample["domain"])
        rows[domain]["matched_error"].append(float(coarse_matched_error))
        rows[domain]["normal_matched_error"].append(float(matched_error))
        rows[domain]["shuffled_error"].append(float(shuffled_error))
        rows[domain]["base_error"].append(float(base_error))
        rows[domain]["audio_response"].append(float(response))
    domains = {}
    for domain, values in rows.items():
        row = {name: float(np.mean(items)) for name, items in values.items()}
        row["audio_advantage"] = row["shuffled_error"] - row["matched_error"]
        row["matched_psnr_proxy"] = -20 * math.log10(max(row["normal_matched_error"], 1e-8))
        row["base_psnr_proxy"] = -20 * math.log10(max(row["base_error"], 1e-8))
        domains[domain] = row
    gate = {
        "matched_beats_shuffled_both_domains": all(row["audio_advantage"] > 0 for row in domains.values()),
        "nonzero_audio_response_both_domains": all(row["audio_response"] >= 2e-4 for row in domains.values()),
        "quality_regression_below_0_2db": all(
            row["matched_psnr_proxy"] >= row["base_psnr_proxy"] - 0.2 for row in domains.values()
        ),
    }
    return {"domains": domains, "gate": {**gate, "passed": all(gate.values())}}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("R7C training requires CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    texture = load_model(args.texture_checkpoint, device)
    base = load_detail_model(args.base_checkpoint, texture, device)
    config = LowerFaceAudioAuthorityV4IConfig(
        audio_channels=args.audio_channels, base_channels=args.base_channels,
        residual_scale=args.residual_scale,
    )
    model = LowerFaceAudioAuthorityV4I(base, config).to(device, memory_format=torch.channels_last)
    train = AudioCachedTextureDatasetV4I(
        args.index, args.split, "train", args.cache, seed=args.seed,
        audio_window_size=args.audio_window_size,
    )
    val = AudioCachedTextureDatasetV4I(
        args.index, args.split, "val", args.cache, seed=args.seed + 1,
        audio_window_size=args.audio_window_size,
    )
    sampler = DomainIdentityBalancedStructureSamplerV4(train, args.samples_per_epoch, args.seed)
    loader = DataLoader(
        train, sampler=sampler, batch_size=args.batch_size, drop_last=True,
        num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0,
    )
    val_indices = validation_indices(val, args.val_samples_per_domain)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(parameters, lr=args.learning_rate, weight_decay=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    history, best_score, global_step = [], -float("inf"), 0
    print(
        f"device=cuda stage=R7C trainable={sum(p.numel() for p in parameters):,} "
        f"window={args.audio_window_size} samples={args.samples_per_epoch:,}", flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        running = defaultdict(float)
        progress = tqdm(loader, desc=f"r7c_train {epoch:02d}/{args.epochs}")
        for step, raw in enumerate(progress, 1):
            global_step += 1
            batch = move(raw, device)
            permutation = torch.roll(torch.arange(len(batch["audio_window"]), device=device), 1)
            wrong_audio = batch["audio_window"][permutation]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                matched = model(**model_inputs(batch))
                coarse_matched = model(**coarse_inputs(batch))
                coarse_shuffled = model(**coarse_inputs(batch, wrong_audio))
                matched_error = sample_error(matched["output"], batch["target_rgb"], batch["edit_mask"])
                coarse_matched_error = sample_error(
                    coarse_matched["output"], batch["target_rgb"], batch["edit_mask"]
                )
                shuffled_error = sample_error(
                    coarse_shuffled["output"], batch["target_rgb"], batch["edit_mask"]
                )
                reconstruction = matched_error.mean()
                coarse_reconstruction = coarse_matched_error.mean()
                preservation = sample_error(matched["output"], matched["base_output"], batch["edit_mask"]).mean()
                rank = F.relu(args.rank_margin + coarse_matched_error - shuffled_error).mean()
                response = sample_error(
                    coarse_matched["output"], coarse_shuffled["output"], batch["edit_mask"]
                ).mean()
                response_floor = F.relu(args.minimum_response - response)
                loss = (
                    reconstruction
                    + args.coarse_reconstruction_weight * coarse_reconstruction
                    + args.preservation_weight * preservation
                    + args.rank_weight * rank + args.audio_response_weight * response_floor
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            scaler.step(optimizer)
            scaler.update()
            for name, value in {
                "loss": loss, "reconstruction": reconstruction,
                "coarse_reconstruction": coarse_reconstruction,
                "preservation": preservation, "rank": rank,
                "audio_response": response,
                "audio_advantage": (shuffled_error - coarse_matched_error).mean(),
            }.items():
                running[name] += float(value.detach())
            progress.set_postfix(loss=f"{running['loss']/step:.4f}", adv=f"{running['audio_advantage']/step:.5f}")
        report = evaluate(model, val, val_indices, device)
        report["epoch"] = epoch
        report["train"] = {name: value / len(loader) for name, value in running.items()}
        history.append(report)
        score = float(np.mean([
            row["matched_psnr_proxy"] + 100 * row["audio_advantage"]
            for row in report["domains"].values()
        ]))
        state = {
            "architecture": model.architecture_version,
            "coordinate_contract_version": COORDINATE_CONTRACT_VERSION,
            "audio_config": vars(config), "config": vars(args),
            "base_checkpoint": str(args.base_checkpoint), "epoch": epoch,
            "global_step": global_step, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "metrics": report, "best_score": max(best_score, score),
        }
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        torch.save(state, args.output_dir / f"checkpoint_epoch_{epoch:03d}.pth")
        if report["gate"]["passed"] and score > best_score:
            best_score = score
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    summary = {
        "stage": "lower_face_audio_authority_v4i_r7c",
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "best_checkpoint": str(args.output_dir / "checkpoint_best.pth") if (args.output_dir / "checkpoint_best.pth").is_file() else None,
        "last_metrics": history[-1],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
