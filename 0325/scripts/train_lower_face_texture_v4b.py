from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    COORDINATE_CONTRACT_VERSION,
    CachedTextureDatasetV4,
    DomainIdentityBalancedStructureSamplerV4,
    LowerFaceGeometryProbeV2,
    LowerFaceStructureV4,
    LowerFaceStructureV4Config,
    LowerFaceTextureV4,
    LowerFaceTextureV4Config,
    deterministic_structure_validation_indices_v4,
    lower_face_texture_v4_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V4B geometry-indexed lower-face texture pilot.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--structure-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_structure_v4a_mixed50/checkpoint_best.pth")
    parser.add_argument("--probe-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_mixed50")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples-per-epoch", type=int, default=3000)
    parser.add_argument("--val-samples-per-identity", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--rank-every", type=int, default=4)
    parser.add_argument("--rank-weight", type=float, default=0.2)
    parser.add_argument("--rank-margin", type=float, default=0.02)
    parser.add_argument("--reference-structure-weight", type=float, default=0.15)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=417)
    return parser.parse_args()


def load_structure(path: Path) -> LowerFaceStructureV4:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("architecture") != LowerFaceStructureV4.architecture_version:
        raise ValueError(f"Not a V4A structure checkpoint: {path}")
    model = LowerFaceStructureV4(LowerFaceStructureV4Config(**state["config"]))
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)


def load_probe(path: Path) -> LowerFaceGeometryProbeV2:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = LowerFaceGeometryProbeV2(int(state.get("base_channels", 24)))
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False).cuda()


def move(batch: dict) -> dict:
    return {key: value.cuda(non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def model_inputs(batch: dict, source_masked: torch.Tensor | None = None) -> dict:
    return {
        "source_rgb": batch["source_rgb"],
        "source_masked": batch["source_masked"] if source_masked is None else source_masked,
        "references_rgb": batch["references_rgb"],
        "target_points_px": batch["target_points_px"],
        "reference_points_px": batch["reference_points_px"],
        "geometry81": batch["geometry81"],
    }


def region_error(output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((output - target).abs() * mask).sum((1, 2, 3)) / (mask.sum((1, 2, 3)) * 3).clamp_min(1)


def low_frequency_luminance(value: torch.Tensor) -> torch.Tensor:
    luminance = value[:, 0:1] * 0.299 + value[:, 1:2] * 0.587 + value[:, 2:3] * 0.114
    return F.avg_pool2d(luminance, 15, stride=1, padding=7)


def bgr(value: torch.Tensor) -> np.ndarray:
    image = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(image * 255 + 0.5), cv2.COLOR_RGB2BGR)


def labeled(value: torch.Tensor, text: str) -> np.ndarray:
    image = bgr(value)
    cv2.rectangle(image, (0, 0), (image.shape[1], 24), (12, 12, 12), -1)
    cv2.putText(image, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .43, (245, 245, 245), 1, cv2.LINE_AA)
    return image


@torch.no_grad()
def evaluate(model: LowerFaceTextureV4, probe: LowerFaceGeometryProbeV2, loader: DataLoader, output_dir: Path, epoch: int) -> dict:
    model.eval()
    values = defaultdict(lambda: defaultdict(list))
    previews = defaultdict(list)
    scale = torch.tensor([319.0, 255.0], device="cuda")
    for raw in tqdm(loader, desc="v4b_val", leave=False):
        batch = move(raw)
        with torch.autocast("cuda", dtype=torch.float16):
            correct = model(**model_inputs(batch))
            permutation = torch.roll(torch.arange(len(batch["target_rgb"]), device="cuda"), 1)
            shuffled_inputs = model_inputs(batch)
            shuffled_inputs["target_points_px"] = batch["target_points_px"][permutation]
            shuffled_inputs["geometry81"] = batch["geometry81"][permutation]
            shuffled = model(**shuffled_inputs)
            reference_inputs = model_inputs(batch)
            reference_inputs["references_rgb"] = batch["references_rgb"][permutation]
            reference_inputs["reference_points_px"] = batch["reference_points_px"][permutation]
            swapped_reference = model(**reference_inputs)
            correct_probe = probe(correct["output"])
            shuffled_probe = probe(shuffled["output"])
            reference_probe = probe(swapped_reference["output"])
        correct_points = correct_probe["points_normalized"].float() * scale
        shuffled_points = shuffled_probe["points_normalized"].float() * scale
        reference_points = reference_probe["points_normalized"].float() * scale
        target_points = batch["target_points_px"].float()
        correct_mse = ((correct["output"] - batch["target_rgb"]).square() * batch["edit_mask"]).sum((1,2,3)) / (batch["edit_mask"].sum((1,2,3))*3).clamp_min(1)
        shuffled_l1 = region_error(shuffled["output"], batch["target_rgb"], batch["edit_mask"])
        correct_l1 = region_error(correct["output"], batch["target_rgb"], batch["edit_mask"])
        texture_effect = region_error(swapped_reference["output"], correct["output"], batch["edit_mask"])
        for item, domain in enumerate(batch["domain"]):
            row = values[str(domain)]
            row["mse"].append(float(correct_mse[item]))
            row["geometry_error_px"].append(float((correct_points[item] - target_points[item]).norm(dim=-1).mean()))
            row["shuffle_geometry_error_px"].append(float((shuffled_points[item] - target_points[item]).norm(dim=-1).mean()))
            row["shuffle_reconstruction_advantage"].append(float(shuffled_l1[item] - correct_l1[item]))
            row["reference_texture_effect"].append(float(texture_effect[item]))
            row["reference_swap_geometry_drift_px"].append(float((reference_points[item] - correct_points[item]).norm(dim=-1).mean()))
            if len(previews[str(domain)]) < 3:
                alpha = correct["alpha"][item].repeat(3, 1, 1)
                previews[str(domain)].append(np.concatenate([
                    labeled(batch["source_rgb"][item], "source"),
                    labeled(batch["source_masked"][item], "masked source"),
                    labeled(batch["references_rgb"][item, 0], "reference 1"),
                    labeled(batch["target_rgb"][item], "target GT"),
                    labeled(correct["output"][item], "V4B correct geometry"),
                    labeled(shuffled["output"][item], "shuffled geometry"),
                    labeled(correct["aligned_reference_rgb"][item], "indexed reference"),
                    labeled(alpha, "frozen V4A alpha"),
                ], axis=1))
    domains = {}
    for domain, metrics in values.items():
        domains[domain] = {name: float(np.mean(metric)) for name, metric in metrics.items() if name != "mse"}
        domains[domain]["edit_psnr"] = -10.0 * math.log10(max(float(np.mean(metrics["mse"])), 1e-12))
        domains[domain]["samples"] = len(metrics["mse"])
    gate = {
        "psnr_each_domain": all(row["edit_psnr"] >= 20.0 for row in domains.values()),
        "shuffle_worse_each_domain": all(row["shuffle_reconstruction_advantage"] >= 0.005 for row in domains.values()),
        "reference_changes_texture": all(row["reference_texture_effect"] >= 0.003 for row in domains.values()),
        "reference_preserves_geometry": all(row["reference_swap_geometry_drift_px"] <= 2.0 for row in domains.values()),
    }
    report = {"epoch": epoch, "domains": domains, "gate": {**gate, "passed": all(gate.values())}}
    rows = [panel for domain in sorted(previews) for panel in previews[domain]]
    if rows:
        cv2.imwrite(str(output_dir / f"preview_epoch_{epoch:03d}.jpg"), np.concatenate(rows, axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    model.train()
    return report


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("V4B training requires CUDA")
    if args.batch_size < 2:
        raise ValueError("V4B counterfactual evaluation requires --batch-size >= 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = CachedTextureDatasetV4(args.index, args.split, "train", args.cache, seed=args.seed)
    val_dataset = CachedTextureDatasetV4(args.index, args.split, "val", args.cache, seed=args.seed + 1)
    sampler = DomainIdentityBalancedStructureSamplerV4(train_dataset, args.samples_per_epoch, args.seed)
    val_indices = deterministic_structure_validation_indices_v4(val_dataset, args.val_samples_per_identity)
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_dataset, sampler=sampler, drop_last=True, **options)
    val_loader = DataLoader(Subset(val_dataset, val_indices), shuffle=False, **options)
    structure = load_structure(args.structure_checkpoint)
    config = LowerFaceTextureV4Config(base_channels=args.base_channels)
    model = LowerFaceTextureV4(structure, config).cuda().to(memory_format=torch.channels_last)
    probe = load_probe(args.probe_checkpoint)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(parameters, lr=args.learning_rate, weight_decay=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    history, best_score, global_step, start_epoch = [], -float("inf"), 0, 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state.get("architecture") != model.architecture_version:
            raise ValueError(f"Incompatible V4B resume checkpoint: {args.resume}")
        if state.get("coordinate_contract_version") != COORDINATE_CONTRACT_VERSION:
            raise ValueError(
                "Refusing to resume a V4B checkpoint trained with the legacy mixed-frame "
                f"contract: {args.resume}"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"])
        best_score = float(state.get("best_score", -float("inf")))
        history_path = args.output_dir / "history.json"
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        if not (args.output_dir / "checkpoint_best.pth").is_file():
            best_score = -float("inf")
    print(f"device=cuda train={len(train_dataset):,} val={len(val_dataset):,} val_selected={len(val_indices):,} trainable={sum(p.numel() for p in parameters):,} frozen_structure={sum(p.numel() for p in model.structure.parameters()):,}", flush=True)
    for epoch in range(start_epoch + 1, args.epochs + 1):
        sampler.set_epoch(epoch)
        running = defaultdict(float)
        progress = tqdm(train_loader, desc=f"v4b_train {epoch:02d}/{args.epochs}")
        for step, raw in enumerate(progress, 1):
            global_step += 1
            batch = move(raw)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(**model_inputs(batch))
                loss, metrics = lower_face_texture_v4_loss(prediction, batch)
                rank = loss.new_zeros(())
                reference_structure = loss.new_zeros(())
                if args.rank_every > 0 and global_step % args.rank_every == 0 and len(batch["target_rgb"]) > 1:
                    permutation = torch.roll(torch.arange(len(batch["target_rgb"]), device="cuda"), 1)
                    shuffled_points = batch["target_points_px"][permutation]
                    shuffled_geometry = batch["geometry81"][permutation]
                    with torch.no_grad():
                        shuffled_structure = model.structure(target_points_px=shuffled_points, geometry81=shuffled_geometry)
                        union = torch.maximum(prediction["alpha"].detach(), shuffled_structure["edit"].detach())
                    common_masked = batch["source_rgb"] * (1.0 - union)
                    correct_pair = model(**model_inputs(batch, common_masked))
                    shuffled_inputs = model_inputs(batch, common_masked)
                    shuffled_inputs["target_points_px"] = shuffled_points
                    shuffled_inputs["geometry81"] = shuffled_geometry
                    wrong_pair = model(**shuffled_inputs)
                    correct_error = region_error(correct_pair["output"], batch["target_rgb"], union)
                    wrong_error = region_error(wrong_pair["output"], batch["target_rgb"], union)
                    rank = F.relu(args.rank_margin + correct_error - wrong_error).mean()
                    swapped_inputs = model_inputs(batch, common_masked)
                    swapped_inputs["references_rgb"] = batch["references_rgb"][permutation]
                    swapped_inputs["reference_points_px"] = batch["reference_points_px"][permutation]
                    swapped = model(**swapped_inputs)
                    support = correct_pair["structure"]["motion"].detach()
                    reference_structure = (
                        (low_frequency_luminance(correct_pair["output"]) - low_frequency_luminance(swapped["output"])).abs()
                        * support
                    ).sum() / support.sum().clamp_min(1.0)
                    loss = loss + args.rank_weight * rank + args.reference_structure_weight * reference_structure
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            scaler.step(optimizer)
            scaler.update()
            for name, value in metrics.items():
                running[name] += float(value)
            running["rank"] += float(rank.detach())
            running["reference_structure"] += float(reference_structure.detach())
            progress.set_postfix(loss=f"{running['total']/step:.4f}", rank=f"{running['rank']/step:.4f}")
        report = evaluate(model, probe, val_loader, args.output_dir, epoch)
        report["train"] = {name: value / max(len(train_loader), 1) for name, value in running.items()}
        history.append(report)
        domain_score = np.mean([row["edit_psnr"] + 2.0 * row["shuffle_reconstruction_advantage"] - row["geometry_error_px"] for row in report["domains"].values()])
        state = {"architecture": model.architecture_version, "coordinate_contract_version": COORDINATE_CONTRACT_VERSION, "coordinate_mode": "same_frame_reconstruction", "config": asdict(config), "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "metrics": report, "structure_checkpoint": str(args.structure_checkpoint), "best_score": max(best_score, float(domain_score))}
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        if domain_score > best_score:
            best_score = float(domain_score)
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
    best = torch.load(args.output_dir / "checkpoint_best.pth", map_location="cpu", weights_only=False)
    summary = {"stage": "lower_face_texture_v4b_coordinate_fixed", "coordinate_contract_version": COORDINATE_CONTRACT_VERSION, "coordinate_mode": "same_frame_reconstruction", "trainable_parameters": sum(p.numel() for p in parameters), "frozen_structure_parameters": sum(p.numel() for p in model.structure.parameters()), "best_epoch": best["epoch"], "best_metrics": best["metrics"]}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
