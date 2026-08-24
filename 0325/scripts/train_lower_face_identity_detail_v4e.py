from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import lpips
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
    LowerFaceIdentityDetailV4E,
    LowerFaceIdentityDetailV4EConfig,
    LowerFaceJointDetailV4F,
    LowerFaceJointDetailV4FConfig,
    LowerFaceStructureV4,
    LowerFaceStructureV4Config,
    LowerFaceTextureV4,
    LowerFaceTextureV4Config,
    deterministic_structure_validation_indices_v4,
    lower_face_identity_detail_v4e_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R6A identity/detail lower-face refinement pilot.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--texture-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth")
    parser.add_argument("--detail-checkpoint", type=Path, default=None)
    parser.add_argument("--probe-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_identity_detail_v4e_pilot")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples-per-epoch", type=int, default=3000)
    parser.add_argument("--val-samples-per-identity", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--residual-scale", type=float, default=0.12)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--pretrained-learning-rate", type=float, default=2e-5)
    parser.add_argument("--perceptual-weight", type=float, default=0.04)
    parser.add_argument("--perceptual-every", type=int, default=2)
    parser.add_argument("--rank-every", type=int, default=4)
    parser.add_argument("--rank-weight", type=float, default=0.10)
    parser.add_argument("--rank-margin", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=613)
    return parser.parse_args()


def load_texture(path: Path) -> LowerFaceTextureV4:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("coordinate_contract_version") != COORDINATE_CONTRACT_VERSION:
        raise ValueError(f"R6A requires a coordinate-fixed R4 checkpoint: {path}")
    structure_path = Path(state["structure_checkpoint"])
    if not structure_path.is_absolute():
        structure_path = PROJECT_ROOT / structure_path
    structure_state = torch.load(structure_path, map_location="cpu", weights_only=False)
    structure = LowerFaceStructureV4(LowerFaceStructureV4Config(**structure_state["config"]))
    structure.load_state_dict(structure_state["model"])
    texture = LowerFaceTextureV4(structure, LowerFaceTextureV4Config(**state["config"]))
    texture.load_state_dict(state["model"])
    return texture.eval().requires_grad_(False)


def load_probe(path: Path) -> LowerFaceGeometryProbeV2:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = LowerFaceGeometryProbeV2(int(state.get("base_channels", 24)))
    model.load_state_dict(state["model"])
    return model.cuda().eval().requires_grad_(False)


def move(batch: dict) -> dict:
    return {key: value.cuda(non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def inputs(batch: dict) -> dict:
    return {
        "source_rgb": batch["source_rgb"], "source_masked": batch["source_masked"],
        "references_rgb": batch["references_rgb"], "target_points_px": batch["target_points_px"],
        "reference_points_px": batch["reference_points_px"], "geometry81": batch["geometry81"],
    }


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (value * mask).sum((1, 2, 3)) / (mask.sum((1, 2, 3)) * value.shape[1]).clamp_min(1)


def laplacian(value: torch.Tensor) -> torch.Tensor:
    kernel = value.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    return F.conv2d(value, kernel.view(1, 1, 3, 3).expand(3, 1, 3, 3), padding=1, groups=3)


def bgr(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + 0.5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def labeled(value: torch.Tensor, text: str) -> np.ndarray:
    image = bgr(value)
    cv2.rectangle(image, (0, 0), (image.shape[1], 24), (10, 10, 10), -1)
    cv2.putText(image, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    return image


@torch.no_grad()
def evaluate(model, probe, loader, output_dir: Path, epoch: int, baseline_model=None) -> dict:
    model.eval()
    values = defaultdict(lambda: defaultdict(list))
    previews = defaultdict(list)
    scale = torch.tensor([319.0, 255.0], device="cuda")
    for raw in tqdm(loader, desc="r6a_val", leave=False):
        batch = move(raw)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = model(**inputs(batch))
            baseline = baseline_model(**inputs(batch)) if baseline_model is not None else None
            refined_probe = probe(prediction["output"])
            base_output = baseline["output"] if baseline is not None else prediction["base_output"]
            base_probe = probe(base_output)
        edit = batch["edit_mask"]
        identity_skin = edit * (1.0 - batch["lip_oral_mask"])
        refined_mse = masked_mean((prediction["output"] - batch["target_rgb"]).square(), edit)
        base_mse = masked_mean((base_output - batch["target_rgb"]).square(), edit)
        refined_skin = masked_mean((prediction["output"] - batch["target_rgb"]).square(), identity_skin)
        base_skin = masked_mean((base_output - batch["target_rgb"]).square(), identity_skin)
        target_hf = laplacian(batch["target_rgb"])
        refined_hf = laplacian(prediction["output"])
        base_hf = laplacian(base_output)
        refined_detail = masked_mean((refined_hf - target_hf).abs(), edit)
        base_detail = masked_mean((base_hf - target_hf).abs(), edit)
        target_energy = masked_mean(target_hf.abs(), edit).clamp_min(1e-6)
        refined_energy = masked_mean(refined_hf.abs(), edit) / target_energy
        base_energy = masked_mean(base_hf.abs(), edit) / target_energy
        refined_points = refined_probe["points_normalized"].float() * scale
        base_points = base_probe["points_normalized"].float() * scale
        target_points = batch["target_points_px"].float()
        for item, domain in enumerate(batch["domain"]):
            row = values[str(domain)]
            for name, tensor in {
                "refined_mse": refined_mse, "base_mse": base_mse,
                "refined_skin_mse": refined_skin, "base_skin_mse": base_skin,
                "refined_detail_error": refined_detail, "base_detail_error": base_detail,
                "refined_hf_energy_ratio": refined_energy, "base_hf_energy_ratio": base_energy,
            }.items():
                row[name].append(float(tensor[item]))
            row["refined_geometry_error_px"].append(float((refined_points[item] - target_points[item]).norm(dim=-1).mean()))
            row["base_geometry_error_px"].append(float((base_points[item] - target_points[item]).norm(dim=-1).mean()))
            row["geometry_drift_px"].append(float((refined_points[item] - base_points[item]).norm(dim=-1).mean()))
            if len(previews[str(domain)]) < 4:
                residual = (prediction["detail_residual"][item] / (2 * model.config.residual_scale) + 0.5).clamp(0, 1)
                previews[str(domain)].append(np.concatenate([
                    labeled(batch["source_rgb"][item], "source"),
                    labeled(batch["source_masked"][item], "masked source"),
                    labeled(batch["target_rgb"][item], "target GT"),
                    labeled(prediction["aligned_reference_rgb"][item], "aligned reference"),
                    labeled(base_output[item], "accepted baseline"),
                    labeled(prediction["output"][item], model.architecture_version),
                    labeled(residual, "detail residual"),
                    labeled(prediction["detail_gate"][item].repeat(3, 1, 1), "detail gate"),
                ], axis=1))
    domains = {}
    for domain, metrics in values.items():
        row = {name: float(np.mean(vals)) for name, vals in metrics.items()}
        row["refined_edit_psnr"] = -10 * math.log10(max(row.pop("refined_mse"), 1e-12))
        row["base_edit_psnr"] = -10 * math.log10(max(row.pop("base_mse"), 1e-12))
        row["refined_identity_skin_psnr"] = -10 * math.log10(max(row.pop("refined_skin_mse"), 1e-12))
        row["base_identity_skin_psnr"] = -10 * math.log10(max(row.pop("base_skin_mse"), 1e-12))
        domains[domain] = row
    gate = {
        "psnr_regression_below_0_2db": all(r["refined_edit_psnr"] >= r["base_edit_psnr"] - 0.2 for r in domains.values()),
        "detail_error_improves": all(r["refined_detail_error"] < r["base_detail_error"] for r in domains.values()),
        "identity_skin_improves": all(r["refined_identity_skin_psnr"] > r["base_identity_skin_psnr"] for r in domains.values()),
        "target_geometry_not_worse": all(
            r["refined_geometry_error_px"] <= r["base_geometry_error_px"] + 0.2
            for r in domains.values()
        ),
    }
    if baseline_model is not None:
        gate["high_frequency_energy_improves"] = all(
            r["refined_hf_energy_ratio"] > r["base_hf_energy_ratio"]
            for r in domains.values()
        )
    report = {"epoch": epoch, "domains": domains, "gate": {**gate, "passed": all(gate.values())}}
    panels = [panel for domain in sorted(previews) for panel in previews[domain]]
    if panels:
        cv2.imwrite(str(output_dir / f"preview_epoch_{epoch:03d}.jpg"), np.concatenate(panels), [cv2.IMWRITE_JPEG_QUALITY, 96])
    model.train()
    return report


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("R6A training requires CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = CachedTextureDatasetV4(args.index, args.split, "train", args.cache, seed=args.seed)
    val_dataset = CachedTextureDatasetV4(args.index, args.split, "val", args.cache, seed=args.seed + 1)
    sampler = DomainIdentityBalancedStructureSamplerV4(train_dataset, args.samples_per_epoch, args.seed)
    val_indices = deterministic_structure_validation_indices_v4(val_dataset, args.val_samples_per_identity)
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_dataset, sampler=sampler, drop_last=True, **options)
    val_loader = DataLoader(Subset(val_dataset, val_indices), shuffle=False, **options)
    config = LowerFaceIdentityDetailV4EConfig(args.base_channels, args.residual_scale)
    detail = LowerFaceIdentityDetailV4E(load_texture(args.texture_checkpoint), config)
    baseline_model = None
    if args.detail_checkpoint is not None:
        detail_state = torch.load(args.detail_checkpoint, map_location="cpu", weights_only=False)
        if detail_state.get("architecture") != LowerFaceIdentityDetailV4E.architecture_version:
            raise ValueError(f"R6B requires an R6A checkpoint: {args.detail_checkpoint}")
        detail.load_state_dict(detail_state["model"])
        baseline_model = LowerFaceIdentityDetailV4E(load_texture(args.texture_checkpoint), config)
        baseline_model.load_state_dict(detail_state["model"])
        baseline_model = baseline_model.cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
        model = LowerFaceJointDetailV4F(detail, LowerFaceJointDetailV4FConfig())
    else:
        model = detail
    model = model.cuda().to(memory_format=torch.channels_last)
    probe = load_probe(args.probe_checkpoint)
    parameters = [p for p in model.parameters() if p.requires_grad]
    parameter_groups = (
        model.parameter_groups(args.learning_rate, args.pretrained_learning_rate)
        if isinstance(model, LowerFaceJointDetailV4F)
        else parameters
    )
    optimizer = AdamW(parameter_groups, lr=args.learning_rate, weight_decay=1e-4, fused=True)
    perceptual = None
    if args.detail_checkpoint is not None and args.perceptual_weight > 0:
        perceptual = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    scaler = torch.amp.GradScaler("cuda")
    history, best_score, global_step = [], -float("inf"), 0
    print(f"device=cuda architecture={model.architecture_version} train={len(train_dataset):,} val_selected={len(val_indices):,} trainable={sum(p.numel() for p in parameters):,} frozen={sum(p.numel() for p in model.parameters() if not p.requires_grad):,}", flush=True)
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        running = defaultdict(float)
        progress = tqdm(train_loader, desc=f"r6a_train {epoch:02d}/{args.epochs}")
        for step, raw in enumerate(progress, 1):
            global_step += 1
            batch = move(raw)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(**inputs(batch))
                loss, metrics = lower_face_identity_detail_v4e_loss(prediction, batch)
                perceptual_loss = loss.new_zeros(())
                if perceptual is not None and global_step % max(args.perceptual_every, 1) == 0:
                    edit = batch["edit_mask"]
                    refined_region = prediction["output"] * edit + batch["target_rgb"] * (1.0 - edit)
                    perceptual_loss = perceptual(
                        refined_region.float() * 2.0 - 1.0,
                        batch["target_rgb"].float() * 2.0 - 1.0,
                    ).mean()
                    loss = loss + args.perceptual_weight * perceptual_loss
                rank = loss.new_zeros(())
                if args.rank_every > 0 and global_step % args.rank_every == 0:
                    permutation = torch.roll(torch.arange(len(batch["target_rgb"]), device="cuda"), 1)
                    wrong_inputs = inputs(batch)
                    wrong_inputs["target_points_px"] = batch["target_points_px"][permutation]
                    wrong_inputs["geometry81"] = batch["geometry81"][permutation]
                    wrong = model(**wrong_inputs)
                    correct_error = masked_mean((prediction["output"] - batch["target_rgb"]).abs(), batch["edit_mask"])
                    union = torch.maximum(batch["edit_mask"], wrong["alpha"].detach())
                    wrong_error = masked_mean((wrong["output"] - batch["target_rgb"]).abs(), union)
                    rank = F.relu(args.rank_margin + correct_error - wrong_error).mean()
                    loss = loss + args.rank_weight * rank
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            scaler.step(optimizer)
            scaler.update()
            for name, value in metrics.items():
                running[name] += float(value)
            running["rank"] += float(rank.detach())
            running["perceptual"] += float(perceptual_loss.detach())
            progress.set_postfix(loss=f"{running['total']/step:.4f}", detail=f"{running['detail']/step:.4f}")
        report = evaluate(model, probe, val_loader, args.output_dir, epoch, baseline_model)
        report["train"] = {name: value / max(len(train_loader), 1) for name, value in running.items()}
        history.append(report)
        score = float(np.mean([
            row["refined_edit_psnr"]
            + 0.25 * row["refined_identity_skin_psnr"]
            - row["refined_detail_error"] * 10.0
            - max(0.0, row["refined_geometry_error_px"] - row["base_geometry_error_px"]) * 2.0
            for row in report["domains"].values()
        ]))
        state = {
            "architecture": model.architecture_version,
            "coordinate_contract_version": COORDINATE_CONTRACT_VERSION,
            "config": asdict(config), "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "metrics": report,
            "texture_checkpoint": str(args.texture_checkpoint), "best_score": max(best_score, score),
            "detail_checkpoint": str(args.detail_checkpoint) if args.detail_checkpoint else None,
            "joint_config": asdict(model.joint_config) if isinstance(model, LowerFaceJointDetailV4F) else None,
        }
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        if score > best_score:
            best_score = score
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
    best = torch.load(args.output_dir / "checkpoint_best.pth", map_location="cpu", weights_only=False)
    summary = {
        "stage": model.architecture_version,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "frozen_r4_parameters": sum(p.numel() for p in model.texture.parameters()),
        "best_epoch": best["epoch"], "best_metrics": best["metrics"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
