from __future__ import annotations

import argparse
import json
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
    CachedStructureDatasetV4,
    DomainIdentityBalancedStructureSamplerV4,
    LowerFaceStructureV4,
    LowerFaceStructureV4Config,
    deterministic_structure_validation_indices_v4,
    lower_face_structure_v4_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Held-out mixed-domain V4A-50 structure pilot.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_structure_v4a_mixed50")
    parser.add_argument("--initialize", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_structure_v4a_overfit_final/checkpoint_best.pth")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--samples-per-epoch", type=int, default=5000)
    parser.add_argument("--val-samples-per-identity", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=413)
    return parser.parse_args()


def sample_iou(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = prediction > 0.5
    target = target > 0.5
    intersection = (prediction & target).sum((1, 2, 3)).float()
    union = (prediction | target).sum((1, 2, 3)).float().clamp_min(1)
    return intersection / union


def _forward(model: LowerFaceStructureV4, batch: dict, shuffled: bool = False) -> dict:
    points = batch["target_points_px"].cuda(non_blocking=True)
    geometry81 = batch["geometry81"].cuda(non_blocking=True)
    if shuffled and len(points) > 1:
        permutation = torch.roll(torch.arange(len(points), device=points.device), 1)
        points = points[permutation]
        geometry81 = geometry81[permutation]
    return model(target_points_px=points, geometry81=geometry81)


def _domain_means(values: dict[str, dict[str, list[float]]]) -> dict:
    return {
        domain: {name: float(np.mean(metric)) for name, metric in metrics.items()}
        for domain, metrics in values.items()
    }


@torch.no_grad()
def evaluate(
    model: LowerFaceStructureV4,
    loader: DataLoader,
    output_dir: Path,
    epoch: int,
) -> dict:
    model.eval()
    names = ("lip_oral", "motion", "edit")
    correct: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    shuffled: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    identity_items: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    preview: dict[str, list[np.ndarray]] = defaultdict(list)

    for batch in tqdm(loader, desc="v4a50_val", leave=False):
        targets = {name: batch[f"{name}_mask"].cuda(non_blocking=True) for name in names}
        prediction = _forward(model, batch)
        ablation = _forward(model, batch, shuffled=True)
        for item in range(len(batch["domain"])):
            domain = str(batch["domain"][item])
            identity = (domain, str(batch["identity"][item]))
            for name in names:
                correct[domain][f"{name}_iou"].append(float(sample_iou(prediction[name][item:item+1], targets[name][item:item+1])[0]))
                shuffled[domain][f"{name}_iou"].append(float(sample_iou(ablation[name][item:item+1], targets[name][item:item+1])[0]))
            pred_small = torch.cat([F.interpolate(prediction[name][item:item+1], (64, 80), mode="area") for name in names], 1)
            truth_small = torch.cat([F.interpolate(targets[name][item:item+1], (64, 80), mode="area") for name in names], 1)
            identity_items[identity].append((pred_small.flatten().cpu().numpy(), truth_small.flatten().cpu().numpy()))
            if len(preview[domain]) < 4:
                tiles = []
                for name in names:
                    gt = np.uint8(targets[name][item, 0].cpu().numpy() * 255)
                    pred = np.uint8(prediction[name][item, 0].cpu().numpy().clip(0, 1) * 255)
                    tiles.extend([cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR), cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)])
                panel = np.concatenate(tiles, axis=1)
                cv2.putText(panel, f"{domain} GT/pred: lip | motion | edit", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1, cv2.LINE_AA)
                preview[domain].append(panel)

    retrieval = []
    response = []
    for items in identity_items.values():
        if len(items) < 2:
            continue
        predictions = np.stack([item[0] for item in items])
        truths = np.stack([item[1] for item in items])
        # Use at most eight targets selected greedily by GT-mask diversity.
        selected = [0]
        nearest = np.linalg.norm(truths - truths[0], axis=1)
        while len(selected) < min(8, len(items)):
            choice = int(np.argmax(nearest))
            selected.append(choice)
            nearest = np.minimum(nearest, np.linalg.norm(truths - truths[choice], axis=1))
            nearest[selected] = -1
        predictions = predictions[selected]
        truths = truths[selected]
        distances = np.abs(predictions[:, None] - truths[None]).mean(2)
        retrieval.append(float(np.mean(np.argmin(distances, axis=1) == np.arange(len(selected)))))
        requested = truths[1:] - truths[:1]
        actual = predictions[1:] - predictions[:1]
        ratio = np.sum(actual * requested, axis=1) / np.maximum(np.sum(requested * requested, axis=1), 1e-6)
        response.extend(np.clip(ratio, -1, 2).tolist())

    correct_means = _domain_means(correct)
    shuffled_means = _domain_means(shuffled)
    drops = {
        domain: {
            name: correct_means[domain][name] - shuffled_means[domain][name]
            for name in correct_means[domain]
        }
        for domain in correct_means
    }
    metrics = {
        "epoch": epoch,
        "domains": correct_means,
        "geometry_shuffled_domains": shuffled_means,
        "geometry_shuffle_iou_drop": drops,
        "target_retrieval_accuracy": float(np.mean(retrieval)),
        "counterfactual_response_ratio": float(np.mean(response)),
    }
    gate = {
        "lip_iou_each_domain": all(value["lip_oral_iou"] >= 0.85 for value in correct_means.values()),
        "motion_edit_iou_each_domain": all(value["motion_iou"] >= 0.90 and value["edit_iou"] >= 0.90 for value in correct_means.values()),
        "retrieval": metrics["target_retrieval_accuracy"] >= 0.90,
        "counterfactual_response": metrics["counterfactual_response_ratio"] >= 0.80,
        "shuffle_degrades_all": all(drop > 0.02 for values in drops.values() for drop in values.values()),
    }
    metrics["gate"] = {**gate, "passed": all(gate.values())}
    if preview:
        sheet = np.concatenate([np.concatenate(preview[domain], axis=0) for domain in sorted(preview)], axis=0)
        cv2.imwrite(str(output_dir / f"preview_epoch_{epoch:03d}.jpg"), sheet)
    model.train()
    return metrics


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("This pilot requires CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = CachedStructureDatasetV4(args.index, args.split, "train", args.cache)
    val_dataset = CachedStructureDatasetV4(args.index, args.split, "val", args.cache)
    sampler = DomainIdentityBalancedStructureSamplerV4(train_dataset, args.samples_per_epoch, args.seed)
    val_indices = deterministic_structure_validation_indices_v4(val_dataset, args.val_samples_per_identity)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(Subset(val_dataset, val_indices), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)

    config = LowerFaceStructureV4Config(256, 320, args.base_channels)
    model = LowerFaceStructureV4(config).cuda().to(memory_format=torch.channels_last)
    initialized_from = None
    if args.initialize and args.initialize.is_file():
        payload = torch.load(args.initialize, map_location="cpu", weights_only=False)
        if payload.get("architecture") != model.architecture_version:
            raise ValueError(f"Incompatible initialization: {payload.get('architecture')}")
        model.load_state_dict(payload["model"])
        initialized_from = str(args.initialize)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    history = []
    best_score = -1.0
    print(f"device=cuda train_cached={len(train_dataset):,} val_cached={len(val_dataset):,} val_selected={len(val_indices):,} train_ids={len(train_dataset.identities)} val_ids={len(val_dataset.identities)} init={initialized_from}", flush=True)

    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        running = 0.0
        progress = tqdm(train_loader, desc=f"v4a50_train {epoch:02d}/{args.epochs}")
        for step, batch in enumerate(progress, 1):
            optimizer.zero_grad(set_to_none=True)
            target = {key: value.cuda(non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(target_points_px=target["target_points_px"], geometry81=target["geometry81"])
                loss, _ = lower_face_structure_v4_loss(prediction, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            progress.set_postfix(loss=f"{running / step:.4f}")
        metrics = evaluate(model, val_loader, args.output_dir, epoch)
        metrics["train_loss"] = running / max(len(train_loader), 1)
        history.append(metrics)
        domain_score = np.mean([np.mean(list(values.values())) for values in metrics["domains"].values()])
        score = float(domain_score + metrics["target_retrieval_accuracy"] + min(metrics["counterfactual_response_ratio"], 1.0))
        state = {
            "architecture": model.architecture_version,
            "config": asdict(config),
            "epoch": epoch,
            "model": model.state_dict(),
            "metrics": metrics,
            "initialized_from": initialized_from,
        }
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        if score > best_score:
            best_score = score
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics), flush=True)

    best = torch.load(args.output_dir / "checkpoint_best.pth", map_location="cpu", weights_only=False)
    summary = {
        "stage": "lower_face_structure_v4a_mixed50",
        "train_cached_frames": len(train_dataset),
        "validation_cached_frames": len(val_dataset),
        "validation_selected_frames": len(val_indices),
        "train_identities": len(train_dataset.identities),
        "validation_identities": len(val_dataset.identities),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "best_epoch": int(best["epoch"]),
        "best_metrics": best["metrics"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
