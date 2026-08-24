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
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    DomainIdentityBalancedBatchSamplerV5,
    DomainIdentityBalancedSamplerV5,
    LowerFaceTextureDatasetV5,
    LowerFaceTextureV5,
    LowerFaceTextureV5Config,
    LowerFaceTextureV5LossConfig,
    deterministic_validation_indices_v5,
    lower_face_texture_v5_loss,
)


MODEL_KEYS = (
    "source_rgb", "source_masked", "references_skin_rgb", "target_points_px",
    "reference_points_px", "geometry81", "source_lip_support_mask",
    "target_lip_support_mask", "direct_rgb_ownership_mask",
    "safe_reference_skin_mask", "mouth_skin_transition_mask", "edit_union_mask",
    "alpha_target_mask", "nose_exclusion_mask",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the V5 exclusive-ownership RGB renderer.")
    parser.add_argument(
        "--manifest", type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V5_Train\manifest_v5.jsonl"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_texture_v5",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples-per-epoch", type=int, default=3000)
    parser.add_argument("--val-samples-per-identity", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--val-num-workers", type=int, default=0,
        help="Validation workers; zero avoids RAM spikes alongside persistent train workers.",
    )
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--grouped-batches", action="store_true")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--evaluate-before-training", action="store_true")
    parser.add_argument("--seed", type=int, default=531)
    return parser.parse_args()


def initialize_loader_worker(_: int) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def move(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def model_inputs(batch: dict) -> dict:
    return {key: batch[key] for key in MODEL_KEYS}


def bgr(value: torch.Tensor) -> np.ndarray:
    image = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(image * 255 + 0.5), cv2.COLOR_RGB2BGR)


def labeled(value: torch.Tensor, title: str) -> np.ndarray:
    image = bgr(value)
    cv2.rectangle(image, (0, 0), (image.shape[1], 25), (8, 8, 8), -1)
    cv2.putText(image, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .42, (245, 245, 245), 1, cv2.LINE_AA)
    return image


@torch.no_grad()
def evaluate(
    model: LowerFaceTextureV5,
    loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    epoch: int,
    loss_config: LowerFaceTextureV5LossConfig,
) -> dict:
    model.eval()
    values = defaultdict(lambda: defaultdict(list))
    previews = []
    preview_domains = defaultdict(int)
    for raw in tqdm(loader, desc="v5_val", leave=False):
        batch = move(raw, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            prediction = model(**model_inputs(batch))
            _, metrics = lower_face_texture_v5_loss(prediction, batch, loss_config)
        for item, domain in enumerate(raw["domain"]):
            edit = batch["edit_union_mask"][item:item + 1]
            mse = (
                (prediction["final_output"][item:item + 1] - batch["target_rgb"][item:item + 1]).square()
                * edit
            ).sum() / (edit.sum() * 3).clamp_min(1)
            row = values[str(domain)]
            row["mse"].append(float(mse))
            row["exterior_max"].append(float(
                ((prediction["final_output"][item] - batch["source_rgb"][item]).abs()
                 * (batch["alpha_target_mask"][item] == 0)).max()
            ))
            row["nose_max"].append(float(
                ((prediction["final_output"][item] - batch["source_rgb"][item]).abs()
                 * batch["nose_exclusion_mask"][item]).max()
            ))
            branch_regions = (
                ("direct_rgb", "direct_mouth_rgb", "direct_rgb_ownership_mask"),
                ("reference_rgb", "reference_skin_rgb", "safe_reference_skin_mask"),
                ("transition_rgb", "transition_rgb", "mouth_skin_transition_mask"),
                ("final_rgb", "final_output", "edit_union_mask"),
            )
            for metric_name, output_name, mask_name in branch_regions:
                mask = batch[mask_name][item]
                error = (
                    (prediction[output_name][item] - batch["target_rgb"][item]).abs() * mask
                ).sum() / (mask.sum() * 3).clamp_min(1)
                row[metric_name].append(float(error))
            if preview_domains[str(domain)] < 2:
                panels = (
                    labeled(batch["source_rgb"][item], f"{domain}: source"),
                    labeled(batch["source_masked"][item], "masked"),
                    labeled(batch["target_rgb"][item], "GT"),
                    labeled(prediction["direct_mouth_rgb"][item], "direct"),
                    labeled(prediction["reference_skin_rgb"][item], "reference skin"),
                    labeled(prediction["transition_rgb"][item], "transition"),
                    labeled(prediction["final_output"][item], "final"),
                    labeled(batch["alpha_target_mask"][item].repeat(3, 1, 1), "alpha"),
                )
                previews.append(np.hstack(panels))
                preview_domains[str(domain)] += 1
    domains = {}
    for domain, row in values.items():
        mse = float(np.mean(row["mse"]))
        domains[domain] = {
            "samples": len(row["mse"]),
            "edit_psnr": -10.0 * math.log10(max(mse, 1e-12)),
            **{name: float(np.mean(value)) for name, value in row.items() if name != "mse"},
        }
    if previews:
        cv2.imwrite(
            str(output_dir / f"preview_epoch_{epoch:03d}.jpg"),
            np.vstack(previews),
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
    model.train()
    return {"domains": domains}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = LowerFaceTextureDatasetV5(
        args.manifest, "train", chunk_cache_size=8, image_cache_size=96
    )
    val_dataset = LowerFaceTextureDatasetV5(
        args.manifest, "val", chunk_cache_size=1, image_cache_size=8
    )
    sampler = (
        DomainIdentityBalancedBatchSamplerV5(
            train_dataset, args.samples_per_epoch, args.batch_size, args.seed
        )
        if args.grouped_batches
        else DomainIdentityBalancedSamplerV5(
            train_dataset, args.samples_per_epoch, args.seed
        )
    )
    val_indices = deterministic_validation_indices_v5(
        val_dataset, args.val_samples_per_identity
    )
    loader_options = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        worker_init_fn=initialize_loader_worker if args.num_workers > 0 else None,
    )
    if args.num_workers > 0:
        loader_options["prefetch_factor"] = args.prefetch_factor
    if args.grouped_batches:
        grouped_options = dict(loader_options)
        grouped_options.pop("batch_size")
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=sampler,
            in_order=False if args.num_workers > 0 else True,
            **grouped_options,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            sampler=sampler,
            drop_last=True,
            in_order=False if args.num_workers > 0 else True,
            **loader_options,
        )
    val_options = dict(
        batch_size=args.batch_size,
        num_workers=args.val_num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        worker_init_fn=(
            initialize_loader_worker if args.val_num_workers > 0 else None
        ),
    )
    if args.val_num_workers > 0:
        val_options["prefetch_factor"] = min(args.prefetch_factor, 2)
    val_loader = DataLoader(
        Subset(val_dataset, val_indices), shuffle=False, **val_options
    )
    config = LowerFaceTextureV5Config(base_channels=args.base_channels)
    model = LowerFaceTextureV5(config).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4,
        fused=device.type == "cuda",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_config = LowerFaceTextureV5LossConfig()
    start_epoch, best_score, history = 0, -float("inf"), []
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state.get("architecture") != model.architecture_version:
            raise ValueError(f"Incompatible V5 resume checkpoint: {args.resume}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"])
        best_score = float(state.get("best_score", -float("inf")))
        history_path = args.output_dir / "history.json"
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
    parameters = sum(value.numel() for value in model.parameters())
    print(
        f"device={device} train_frames={len(train_dataset):,} val_frames={len(val_dataset):,} "
        f"val_selected={len(val_indices):,} trainable={parameters:,}", flush=True,
    )
    if args.evaluate_before_training and start_epoch == 0:
        baseline = evaluate(model, val_loader, device, args.output_dir, 0, loss_config)
        baseline["epoch"] = 0
        baseline["stage"] = "untrained_baseline"
        history.append(baseline)
        (args.output_dir / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(json.dumps(baseline), flush=True)
    for epoch in range(start_epoch + 1, args.epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        running = defaultdict(float)
        progress = tqdm(train_loader, desc=f"v5_train {epoch:02d}/{args.epochs}")
        for step, raw in enumerate(progress, 1):
            batch = move(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                prediction = model(**model_inputs(batch))
                loss, metrics = lower_face_texture_v5_loss(prediction, batch, loss_config)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            for name, value in metrics.items():
                running[name] += float(value)
            progress.set_postfix(loss=f"{running['total'] / step:.4f}")
        report = evaluate(model, val_loader, device, args.output_dir, epoch, loss_config)
        report["epoch"] = epoch
        report["train"] = {
            name: value / max(len(train_loader), 1) for name, value in running.items()
        }
        history.append(report)
        domain_psnr = [value["edit_psnr"] for value in report["domains"].values()]
        score = float(np.mean(domain_psnr)) if domain_psnr else -float("inf")
        state = {
            "architecture": model.architecture_version,
            "coordinate_mode": "same_frame_reconstruction",
            "mask_contract": "lower_face_exclusive_ownership_v5",
            "config": asdict(config),
            "loss_config": asdict(loss_config),
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "metrics": report,
            "manifest": str(args.manifest),
            "best_score": max(best_score, score),
        }
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        if score > best_score:
            best_score = score
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        (args.output_dir / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
