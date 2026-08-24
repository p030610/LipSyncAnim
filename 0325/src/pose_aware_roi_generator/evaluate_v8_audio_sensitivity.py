from __future__ import annotations

import argparse
import csv
import heapq
import json
import random
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .dataset_v8_audio import AudioConditionedRoiDataset
from .model_v7_geometry_driven import GeometryImageProbe
from .train_v8_audio_film import (
    TrainV8Config,
    audio_spec_from_config,
    build_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare matched and batch-shuffled wav2vec conditioning for a "
            "trained V8 ROI generator."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split-name", choices=("train", "val", "test"), default="val")
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--visual-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--geometry-probe-checkpoint", type=Path)
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--channels-last",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def config_from_payload(payload: dict[str, Any]) -> TrainV8Config:
    valid_names = {field.name for field in fields(TrainV8Config)}
    values = {
        key: value
        for key, value in payload.items()
        if key in valid_names
    }
    return TrainV8Config(**values)


def per_sample_masked_charbonnier(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    error = torch.sqrt((prediction - target).square() + eps * eps)
    numerator = (error * mask).flatten(1).sum(dim=1)
    denominator = mask.expand_as(error).flatten(1).sum(dim=1).clamp_min(1.0)
    return numerator / denominator


def per_sample_geometry_cycle(
    prediction: torch.Tensor,
    target: torch.Tensor,
    teeth_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    coord = F.smooth_l1_loss(
        prediction[:, :80],
        target[:, :80],
        beta=0.01,
        reduction="none",
    ).mean(dim=1)
    teeth = F.smooth_l1_loss(
        prediction[:, 80:81],
        target[:, 80:81].clamp(0.0, 1.0),
        beta=0.05,
        reduction="none",
    ).mean(dim=1)
    return coord + float(teeth_weight) * teeth, coord, teeth


def tensor_to_rgb(tensor: torch.Tensor) -> np.ndarray:
    return np.uint8(
        tensor.detach()
        .float()
        .cpu()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
        * 255.0
    )


def mask_to_rgb(tensor: torch.Tensor) -> np.ndarray:
    array = np.uint8(
        tensor.detach().float().cpu().clamp(0.0, 1.0).squeeze(0).numpy()
        * 255.0
    )
    return np.repeat(array[..., None], 3, axis=2)


def difference_to_rgb(
    left: torch.Tensor,
    right: torch.Tensor,
    gain: float = 8.0,
) -> np.ndarray:
    delta = (left.detach().float() - right.detach().float()).abs().mean(dim=0)
    delta = (delta * gain).cpu().clamp(0.0, 1.0).numpy()
    red = np.clip(delta * 2.0, 0.0, 1.0)
    green = np.clip(1.5 - np.abs(delta * 4.0 - 1.5), 0.0, 1.0)
    blue = np.clip(1.0 - delta * 2.0, 0.0, 1.0)
    return np.uint8(np.stack([red, green, blue], axis=2) * 255.0)


def label_tile(array: np.ndarray, label: str) -> Image.Image:
    image = Image.fromarray(array)
    canvas = Image.new("RGB", (image.width, image.height + 28), "black")
    canvas.paste(image, (0, 28))
    draw = ImageDraw.Draw(canvas)
    text = label
    while len(text) > 5 and draw.textbbox((0, 0), text)[2] > image.width - 10:
        text = text[:-4] + "..."
    draw.text((5, 8), text, fill="white")
    return canvas


def save_visual_sheet(
    candidates: list[tuple[float, int, dict[str, Any]]],
    path: Path,
) -> None:
    if not candidates:
        return
    rows: list[Image.Image] = []
    ordered = sorted(candidates, key=lambda item: item[0], reverse=True)
    for _, _, candidate in ordered:
        labels = (
            f'{candidate["video_id"]} f{candidate["frame_idx"]:06d}',
            "reference",
            "geometry mask",
            f'correct d={candidate["correct_distance"]:.4f}',
            f'shuffled d={candidate["wrong_distance"]:.4f}',
            f'|delta| x8={candidate["audio_effect"]:.4f}',
            "target",
        )
        tiles = [
            label_tile(array, label)
            for array, label in zip(candidate["panels"], labels)
        ]
        row = Image.new(
            "RGB",
            (sum(tile.width for tile in tiles), max(tile.height for tile in tiles)),
            "black",
        )
        x = 0
        for tile in tiles:
            row.paste(tile, (x, 0))
            x += tile.width
        rows.append(row)
    sheet = Image.new(
        "RGB",
        (max(row.width for row in rows), sum(row.height for row in rows) + 36),
        "black",
    )
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (8, 12),
        "V8 held-out audio swap: same source/reference/geometry/pose, audio only changes",
        fill="white",
    )
    y = 36
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=94)


def mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64))) if values else float("nan")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = config_from_payload(checkpoint.get("config", {}))
    if args.data_root is not None:
        cfg.roi_root = str(args.data_root / "processed" / "Image")
        cfg.geometry_root = str(
            args.data_root
            / "processed"
            / "frontalized_facial81_with_only_trainsets"
        )
        cfg.pose_root = str(args.data_root / "processed" / "pose")
        cfg.audio_feature_root = str(
            args.data_root / "processed" / "features_layer6"
        )
        cfg.mouth_alignment_root = str(
            args.data_root / "processed" / "roi_metadata"
        )
        cfg.split_path = str(
            args.data_root / "splits" / "hdtf_identity_split_v1.json"
        )

    dataset = AudioConditionedRoiDataset(
        roi_root=cfg.roi_root,
        geometry_root=cfg.geometry_root,
        pose_root=cfg.pose_root,
        audio_feature_root=cfg.audio_feature_root,
        mouth_alignment_root=cfg.mouth_alignment_root,
        split_path=cfg.split_path,
        split_name=args.split_name,
        image_size=cfg.image_size,
        allow_missing_pose=cfg.allow_missing_pose,
        audio_spec=audio_spec_from_config(cfg),
        source_swap_probability=cfg.source_swap_probability,
        min_source_frame_gap=cfg.min_source_frame_gap,
        source_candidate_count=cfg.source_candidate_count,
        pose_candidate_fraction=cfg.pose_candidate_fraction,
        require_mouth_alignment=cfg.require_mouth_alignment,
    )
    if args.samples > 0 and args.samples < len(dataset):
        indices = np.linspace(
            0,
            len(dataset) - 1,
            args.samples,
            dtype=np.int64,
        ).tolist()
        evaluation_dataset = Subset(dataset, indices)
    else:
        evaluation_dataset = dataset
    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
    }
    if args.num_workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=4)
    loader = DataLoader(evaluation_dataset, **loader_kwargs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    probe_path = (
        args.geometry_probe_checkpoint
        if args.geometry_probe_checkpoint is not None
        else Path(cfg.geometry_probe_checkpoint)
    )
    if not probe_path.exists():
        raise FileNotFoundError(f"Geometry probe checkpoint is missing: {probe_path}")
    probe_payload = torch.load(probe_path, map_location="cpu", weights_only=False)
    probe = GeometryImageProbe(cfg.geometry_probe_base_channels).to(device).eval()
    probe.load_state_dict(probe_payload.get("model", probe_payload), strict=True)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        probe = probe.to(memory_format=torch.channels_last)

    autocast = (
        torch.autocast("cuda", dtype=torch.float16)
        if args.amp and device.type == "cuda"
        else nullcontext()
    )
    rows: list[dict[str, Any]] = []
    visual_heap: list[tuple[float, int, dict[str, Any]]] = []
    visual_serial = 0
    skipped_singleton = 0

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"v8_audio_swap_{args.split_name}"):
            source = batch["source"].to(device, non_blocking=True)
            reference = batch["reference"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            geometry = batch["geometry"].to(device, non_blocking=True).float()
            pose = batch["pose"].to(device, non_blocking=True).float()
            audio = batch["audio_window"].to(device, non_blocking=True)
            alignment = batch.get("mouth_alignment5")
            if alignment is not None:
                alignment = alignment.to(device, non_blocking=True)
            if source.shape[0] < 2:
                skipped_singleton += int(source.shape[0])
                continue
            if args.channels_last and device.type == "cuda":
                source = source.contiguous(memory_format=torch.channels_last)
                reference = reference.contiguous(memory_format=torch.channels_last)
                target = target.contiguous(memory_format=torch.channels_last)
            shift = max(1, source.shape[0] // 2)
            shuffled_audio = torch.roll(audio, shifts=shift, dims=0)

            with autocast:
                correct_out = model(
                    source,
                    reference,
                    geometry,
                    pose,
                    audio,
                    mouth_alignment5=alignment,
                )
                wrong_out = model(
                    source,
                    reference,
                    geometry,
                    pose,
                    shuffled_audio,
                    mouth_alignment5=alignment,
                )
                correct_geometry = probe(correct_out["rgb"], pose).float()
                wrong_geometry = probe(wrong_out["rgb"], pose).float()

            rank_mask = correct_out["geometry_inner_mouth_mask"].float()
            correct_distance = per_sample_masked_charbonnier(
                correct_out["synthesis_rgb"].float(),
                target.float(),
                rank_mask,
            )
            wrong_distance = per_sample_masked_charbonnier(
                wrong_out["synthesis_rgb"].float(),
                target.float(),
                rank_mask,
            )
            audio_effect = per_sample_masked_charbonnier(
                correct_out["synthesis_rgb"].float(),
                wrong_out["synthesis_rgb"].float(),
                rank_mask,
            )
            full_audio_effect = (
                correct_out["rgb"].float() - wrong_out["rgb"].float()
            ).abs().flatten(1).mean(dim=1)
            correct_cycle, correct_coord, correct_teeth = per_sample_geometry_cycle(
                correct_geometry,
                geometry,
                cfg.geometry_cycle_teeth_weight,
            )
            wrong_cycle, wrong_coord, wrong_teeth = per_sample_geometry_cycle(
                wrong_geometry,
                geometry,
                cfg.geometry_cycle_teeth_weight,
            )
            correct_rmse = torch.sqrt(
                (correct_geometry[:, :80] - geometry[:, :80]).square().mean(dim=1)
            )
            wrong_rmse = torch.sqrt(
                (wrong_geometry[:, :80] - geometry[:, :80]).square().mean(dim=1)
            )
            correct_teeth_abs = (
                correct_geometry[:, 80] - geometry[:, 80].clamp(0.0, 1.0)
            ).abs()
            wrong_teeth_abs = (
                wrong_geometry[:, 80] - geometry[:, 80].clamp(0.0, 1.0)
            ).abs()

            wrong_video_ids = list(np.roll(np.asarray(batch["video_id"]), shift))
            for index in range(source.shape[0]):
                row = {
                    "video_id": str(batch["video_id"][index]),
                    "frame_idx": int(batch["frame_idx"][index]),
                    "wrong_audio_video_id": str(wrong_video_ids[index]),
                    "correct_distance": float(correct_distance[index]),
                    "wrong_distance": float(wrong_distance[index]),
                    "rank_advantage": float(
                        wrong_distance[index] - correct_distance[index]
                    ),
                    "rank_pass": int(correct_distance[index] < wrong_distance[index]),
                    "margin_pass": int(
                        wrong_distance[index] - correct_distance[index]
                        >= cfg.audio_rank_margin
                    ),
                    "audio_effect": float(audio_effect[index]),
                    "full_audio_effect": float(full_audio_effect[index]),
                    "correct_geometry_cycle": float(correct_cycle[index]),
                    "wrong_geometry_cycle": float(wrong_cycle[index]),
                    "correct_geometry_coord": float(correct_coord[index]),
                    "wrong_geometry_coord": float(wrong_coord[index]),
                    "correct_geometry_teeth": float(correct_teeth[index]),
                    "wrong_geometry_teeth": float(wrong_teeth[index]),
                    "correct_geometry_rmse": float(correct_rmse[index]),
                    "wrong_geometry_rmse": float(wrong_rmse[index]),
                    "correct_teeth_abs": float(correct_teeth_abs[index]),
                    "wrong_teeth_abs": float(wrong_teeth_abs[index]),
                }
                rows.append(row)
                if args.visual_samples <= 0:
                    continue
                panels = (
                    tensor_to_rgb(source[index]),
                    tensor_to_rgb(reference[index]),
                    mask_to_rgb(rank_mask[index]),
                    tensor_to_rgb(correct_out["rgb"][index]),
                    tensor_to_rgb(wrong_out["rgb"][index]),
                    difference_to_rgb(
                        correct_out["rgb"][index],
                        wrong_out["rgb"][index],
                    ),
                    tensor_to_rgb(target[index]),
                )
                candidate = {
                    **row,
                    "panels": panels,
                }
                entry = (row["audio_effect"], visual_serial, candidate)
                visual_serial += 1
                if len(visual_heap) < args.visual_samples:
                    heapq.heappush(visual_heap, entry)
                elif entry[0] > visual_heap[0][0]:
                    heapq.heapreplace(visual_heap, entry)

    if not rows:
        raise RuntimeError("No samples were evaluated.")
    metrics = {
        "checkpoint": str(args.checkpoint),
        "geometry_probe_checkpoint": str(probe_path),
        "split": args.split_name,
        "samples": len(rows),
        "skipped_singleton_samples": skipped_singleton,
        "audio_rank_margin": cfg.audio_rank_margin,
        "inner_mouth_correct_distance": mean(
            [row["correct_distance"] for row in rows]
        ),
        "inner_mouth_shuffled_distance": mean(
            [row["wrong_distance"] for row in rows]
        ),
        "mean_rank_advantage": mean([row["rank_advantage"] for row in rows]),
        "rank_accuracy": mean([row["rank_pass"] for row in rows]),
        "margin_success_rate": mean([row["margin_pass"] for row in rows]),
        "inner_mouth_audio_effect": mean([row["audio_effect"] for row in rows]),
        "full_frame_audio_effect": mean(
            [row["full_audio_effect"] for row in rows]
        ),
        "correct_geometry_cycle": mean(
            [row["correct_geometry_cycle"] for row in rows]
        ),
        "shuffled_geometry_cycle": mean(
            [row["wrong_geometry_cycle"] for row in rows]
        ),
        "geometry_cycle_advantage": mean(
            [
                row["wrong_geometry_cycle"] - row["correct_geometry_cycle"]
                for row in rows
            ]
        ),
        "correct_geometry_rmse": mean(
            [row["correct_geometry_rmse"] for row in rows]
        ),
        "shuffled_geometry_rmse": mean(
            [row["wrong_geometry_rmse"] for row in rows]
        ),
        "correct_teeth_absolute_error": mean(
            [row["correct_teeth_abs"] for row in rows]
        ),
        "shuffled_teeth_absolute_error": mean(
            [row["wrong_teeth_abs"] for row in rows]
        ),
    }
    metrics["verdict"] = {
        "audio_path_is_active": bool(metrics["inner_mouth_audio_effect"] >= 0.005),
        "matched_audio_wins_more_than_chance": bool(metrics["rank_accuracy"] >= 0.55),
        "ranking_margin_is_learned": bool(metrics["margin_success_rate"] >= 0.5),
    }

    metrics_path = args.out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    csv_path = args.out_dir / "samples.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    sheet_path = args.out_dir / "audio_swap_sheet.jpg"
    save_visual_sheet(visual_heap, sheet_path)
    print(json.dumps(metrics, indent=2))
    print(f"metrics={metrics_path}")
    print(f"samples={csv_path}")
    print(f"sheet={sheet_path}")


if __name__ == "__main__":
    main()
