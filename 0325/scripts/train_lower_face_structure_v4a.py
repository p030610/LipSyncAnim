from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.optim import AdamW
from tqdm import trange

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceStructureV4,
    LowerFaceStructureV4Config,
    Mixed50RendererDataset,
    lower_face_structure_v4_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V4A geometry-only structure overfit.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_structure_v4a_overfit")
    parser.add_argument("--clip-id", default="AdamSmith_0")
    parser.add_argument("--targets", type=int, default=8)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--initialize", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=413)
    return parser.parse_args()


def cached_frames(root: Path, row: dict) -> list[int]:
    directory = root / row["domain"] / f"{row['clip_id']}_o14_c0.0500_d3"
    return sorted(int(path.stem[1:]) for path in directory.glob("f*.npz"))


def select_samples(dataset, clip_id: str, cache: Path, count: int) -> tuple[list[dict], dict]:
    selected_clip = next(
        index for index, base_clip in enumerate(dataset.local_clips)
        if dataset.base.clips[base_clip].row["clip_id"] == clip_id
    )
    row = dataset.base.clips[dataset.local_clips[selected_clip]].row
    frames = cached_frames(cache, row)
    if len(frames) > 96:
        positions = np.linspace(0, len(frames) - 1, 96).round().astype(int)
        frames = [frames[index] for index in sorted(set(positions.tolist()))]
    samples = [dataset.base[dataset._base_index(selected_clip, frame)] for frame in frames]
    features = torch.stack([sample["geometry81"] for sample in samples]).float()
    features = (features - features.mean(0)) / features.std(0).clamp_min(1e-3)
    selected = [int(torch.linalg.vector_norm(features, dim=1).argmin())]
    distance = torch.cdist(features, features[selected]).squeeze(1)
    while len(selected) < min(count, len(samples)):
        choice = int(distance.argmax())
        selected.append(choice)
        distance = torch.minimum(distance, torch.cdist(features, features[[choice]]).squeeze(1))
        distance[selected] = -1
    result = [samples[index] for index in selected]
    return result, {"domain": row["domain"], "identity": row["identity"], "clip_id": row["clip_id"], "frames": [int(value["frame_index"]) for value in result]}


def stack(samples: list[dict], device: torch.device) -> dict:
    keys = ("target_points_px", "target_geometry_xyz", "geometry81", "projection19", "pose6", "lip_oral_mask", "motion_mask", "edit_mask")
    return {key: torch.stack([sample[key] for sample in samples]).to(device) for key in keys}


def iou(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = prediction > 0.5
    target = target > 0.5
    intersection = (prediction & target).sum((1, 2, 3)).float()
    union = (prediction | target).sum((1, 2, 3)).float().clamp_min(1)
    return intersection / union


@torch.no_grad()
def evaluate(model, batch: dict, output: Path, step: int) -> dict:
    model.eval()
    prediction = model(
        target_points_px=batch["target_points_px"], geometry81=batch["geometry81"],
        target_geometry_xyz=batch["target_geometry_xyz"], projection19=batch["projection19"], pose6=batch["pose6"],
    )
    names = ("lip_oral", "motion", "edit")
    targets = {"lip_oral": batch["lip_oral_mask"], "motion": batch["motion_mask"], "edit": batch["edit_mask"]}
    metrics = {f"{name}_iou": float(iou(prediction[name], targets[name]).mean()) for name in names}
    predicted = torch.cat([prediction[name] for name in names], dim=1).flatten(1)
    truth = torch.cat([targets[name] for name in names], dim=1).flatten(1)
    distances = torch.cdist(predicted, truth, p=1) / truth.shape[1]
    metrics["target_retrieval_accuracy"] = float((distances.argmin(1) == torch.arange(len(truth), device=truth.device)).float().mean())
    requested = truth[1:] - truth[:1]
    response = predicted[1:] - predicted[:1]
    metrics["counterfactual_response_ratio"] = float((response * requested).sum(1).div(requested.square().sum(1).clamp_min(1e-6)).mean())
    panels = []
    for index in range(len(truth)):
        row = []
        for name in names:
            gt = np.uint8(targets[name][index, 0].cpu().numpy() * 255)
            pred = np.uint8(prediction[name][index, 0].cpu().numpy().clip(0, 1) * 255)
            row.extend([cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR), cv2.cvtColor(pred, cv2.COLOR_GRAY2BGR)])
        panel = np.concatenate(row, axis=1)
        cv2.putText(panel, f"GT/pred: lip | motion | edit  frame={index}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (0,255,255), 1, cv2.LINE_AA)
        panels.append(panel)
    cv2.imwrite(str(output / f"preview_step_{step:06d}.jpg"), np.concatenate(panels, axis=0))
    model.train()
    return {"step": step, **metrics}


def main() -> None:
    args = parse_args(); torch.manual_seed(args.seed); np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Mixed50RendererDataset(args.index, args.split, "train", 5, args.seed, "tracked_transition_v4", 14, .05, 3, args.cache)
    samples, metadata = select_samples(dataset, args.clip_id, args.cache, args.targets)
    batch = stack(samples, device)
    config = LowerFaceStructureV4Config(256, 320, args.base_channels)
    model = LowerFaceStructureV4(config).to(device)
    if args.initialize:
        payload = torch.load(args.initialize, map_location="cpu", weights_only=False)
        if payload.get("architecture") != model.architecture_version:
            raise ValueError(f"Incompatible initialization: {payload.get('architecture')}")
        model.load_state_dict(payload["model"])
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = [evaluate(model, batch, args.output_dir, 0)]
    best = -1.0
    for step in trange(1, args.steps + 1, desc="v4a_structure"):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            prediction = model(target_points_px=batch["target_points_px"], geometry81=batch["geometry81"], target_geometry_xyz=batch["target_geometry_xyz"], projection19=batch["projection19"], pose6=batch["pose6"])
            loss, _ = lower_face_structure_v4_loss(prediction, batch)
        scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5); scaler.step(optimizer); scaler.update()
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, batch, args.output_dir, step); history.append(metrics)
            score = metrics["lip_oral_iou"] * 2 + metrics["motion_iou"] + metrics["edit_iou"] + metrics["target_retrieval_accuracy"] + min(metrics["counterfactual_response_ratio"], 1)
            state = {"architecture": model.architecture_version, "config": asdict(config), "step": step, "model": model.state_dict(), "metrics": metrics, "metadata": metadata}
            torch.save(state, args.output_dir / "checkpoint_last.pth")
            if score > best: best = score; torch.save(state, args.output_dir / "checkpoint_best.pth")
            (args.output_dir / "history.json").write_text(json.dumps(history, indent=2)+"\n")
            print(f"\nstep={step} {json.dumps(metrics)}", flush=True)
    summary = {"stage":"v4a_structure_overfit", "metadata":metadata, "initial":history[0], "final":history[-1], "parameters":sum(p.numel() for p in model.parameters())}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
