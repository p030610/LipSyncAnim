from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import trange


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    GeometryAuthorityLossConfig,
    LowerFaceGeneratorV2Config,
    LowerFaceGeneratorV3,
    LowerFaceGeneratorV3Config,
    LowerFaceGeometryProbeV2,
    LowerFaceLossV2Config,
    Mixed50RendererDataset,
    geometry_authority_loss,
    initialize_v3_from_v2_checkpoint,
    lower_face_generator_v2_loss,
)


MODEL_KEYS = (
    "source_rgb", "source_masked", "references_rgb", "source_points_px",
    "target_points_px", "source_geometry_xyz", "target_geometry_xyz",
    "reference_geometry_xyz", "geometry81", "reference_geometry81",
    "projection19", "pose6", "edit_mask", "inpaint_core_mask", "motion_mask",
    "ring_mask", "nose_exclusion_mask", "alpha_core_mask", "upper_overlap_mask",
    "upper_alpha_target_mask", "lip_oral_mask",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V3B fixed-context articulation overfit.")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/training/checkpoint_best.pth",
    )
    parser.add_argument(
        "--probe", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth",
    )
    parser.add_argument(
        "--index", type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
    )
    parser.add_argument(
        "--split", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/split.json",
    )
    parser.add_argument(
        "--transition-cache-dir", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v3b_overfit",
    )
    parser.add_argument("--clip-id", default="")
    parser.add_argument("--targets", type=int, default=8)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--geometry-weight", type=float, default=0.0)
    parser.add_argument("--authority-weight", type=float, default=0.0)
    parser.add_argument("--geometry-mix-weight", type=float, default=0.10)
    parser.add_argument("--residual-flow-weight", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument("--structure-channels", type=int, default=192)
    parser.add_argument("--appearance-channels", type=int, default=192)
    parser.add_argument("--blocks", type=int, default=6)
    return parser.parse_args()


def load_probe(path: Path, device: torch.device) -> LowerFaceGeometryProbeV2:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = LowerFaceGeometryProbeV2(int(payload.get("base_channels", 24)))
    model.load_state_dict(payload["model"])
    return model.eval().requires_grad_(False).to(device)


def cache_frames(root: Path, row: dict) -> list[int]:
    directory = root / str(row["domain"]) / f"{row['clip_id']}_o14_c0.0500_d3"
    return sorted(
        int(path.stem[1:]) for path in directory.glob("f*.npz") if path.stem[1:].isdigit()
    )


def choose_clip(dataset: Mixed50RendererDataset, root: Path, requested: str, minimum: int) -> int:
    best = None
    for selected_clip, base_clip in enumerate(dataset.local_clips):
        row = dataset.base.clips[base_clip].row
        if requested and row["clip_id"] != requested:
            continue
        count = len(cache_frames(root, row))
        if count >= minimum and (best is None or count > best[0]):
            best = (count, selected_clip)
    if best is None:
        raise ValueError(f"No cached training clip satisfies clip_id={requested!r}, frames>={minimum}")
    return best[1]


def farthest_geometry_frames(samples: list[dict], count: int) -> list[int]:
    features = torch.stack([sample["geometry81"] for sample in samples]).float()
    features = (features - features.mean(0)) / features.std(0).clamp_min(1e-3)
    center = torch.linalg.vector_norm(features, dim=1).argmin().item()
    selected = [center]
    distances = torch.cdist(features, features[[center]]).squeeze(1)
    while len(selected) < min(count, len(samples)):
        index = int(distances.argmax())
        selected.append(index)
        distances = torch.minimum(
            distances, torch.cdist(features, features[[index]]).squeeze(1)
        )
        distances[selected] = -1
    return selected


def register_fixed_source(fixed: dict, target: dict) -> tuple[torch.Tensor, torch.Tensor, float]:
    source_anchors = fixed["stability_points_px"].float().numpy()
    target_anchors = target["stability_points_px"].float().numpy()
    affine, _ = cv2.estimateAffinePartial2D(
        source_anchors,
        target_anchors,
        method=cv2.LMEDS,
    )
    if affine is None:
        affine = np.eye(2, 3, dtype=np.float32)
    affine = np.asarray(affine, dtype=np.float32)
    image = np.uint8(
        fixed["source_rgb"].numpy().transpose(1, 2, 0).clip(0, 1) * 255 + 0.5
    )
    height, width = image.shape[:2]
    registered = cv2.warpAffine(
        image,
        affine,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    registered = torch.from_numpy(registered.astype(np.float32).transpose(2, 0, 1) / 255.0)
    source_points = fixed["source_points_px"].float()
    matrix = torch.from_numpy(affine[:, :2])
    translation = torch.from_numpy(affine[:, 2])
    registered_points = source_points @ matrix.T + translation
    projected_anchors = torch.from_numpy(source_anchors) @ matrix.T + translation
    residual = float(
        (projected_anchors - torch.from_numpy(target_anchors))
        .square().sum(dim=-1).mean().sqrt()
    )
    return registered, registered_points, residual


def fixed_context_samples(
    dataset: Mixed50RendererDataset,
    selected_clip: int,
    root: Path,
    target_count: int,
) -> tuple[list[dict], dict]:
    row = dataset.base.clips[dataset.local_clips[selected_clip]].row
    frames = cache_frames(root, row)
    if len(frames) > 32:
        center = len(frames) // 2
        start = max(0, min(center - 16, len(frames) - 32))
        frames = frames[start:start + 32]
    candidates = [dataset.base[dataset._base_index(selected_clip, frame)] for frame in frames]
    stability = torch.stack([sample["stability_points_px"] for sample in candidates]).float()
    stability_center = stability.median(dim=0).values
    fixed_index = int(
        (stability - stability_center).square().sum(dim=(-1, -2)).sqrt().argmin()
    )
    stability_rmse = (
        (stability - stability[fixed_index]).square().sum(dim=-1).mean(dim=-1).sqrt()
    )
    pool_count = min(max(target_count * 3, target_count), len(candidates))
    aligned_pool = stability_rmse.argsort()[:pool_count].tolist()
    pool = [candidates[index] for index in aligned_pool]
    selected = farthest_geometry_frames(pool, target_count)
    targets = [pool[index] for index in selected]
    fixed = candidates[fixed_index]
    fixed_keys = (
        "references_rgb", "reference_geometry_xyz", "reference_geometry81",
        "reference_points_px", "reference_clip_indices", "reference_frame_indices",
    )
    registration_residuals = []
    for target in targets:
        registered_rgb, registered_points, residual = register_fixed_source(fixed, target)
        registration_residuals.append(residual)
        target["source_rgb"] = registered_rgb
        target["source_masked"] = registered_rgb * (1.0 - target["edit_mask"])
        target["source_points_px"] = registered_points
        target["source_geometry_xyz"] = fixed["source_geometry_xyz"]
        for key in fixed_keys:
            target[key] = fixed[key]
    metadata = {
        "domain": row["domain"], "identity": row["identity"], "clip_id": row["clip_id"],
        "source_frame": int(fixed["frame_index"]),
        "target_frames": [int(target["frame_index"]) for target in targets],
        "maximum_target_pose_distance": float(
            max(torch.linalg.vector_norm(target["pose6"] - fixed["pose6"]) for target in targets)
        ),
        "maximum_stability_anchor_rmse_px": float(
            max(
                (target["stability_points_px"] - fixed["stability_points_px"])
                .square().sum(dim=-1).mean().sqrt()
                for target in targets
            )
        ),
        "maximum_registered_anchor_rmse_px": max(registration_residuals),
    }
    return targets, metadata


def stack(samples: list[dict], device: torch.device) -> dict:
    keys = {key for sample in samples for key, value in sample.items() if torch.is_tensor(value)}
    return {
        key: torch.stack([sample[key] for sample in samples]).to(device, non_blocking=True)
        for key in keys
    }


def probe_points(probe: LowerFaceGeometryProbeV2, output: torch.Tensor) -> torch.Tensor:
    result = probe(output)["points_normalized"]
    return result * output.new_tensor([output.shape[-1] - 1, output.shape[-2] - 1])


def direct_geometry_loss(points: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(points / 32.0, target / 32.0, beta=0.05)


def bgr(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + 0.5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@torch.no_grad()
def evaluate(model, probe, targets: list[dict], device: torch.device, output: Path, step: int) -> dict:
    model.eval()
    batch = stack(targets, device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        prediction = model(**{key: batch[key] for key in MODEL_KEYS})
        points = probe_points(probe, prediction["output"])
    target_points = batch["target_points_px"].float()
    source_points = batch["source_points_px"].float()
    errors = (points.float() - target_points).square().sum(-1).sqrt().mean(-1)
    source_errors = (points.float() - source_points).square().sum(-1).sqrt().mean(-1)
    requested = target_points[1:] - target_points[:1]
    rendered = points.float()[1:] - points.float()[:1]
    response = (rendered * requested).sum((-1, -2)) / requested.square().sum((-1, -2)).clamp_min(1e-6)
    correct = torch.cdist(points.float().flatten(1), target_points.flatten(1))
    accuracy = (correct.argmin(1) == torch.arange(len(targets), device=device)).float().mean()
    mse = (
        ((prediction["output"] - batch["target_rgb"]).square() * batch["edit_mask"]).sum((1, 2, 3))
        / (batch["edit_mask"].sum((1, 2, 3)) * 3).clamp_min(1)
    )
    report = {
        "step": step,
        "geometry_error_px": float(errors.mean()),
        "source_copy_error_px": float(source_errors.mean()),
        "target_retrieval_accuracy": float(accuracy),
        "requested_response_ratio": float(response.mean()),
        "edit_psnr": float((-10 * torch.log10(mse.clamp_min(1e-12))).mean()),
    }
    rows = []
    for index in range(len(targets)):
        row = np.concatenate(
            [bgr(batch["source_rgb"][index]), bgr(batch["target_rgb"][index]), bgr(prediction["output"][index])],
            axis=1,
        )
        cv2.putText(row, f"source | GT | generated  frame={targets[index]['frame_index']}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    cv2.imwrite(str(output / f"preview_step_{step:06d}.jpg"), np.concatenate(rows, axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    model.train()
    model.frame_renderer.eval()
    return report


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    frame_config = LowerFaceGeneratorV2Config(**checkpoint["config"])
    dataset = Mixed50RendererDataset(
        args.index, args.split, "train", frame_config.reference_count, args.seed,
        "tracked_transition_v4", 14, 0.05, 3, args.transition_cache_dir,
    )
    selected_clip = choose_clip(dataset, args.transition_cache_dir, args.clip_id, args.targets)
    targets, metadata = fixed_context_samples(
        dataset, selected_clip, args.transition_cache_dir, args.targets
    )
    config = LowerFaceGeneratorV3Config(
        frame=frame_config,
        structure_channels=args.structure_channels,
        structure_blocks=args.blocks,
        appearance_channels=args.appearance_channels,
        appearance_blocks=args.blocks,
    )
    model = LowerFaceGeneratorV3(config).to(device)
    initialize_v3_from_v2_checkpoint(model, args.checkpoint)
    model.frame_renderer.eval().requires_grad_(False)
    probe = load_probe(args.probe, device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(trainable, lr=args.learning_rate, betas=(0.9, 0.99), weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    base_config = LowerFaceLossV2Config(
        boundary_color_weight=0.5, boundary_gradient_weight=0.2,
        ring_alpha_weight=0.15, ring_alpha_smooth_weight=0.05,
        upper_boundary_color_weight=0.5, upper_boundary_gradient_weight=0.2,
        upper_alpha_weight=0.5, upper_paired_color_weight=0.5,
        boundary_correction_regularization_weight=0.01,
    )
    authority_config = GeometryAuthorityLossConfig()
    history = [evaluate(model, probe, targets, device, args.output_dir, 0)]
    best_score = -math.inf
    progress = trange(1, args.steps + 1, desc="v3b_fixed_context")
    for step in progress:
        a = (step - 1) % len(targets)
        b = (a + 1 + (step // len(targets)) % (len(targets) - 1)) % len(targets)
        batch = stack([targets[a], targets[b]], device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            prediction = model(**{key: batch[key] for key in MODEL_KEYS})
            reconstruction, _ = lower_face_generator_v2_loss(prediction, batch, base_config)
            points = probe_points(probe, prediction["output"])
            geometry = direct_geometry_loss(points, batch["target_points_px"])
            authority, authority_metrics = geometry_authority_loss(
                points[:1].float(), points[1:2].float(),
                batch["target_points_px"][:1].float(), batch["target_points_px"][1:2].float(),
                batch["source_points_px"][1:2].float(), authority_config,
            )
            mix_target = torch.maximum(
                prediction["lip_heat"],
                torch.maximum(0.35 * prediction["jaw_heat"], 0.25 * prediction["flesh_heat"]),
            ).clamp(0.0, 1.0)
            mix_target = mix_target * batch["inpaint_core_mask"] * (1.0 - batch["nose_exclusion_mask"])
            mix_error = (prediction["geometry_mix"] - mix_target).abs()
            mix_loss = (mix_error * batch["edit_mask"]).sum() / batch["edit_mask"].sum().clamp_min(1)
            residual_flow = prediction["structure_residual_flow"].abs().mean()
            loss = (
                reconstruction
                + args.geometry_weight * geometry
                + args.authority_weight * authority
                + args.geometry_mix_weight * mix_loss
                + args.residual_flow_weight * residual_flow
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 5.0)
        scaler.step(optimizer)
        scaler.update()
        progress.set_postfix(
            loss=f"{float(loss.detach()):.3f}",
            response=f"{float(authority_metrics['requested_response_ratio']):.2f}",
        )
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, probe, targets, device, args.output_dir, step)
            history.append(metrics)
            score = metrics["target_retrieval_accuracy"] + min(metrics["requested_response_ratio"], 1.0) - 0.05 * metrics["geometry_error_px"]
            state = {
                "architecture": model.architecture_version,
                "config": asdict(config),
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "metrics": metrics,
                "metadata": metadata,
            }
            torch.save(state, args.output_dir / "checkpoint_last.pth")
            if score > best_score:
                best_score = score
                torch.save(state, args.output_dir / "checkpoint_best.pth")
            (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
            print(f"\nstep={step} metrics={json.dumps(metrics)}", flush=True)
    summary = {
        "stage": "v3b_fixed_context_overfit", "metadata": metadata,
        "initial": history[0], "final": history[-1], "best_score": best_score,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
