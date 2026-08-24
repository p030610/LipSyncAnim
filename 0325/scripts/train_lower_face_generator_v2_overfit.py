from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceCompletionDatasetV2,
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
    lower_face_generator_v2_loss,
)


MODEL_KEYS = (
    "source_rgb",
    "source_masked",
    "references_rgb",
    "source_points_px",
    "target_points_px",
    "source_geometry_xyz",
    "target_geometry_xyz",
    "reference_geometry_xyz",
    "geometry81",
    "reference_geometry81",
    "projection19",
    "pose6",
    "edit_mask",
    "inpaint_core_mask",
    "motion_mask",
    "ring_mask",
    "nose_exclusion_mask",
)
LOSS_KEYS = ("target_rgb", "lip_oral_mask")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overfit Lower-Face Generator V2 on one identity.")
    parser.add_argument(
        "--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz")
    )
    parser.add_argument("--clip-id", default="AdamKinzinger0_0")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument("--preview-every", type=int, default=100)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "0325" / "runs" / "lower_face_generator_v2_overfit",
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--no-condition-shuffle",
        action="store_true",
        help="Disable independent same-identity source/reference conditioning shuffle.",
    )
    return parser.parse_args()


def _find_clip(dataset: LowerFaceCompletionDatasetV2, clip_id: str) -> int:
    matches = [index for index, clip in enumerate(dataset.clips) if clip.row["clip_id"] == clip_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one train clip {clip_id!r}, found {len(matches)}")
    return matches[0]


def _frame_indices(dataset: LowerFaceCompletionDatasetV2, local_clip: int, count: int) -> list[int]:
    clip = dataset.clips[local_clip]
    section = dataset.index.reference_slice(clip.identity_index)
    candidate_clips = dataset.index.arrays["reference_clip_indices"][section]
    candidate_frames = dataset.index.arrays["reference_frame_indices"][section]
    values = candidate_frames[candidate_clips == clip.global_index].tolist()
    if len(values) < count:
        values.extend(
            np.linspace(0, int(clip.row["frame_count"]) - 1, count).round().astype(int).tolist()
        )
    result = []
    for value in values:
        if int(value) not in result:
            result.append(int(value))
        if len(result) == count:
            break
    return sorted(result)


def _stack(samples: list[dict], keys: tuple[str, ...]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([sample[key] for sample in samples]) for key in keys}


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _bgr(value: torch.Tensor) -> np.ndarray:
    image = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(image * 255.0 + 0.5), cv2.COLOR_RGB2BGR)


def _gray(value: torch.Tensor) -> np.ndarray:
    image = np.uint8(value.detach().float().cpu().squeeze().clamp(0, 1).numpy() * 255.0 + 0.5)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def _label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 24), (16, 16, 16), -1)
    cv2.putText(result, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
    return result


@torch.no_grad()
def evaluate_and_render(
    model: LowerFaceGeneratorV2,
    batch_cpu: dict[str, torch.Tensor],
    device: torch.device,
    path: Path,
    step: int,
) -> dict[str, float]:
    model.eval()
    batch = _to_device(batch_cpu, device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        prediction = model(**{key: batch[key] for key in MODEL_KEYS})
    edit = batch["edit_mask"]
    squared = ((prediction["output"] - batch["target_rgb"]) ** 2 * edit).sum()
    denominator = (edit.sum() * 3.0).clamp_min(1.0)
    mse = float((squared / denominator).float())
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    exterior = float(((prediction["output"] - batch["source_rgb"]).abs() * (1 - edit)).max())
    rows = []
    for index in range(len(batch["target_rgb"])):
        error = (prediction["output"][index] - batch["target_rgb"][index]).abs().mean(0, keepdim=True)
        rows.append(
            np.concatenate(
                [
                    _label(_bgr(batch["source_rgb"][index]), "source"),
                    _label(_bgr(batch["source_masked"][index]), "masked"),
                    _label(_bgr(batch["target_rgb"][index]), "GT"),
                    _label(_bgr(prediction["warped_reference"][index]), "warped ref"),
                    _label(_bgr(prediction["synthesized"][index]), "synthesized"),
                    _label(_gray(prediction["alpha"][index]), "alpha"),
                    _label(_bgr(prediction["output"][index]), f"output s{step}"),
                    _label(_gray((error * 4.0).clamp(0, 1)), "error x4"),
                ],
                axis=1,
            )
        )
    cv2.imwrite(str(path), np.concatenate(rows, axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    model.train()
    return {
        "edit_psnr": psnr,
        "edit_mse": mse,
        "exterior_max_abs": exterior,
        "source_flow_mean_abs": float(prediction["source_flow"].abs().mean()),
        "reference_flow_mean_abs": float(prediction["reference_flow"].abs().mean()),
        "reference_weight_entropy": float(
            -(prediction["reference_weights"] * prediction["reference_weights"].clamp_min(1e-8).log()).sum(1).mean()
        ),
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = LowerFaceCompletionDatasetV2(args.index, split="train", metadata_cache_size=8)
    local_clip = _find_clip(dataset, args.clip_id)
    frames = _frame_indices(dataset, local_clip, args.frames)
    start = 0 if local_clip == 0 else int(dataset.ends[local_clip - 1])
    samples = [dataset[start + frame] for frame in frames]
    cached = _stack(samples, MODEL_KEYS + LOSS_KEYS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = LowerFaceGeneratorV2Config(base_channels=args.base_channels)
    model = LowerFaceGeneratorV2(config).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.99), weight_decay=1e-4)
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    best_psnr = -float("inf")
    start_step = 0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("architecture") != model.architecture_version:
            raise ValueError(f"Incompatible checkpoint architecture: {checkpoint.get('architecture')}")
        if checkpoint.get("config") != config.__dict__:
            raise ValueError("Resume checkpoint model configuration differs")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_step = int(checkpoint["step"])
        best_psnr = float(checkpoint.get("metrics", {}).get("edit_psnr", -float("inf")))
        history_path = args.output_dir / "history.json"
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
    parameter_count = sum(value.numel() for value in model.parameters())
    print(
        f"device={device} clip={args.clip_id} frames={frames} parameters={parameter_count:,} "
        f"steps={start_step}->{args.steps} batch={args.batch_size} amp={amp}",
        flush=True,
    )
    initial = evaluate_and_render(
        model,
        cached,
        device,
        args.output_dir / f"preview_step_{start_step:06d}.jpg",
        start_step,
    )
    if not history:
        history.append({"step": start_step, **initial})

    progress = tqdm(range(start_step + 1, args.steps + 1), desc="lower_face_v2_overfit", unit="step")
    for step in progress:
        indices = torch.randint(0, len(frames), (args.batch_size,))
        batch_cpu = {key: value.index_select(0, indices) for key, value in cached.items()}
        if not args.no_condition_shuffle:
            condition_indices = torch.randint(0, len(frames), (args.batch_size,))
            for key in (
                "source_rgb",
                "source_masked",
                "source_points_px",
                "source_geometry_xyz",
                "references_rgb",
                "reference_geometry_xyz",
                "reference_geometry81",
            ):
                batch_cpu[key] = cached[key].index_select(0, condition_indices)
        batch = _to_device(batch_cpu, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            prediction = model(**{key: batch[key] for key in MODEL_KEYS})
            loss, metrics = lower_face_generator_v2_loss(prediction, batch)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        progress.set_postfix(loss=f"{float(metrics['total']):.4f}", rgb=f"{float(metrics['rgb']):.4f}")

        if step % args.preview_every == 0 or step == args.steps:
            evaluation = evaluate_and_render(
                model, cached, device, args.output_dir / f"preview_step_{step:06d}.jpg", step
            )
            row = {"step": step, **{key: float(value) for key, value in metrics.items()}, **evaluation}
            history.append(row)
            checkpoint = {
                "architecture": model.architecture_version,
                "config": config.__dict__,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step,
                "clip_id": args.clip_id,
                "frames": frames,
                "metrics": evaluation,
            }
            torch.save(checkpoint, args.output_dir / "checkpoint_last.pth")
            if evaluation["edit_psnr"] > best_psnr:
                best_psnr = evaluation["edit_psnr"]
                torch.save(checkpoint, args.output_dir / "checkpoint_best.pth")
            (args.output_dir / "history.json").write_text(
                json.dumps(history, indent=2) + "\n", encoding="utf-8"
            )
    summary = {
        "stage": "lower_face_generator_v2_one_identity_overfit",
        "clip_id": args.clip_id,
        "frames": frames,
        "parameters": parameter_count,
        "steps": args.steps,
        "resumed_from_step": start_step,
        "device": str(device),
        "condition_shuffle": not args.no_condition_shuffle,
        "initial": initial,
        "final": history[-1],
        "best_edit_psnr": best_psnr,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
