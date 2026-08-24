from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator.geometry import LOWER_FACE_POINT_COUNT  # noqa: E402
from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceGeneratorV2Config,
    LowerFaceGeneratorV3,
    LowerFaceGeneratorV3Config,
    initialize_v3_from_v2_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile lower-face V3 at production resolution.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/training/checkpoint_best.pth",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v3a_authority/profile.json",
    )
    parser.add_argument("--structure-channels", type=int, default=192)
    parser.add_argument("--appearance-channels", type=int, default=192)
    parser.add_argument("--blocks", type=int, default=6)
    return parser.parse_args()


def synthetic_batch(config: LowerFaceGeneratorV2Config, device: torch.device) -> dict:
    batch, references = 1, config.reference_count
    height, width = config.image_height, config.image_width
    source = torch.rand(batch, 3, height, width, device=device)
    edit = torch.zeros(batch, 1, height, width, device=device)
    edit[..., 60:245, 25:295] = 1
    core = torch.zeros_like(edit)
    core[..., 80:235, 40:280] = 1
    lip = torch.zeros_like(edit)
    lip[..., 120:180, 100:220] = 1
    ring = (edit - core).clamp_min(0)
    motion = (core - lip).clamp_min(0)
    nose = torch.zeros_like(edit)
    nose[..., 55:115, 120:200] = 1
    points = torch.zeros(batch, LOWER_FACE_POINT_COUNT, 2, device=device)
    points[..., 0] = torch.linspace(70, 250, LOWER_FACE_POINT_COUNT, device=device)
    points[..., 1] = torch.linspace(100, 220, LOWER_FACE_POINT_COUNT, device=device)
    return {
        "source_rgb": source,
        "source_masked": source * (1 - edit),
        "references_rgb": torch.rand(batch, references, 3, height, width, device=device),
        "source_points_px": points,
        "target_points_px": points + points.new_tensor([2.0, 3.0]),
        "source_geometry_xyz": torch.randn(batch, LOWER_FACE_POINT_COUNT, 3, device=device) * 0.1,
        "target_geometry_xyz": torch.randn(batch, LOWER_FACE_POINT_COUNT, 3, device=device) * 0.1,
        "reference_geometry_xyz": torch.randn(batch, references, LOWER_FACE_POINT_COUNT, 3, device=device) * 0.1,
        "geometry81": torch.randn(batch, 81, device=device) * 0.1,
        "reference_geometry81": torch.randn(batch, references, 81, device=device) * 0.1,
        "projection19": torch.randn(batch, 19, device=device) * 0.1,
        "pose6": torch.randn(batch, 6, device=device) * 0.1,
        "edit_mask": edit,
        "inpaint_core_mask": core,
        "motion_mask": motion,
        "ring_mask": ring,
        "nose_exclusion_mask": nose,
        "alpha_core_mask": core,
        "lip_oral_mask": lip,
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("V3 production profile requires CUDA")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    frame = LowerFaceGeneratorV2Config(**checkpoint["config"])
    config = LowerFaceGeneratorV3Config(
        frame=frame,
        structure_channels=args.structure_channels,
        structure_blocks=args.blocks,
        appearance_channels=args.appearance_channels,
        appearance_blocks=args.blocks,
    )
    device = torch.device("cuda")
    model = LowerFaceGeneratorV3(config).to(device)
    initialize_v3_from_v2_checkpoint(model, args.checkpoint)
    batch = synthetic_batch(frame, device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.float16):
        prediction = model(**batch)
        loss = (prediction["output"] - torch.rand_like(prediction["output"])).abs().mean()
    loss.backward()
    torch.cuda.synchronize()
    components = {
        "m8_frame_renderer": sum(parameter.numel() for parameter in model.frame_renderer.parameters()),
        "structure_refinement": sum(parameter.numel() for parameter in model.structure.parameters()),
        "appearance_refinement": sum(parameter.numel() for parameter in model.appearance.parameters()),
    }
    report = {
        "architecture": model.architecture_version,
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "gpu": torch.cuda.get_device_name(),
        "parameters": sum(components.values()),
        "components": components,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "forward_backward_seconds": time.perf_counter() - start,
        "exact_initialization_max_abs": float(
            (prediction["output"] - prediction["base_output"]).detach().abs().max()
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
