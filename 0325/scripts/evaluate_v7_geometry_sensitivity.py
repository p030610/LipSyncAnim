from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pose_aware_roi_generator.dataset import PoseAwareRoiDataset
from pose_aware_roi_generator.model_v7_geometry_driven import GeometryDrivenDINetGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure whether V7 RGB responds to geometry81.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--roi-root", required=True)
    parser.add_argument("--geometry-root", required=True)
    parser.add_argument("--pose-root", required=True)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--split-name", default="val")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-json", default="")
    return parser.parse_args()


def repeat_first(value: torch.Tensor) -> torch.Tensor:
    return value[:1].expand(value.shape[0], *value.shape[1:]).contiguous()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = payload.get("config", {})
    image_size = int(cfg.get("image_size", 192))
    dataset = PoseAwareRoiDataset(
        roi_root=args.roi_root,
        geometry_root=args.geometry_root,
        pose_root=args.pose_root,
        split_path=args.split_path,
        split_name=args.split_name,
        image_size=image_size,
        max_samples=args.samples,
        include_color_lip_masks=False,
        include_geometry_lip_masks=False,
        include_reference_geometry=True,
    )
    batch = next(iter(DataLoader(dataset, batch_size=min(args.batch_size, len(dataset)), shuffle=False)))
    tensors = {
        key: batch[key].to(device)
        for key in ("target", "reference", "geometry", "pose", "reference_geometry", "reference_pose")
    }
    model = GeometryDrivenDINetGenerator(
        image_size=image_size,
        base_channels=int(cfg.get("base_channels", 48)),
        hole_width_ratio=float(cfg.get("hole_width_ratio", 0.72)),
        hole_height_ratio=float(cfg.get("hole_height_ratio", 0.66)),
        hole_center_y_ratio=float(cfg.get("hole_center_y_ratio", 0.52)),
        feather_radius=int(cfg.get("feather_radius", 5)),
        geometry_sigma=float(cfg.get("geometry_sigma", 2.4)),
        geometry_scale=float(cfg.get("geometry_scale", 0.92)),
        spatial_gain_init=float(cfg.get("spatial_gain_init", 0.15)),
        warp_sigma=float(cfg.get("warp_sigma", 14.0)),
        refiner_channels=int(cfg.get("refiner_channels", 32)),
        refiner_residual_scale=float(cfg.get("refiner_residual_scale", 0.25)),
        minimum_warp_mix=float(cfg.get("minimum_warp_mix", 0.25)),
        strict_semantic_layers=bool(cfg.get("strict_semantic_layers", False)),
        direct_inner_layer=bool(cfg.get("direct_inner_layer", False)),
        warp_mode=str(cfg.get("warp_mode", "dense")),
        tps_regularization=float(cfg.get("tps_regularization", 1e-4)),
        isolate_lip_appearance=bool(cfg.get("isolate_lip_appearance", False)),
    ).to(device).eval()
    model.load_state_dict(payload["model"], strict=True)

    source = tensors["target"]
    reference = tensors["reference"]
    geometry = tensors["geometry"]
    pose = tensors["pose"]
    reference_geometry = tensors["reference_geometry"]
    reference_pose = tensors["reference_pose"]
    mean_geometry = geometry.mean(dim=0, keepdim=True).expand_as(geometry)
    rolled_geometry = torch.roll(geometry, shifts=1, dims=0)

    def render(src, ref, geo, p, ref_geo, ref_pose):
        return model(src, ref, geo, p, ref_geo, ref_pose)["rgb"].float()

    with torch.inference_mode():
        actual = render(source, reference, geometry, pose, reference_geometry, reference_pose)
        constant = render(source, reference, mean_geometry, pose, reference_geometry, reference_pose)
        rolled = render(source, reference, rolled_geometry, pose, reference_geometry, reference_pose)
        geometry_only = render(
            repeat_first(source), repeat_first(reference), geometry, repeat_first(pose),
            repeat_first(reference_geometry), repeat_first(reference_pose),
        )
        source_only = render(
            source, repeat_first(reference), repeat_first(geometry), repeat_first(pose),
            repeat_first(reference_geometry), repeat_first(reference_pose),
        )

    geometry_std = float(geometry_only.std(dim=0).mean())
    source_std = float(source_only.std(dim=0).mean())
    metrics = {
        "checkpoint": str(Path(args.checkpoint)),
        "samples": int(source.shape[0]),
        "actual_vs_mean_geometry_mae": float((actual - constant).abs().mean()),
        "actual_vs_rolled_geometry_mae": float((actual - rolled).abs().mean()),
        "geometry_only_temporal_std": geometry_std,
        "source_only_temporal_std": source_std,
        "source_to_geometry_std_ratio": source_std / max(geometry_std, 1e-12),
        "warp_mix": float(
            model.refiner.minimum_warp_mix
            + (1.0 - model.refiner.minimum_warp_mix)
            * torch.sigmoid(model.refiner.warp_mix_logit.detach())
        ),
    }
    text = json.dumps(metrics, indent=2)
    print(text)
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
