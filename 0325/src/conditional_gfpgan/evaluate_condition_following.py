from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from pose_aware_roi_generator.model_v7_geometry_driven import GeometryImageProbe

from .dataset import ConditionalGFPGANDataset
from .model import ConditionalGFPGANEnhancer
from .model_v2 import ConditionalGFPGANEnhancerV2
from .train import crop_rois


def masked_l1(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    expanded = mask.expand_as(a)
    return float(((a - b).abs() * expanded).sum() / expanded.sum().clamp_min(1.0))


def tensor_bgr(tensor: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(
        np.clip(tensor.detach().cpu().permute(1, 2, 0).numpy(), 0, 1) * 255 + 0.5
    )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def labeled(image: np.ndarray, text: str) -> np.ndarray:
    output = image.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 38), (12, 12, 12), -1)
    cv2.putText(
        output,
        text,
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return output


def support_crop_box(support: torch.Tensor, margin: int = 36) -> tuple[int, int, int, int]:
    mask = support.detach().cpu().numpy()[0, 0] > 0.05
    ys, xs = np.where(mask)
    height, width = mask.shape
    if not len(xs):
        return 0, 0, width, height
    x0 = max(int(xs.min()) - margin, 0)
    y0 = max(int(ys.min()) - margin, 0)
    x1 = min(int(xs.max()) + margin + 1, width)
    y1 = min(int(ys.max()) + margin + 1, height)
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    x0, y0 = max(cx - side // 2, 0), max(cy - side // 2, 0)
    x1, y1 = min(x0 + side, width), min(y0 + side, height)
    x0, y0 = max(x1 - side, 0), max(y1 - side, 0)
    return x0, y0, x1, y1


def geometry_scaled(geometry: torch.Tensor, x_scale: float, y_scale: float) -> torch.Tensor:
    output = geometry.clone()
    points = output[:, :80].reshape(-1, 40, 2).clone()
    center = points.mean(dim=1, keepdim=True)
    points[..., 0] = center[..., 0] + (points[..., 0] - center[..., 0]) * x_scale
    points[..., 1] = center[..., 1] + (points[..., 1] - center[..., 1]) * y_scale
    output[:, :80] = points.flatten(1)
    return output


def load_probe(path: Path, device: torch.device) -> GeometryImageProbe:
    payload = torch.load(path, map_location=device, weights_only=False)
    channels = int(payload.get("config", {}).get("base_channels", 24))
    probe = GeometryImageProbe(channels).to(device).eval()
    probe.load_state_dict(payload["model"], strict=True)
    for parameter in probe.parameters():
        parameter.requires_grad_(False)
    return probe


def main() -> None:
    parser = argparse.ArgumentParser(description="Counterfactual condition-following audit")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--geometry-probe", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--shuffle-index", type=int, default=1)
    parser.add_argument("--vendor-root", default="0325/vendor/videoretalking/GFPGAN")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_class = (
        ConditionalGFPGANEnhancerV2
        if payload.get("stage") == ConditionalGFPGANEnhancerV2.architecture_version
        else ConditionalGFPGANEnhancer
    )
    model = model_class(
        payload.get("config", {}).get("vendor_root", args.vendor_root)
    ).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    probe = load_probe(args.geometry_probe, device)
    dataset = ConditionalGFPGANDataset(args.manifest)
    sample = dataset[args.sample_index]
    shuffled = dataset[args.shuffle_index]
    tensor_keys = (
        "raw_face",
        "raw_alpha",
        "geometry81",
        "pose6",
        "projection63",
        "roi_box",
        "audio_window",
    )
    base = {key: sample[key][None].to(device) for key in tensor_keys}
    variants: dict[str, dict[str, torch.Tensor]] = {
        "correct": dict(base),
        "geometry_closed": dict(base),
        "geometry_open": dict(base),
        "geometry_wide": dict(base),
        "teeth_0": dict(base),
        "teeth_1": dict(base),
        "audio_zero": dict(base),
        "audio_shuffled": dict(base),
    }
    variants["geometry_closed"]["geometry81"] = geometry_scaled(
        base["geometry81"], 1.0, 0.65
    )
    variants["geometry_open"]["geometry81"] = geometry_scaled(
        base["geometry81"], 1.0, 1.35
    )
    variants["geometry_wide"]["geometry81"] = geometry_scaled(
        base["geometry81"], 1.25, 1.0
    )
    variants["teeth_0"]["geometry81"] = base["geometry81"].clone()
    variants["teeth_0"]["geometry81"][:, 80] = 0.0
    variants["teeth_1"]["geometry81"] = base["geometry81"].clone()
    variants["teeth_1"]["geometry81"][:, 80] = 1.0
    variants["audio_zero"]["audio_window"] = torch.zeros_like(base["audio_window"])
    variants["audio_shuffled"]["audio_window"] = shuffled["audio_window"][None].to(device)

    outputs: dict[str, dict[str, torch.Tensor]] = {}
    predicted_geometry: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for name, inputs in variants.items():
            output = model(**inputs)
            outputs[name] = output
            predicted_geometry[name] = probe(
                crop_rois(output["enhanced"], inputs["roi_box"]),
                inputs["pose6"],
            )

    baseline = outputs["correct"]
    baseline_rgb = baseline["enhanced"]
    target = sample["target_face"][None].to(device)
    report: dict[str, object] = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_training_samples": len(
            ConditionalGFPGANDataset(payload["config"]["train_manifest"])
        ),
        "sample": {
            "video_id": sample["video_id"],
            "frame_idx": sample["frame_idx"],
        },
        "baseline": {
            "full_psnr": float(
                -10.0
                * np.log10(
                    max(float((baseline_rgb - target).square().mean()), 1e-12)
                )
            ),
            "mouth_l1_to_gt": masked_l1(
                baseline_rgb, target, baseline["support"]
            ),
        },
        "variants": {},
    }
    for name, output in outputs.items():
        union_support = torch.maximum(baseline["support"], output["support"])
        outside = 1.0 - union_support
        requested = variants[name]["geometry81"]
        predicted = predicted_geometry[name]
        report["variants"][name] = {
            "mouth_pixel_l1_vs_correct": masked_l1(
                output["enhanced"], baseline_rgb, union_support
            ),
            "outside_pixel_l1_vs_correct": masked_l1(
                output["enhanced"], baseline_rgb, outside
            ),
            "probe_coord_mae_to_requested": float(
                (predicted[:, :80] - requested[:, :80]).abs().mean()
            ),
            "probe_teeth": float(predicted[:, 80].mean()),
            "requested_teeth": float(requested[:, 80].mean()),
            "audio_embedding_l1_vs_correct": float(
                (output["audio_embedding"] - baseline["audio_embedding"])
                .abs()
                .mean()
            ),
            "alpha_mean": float(output["alpha"].mean()),
            "alpha_max": float(output["alpha"].max()),
        }

    close_pred = predicted_geometry["geometry_closed"][:, :80]
    open_pred = predicted_geometry["geometry_open"][:, :80]
    close_req = variants["geometry_closed"]["geometry81"][:, :80]
    open_req = variants["geometry_open"]["geometry81"][:, :80]
    requested_delta = open_req - close_req
    predicted_delta = open_pred - close_pred
    report["geometry_response"] = {
        "requested_delta_l1": float(requested_delta.abs().mean()),
        "predicted_delta_l1": float(predicted_delta.abs().mean()),
        "response_ratio": float(
            predicted_delta.abs().mean() / requested_delta.abs().mean().clamp_min(1e-8)
        ),
        "delta_cosine": float(
            torch.nn.functional.cosine_similarity(
                requested_delta.flatten(1), predicted_delta.flatten(1)
            ).mean()
        ),
    }
    report["teeth_response"] = {
        "requested_delta": 1.0,
        "probe_delta": float(
            predicted_geometry["teeth_1"][:, 80].mean()
            - predicted_geometry["teeth_0"][:, 80].mean()
        ),
    }
    report["audio_response"] = {
        "zero_audio_mouth_effect": report["variants"]["audio_zero"]["mouth_pixel_l1_vs_correct"],
        "shuffled_audio_mouth_effect": report["variants"]["audio_shuffled"]["mouth_pixel_l1_vs_correct"],
        "zero_audio_geometry_drift": float(
            (predicted_geometry["audio_zero"][:, :80] - predicted_geometry["correct"][:, :80])
            .abs()
            .mean()
        ),
        "shuffled_audio_geometry_drift": float(
            (
                predicted_geometry["audio_shuffled"][:, :80]
                - predicted_geometry["correct"][:, :80]
            )
            .abs()
            .mean()
        ),
    }

    spatial_norms = [float(adapter.weight.detach().norm()) for adapter in model.spatial_adapters]
    film_norms = [float(film.affine[-1].weight.detach().norm()) for film in model.global_films]
    report["adapter_norms"] = {
        "spatial_per_level": spatial_norms,
        "film_per_level": film_norms,
        "spatial_total": float(sum(spatial_norms)),
        "film_total": float(sum(film_norms)),
    }

    geometry_grad = base["geometry81"].detach().clone().requires_grad_(True)
    audio_grad = base["audio_window"].detach().clone().requires_grad_(True)
    gradient_inputs = dict(base)
    gradient_inputs["geometry81"] = geometry_grad
    gradient_inputs["audio_window"] = audio_grad
    gradient_output = model(**gradient_inputs)
    generator = torch.Generator(device=device).manual_seed(325)
    random_projection = torch.randn(
        gradient_output["enhanced"].shape,
        generator=generator,
        device=device,
        dtype=gradient_output["enhanced"].dtype,
    )
    scalar = (
        gradient_output["enhanced"]
        * gradient_output["support"].detach()
        * random_projection
    ).mean()
    geometry_gradient, audio_gradient = torch.autograd.grad(
        scalar, (geometry_grad, audio_grad), allow_unused=True
    )
    report["condition_gradients"] = {
        "geometry_l2": 0.0 if geometry_gradient is None else float(geometry_gradient.norm()),
        "audio_l2": 0.0 if audio_gradient is None else float(audio_gradient.norm()),
    }
    geometry_pass = (
        report["geometry_response"]["response_ratio"] >= 0.5
        and report["geometry_response"]["delta_cosine"] >= 0.7
    )
    teeth_pass = abs(report["teeth_response"]["probe_delta"]) >= 0.6
    audio_path_pass = (
        report["audio_response"]["shuffled_audio_mouth_effect"] >= 1e-3
        and report["condition_gradients"]["audio_l2"] >= 1e-7
    )
    report["verdict"] = {
        "geometry_following": "pass" if geometry_pass else "fail",
        "teeth_following": "pass" if teeth_pass else "fail",
        "audio_path_activity": "pass" if audio_path_pass else "fail",
        "audio_semantic_following": (
            "not_testable_until_path_is_active" if not audio_path_pass else "requires_temporal_sync_test"
        ),
        "overall": "pass" if geometry_pass and teeth_pass and audio_path_pass else "fail",
    }

    display_order = [
        "correct",
        "geometry_closed",
        "geometry_open",
        "geometry_wide",
        "teeth_0",
        "teeth_1",
        "audio_zero",
        "audio_shuffled",
    ]
    panels = [
        labeled(tensor_bgr(outputs[name]["enhanced"][0]), name.upper())
        for name in display_order
    ]
    sheet = np.concatenate(
        [np.concatenate(panels[:4], axis=1), np.concatenate(panels[4:], axis=1)],
        axis=0,
    )
    sheet_path = args.out_dir / "condition_counterfactual_4x2.jpg"
    cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 96])
    report["counterfactual_sheet"] = str(sheet_path.resolve())

    x0, y0, x1, y1 = support_crop_box(baseline["support"])
    crop_panels = []
    difference_panels = []
    for name in display_order:
        image = tensor_bgr(outputs[name]["enhanced"][0])
        crop = cv2.resize(image[y0:y1, x0:x1], (320, 320), interpolation=cv2.INTER_CUBIC)
        crop_panels.append(labeled(crop, name.upper()))
        difference = (
            outputs[name]["enhanced"][0] - baseline_rgb[0]
        ).abs().amax(dim=0).detach().cpu().numpy()
        difference = np.uint8(np.clip(difference[y0:y1, x0:x1] * 50.0, 0, 1) * 255)
        difference = cv2.resize(difference, (320, 320), interpolation=cv2.INTER_NEAREST)
        difference = cv2.applyColorMap(difference, cv2.COLORMAP_TURBO)
        mae = report["variants"][name]["mouth_pixel_l1_vs_correct"]
        difference_panels.append(labeled(difference, f"{name.upper()}  50X  L1={mae:.2e}"))
    crop_sheet = np.concatenate(
        [np.concatenate(crop_panels[:4], axis=1), np.concatenate(crop_panels[4:], axis=1)],
        axis=0,
    )
    difference_sheet = np.concatenate(
        [
            np.concatenate(difference_panels[:4], axis=1),
            np.concatenate(difference_panels[4:], axis=1),
        ],
        axis=0,
    )
    crop_path = args.out_dir / "condition_mouth_crops_4x2.jpg"
    difference_path = args.out_dir / "condition_difference_50x_4x2.jpg"
    cv2.imwrite(str(crop_path), crop_sheet, [cv2.IMWRITE_JPEG_QUALITY, 96])
    cv2.imwrite(str(difference_path), difference_sheet, [cv2.IMWRITE_JPEG_QUALITY, 96])
    report["mouth_crop_sheet"] = str(crop_path.resolve())
    report["difference_50x_sheet"] = str(difference_path.resolve())
    report_path = args.out_dir / "condition_following_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
