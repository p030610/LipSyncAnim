from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceTextureDatasetV5,
    LowerFaceTextureV5,
    LowerFaceTextureV5Config,
    deterministic_validation_indices_v5,
)


MODEL_KEYS = (
    "source_rgb", "source_masked", "references_skin_rgb", "target_points_px",
    "reference_points_px", "geometry81", "source_lip_support_mask",
    "target_lip_support_mask", "direct_rgb_ownership_mask",
    "safe_reference_skin_mask", "mouth_skin_transition_mask", "edit_union_mask",
    "alpha_target_mask", "nose_exclusion_mask",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the exact pixel area used by V5 validation PSNR."
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V5_Train\manifest_v5.jsonl"),
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_texture_v5_full/checkpoint_best.pth",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_texture_v5_psnr_audit",
    )
    parser.add_argument("--samples-per-domain", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def tensor_bgr(value: torch.Tensor) -> np.ndarray:
    array = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(array * 255.0 + 0.5), cv2.COLOR_RGB2BGR)


def mask_array(value: torch.Tensor) -> np.ndarray:
    return value.detach().float().cpu().squeeze().numpy()


def panel(image: np.ndarray, title: str, detail: str = "") -> np.ndarray:
    header = np.full((48, image.shape[1], 3), 12, dtype=np.uint8)
    cv2.putText(
        header, title, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
        (245, 245, 245), 1, cv2.LINE_AA,
    )
    if detail:
        cv2.putText(
            header, detail, (7, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
            (190, 210, 220), 1, cv2.LINE_AA,
        )
    return np.vstack((header, image))


def mask_image(mask: np.ndarray) -> np.ndarray:
    value = np.uint8(np.clip(mask, 0, 1) * 255.0)
    return cv2.cvtColor(value, cv2.COLOR_GRAY2BGR)


def edit_overlay(image: np.ndarray, edit: np.ndarray) -> np.ndarray:
    result = image.copy()
    selected = edit > 0.5
    green = np.zeros_like(result)
    green[..., 1] = 255
    result[selected] = np.uint8(0.58 * result[selected] + 0.42 * green[selected])
    contours, _ = cv2.findContours(
        np.uint8(selected) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(result, contours, -1, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def counted_pixels(image: np.ndarray, edit: np.ndarray) -> np.ndarray:
    result = np.uint8(image.astype(np.float32) * 0.12)
    selected = edit > 0.5
    result[selected] = image[selected]
    return result


def squared_error_heatmap(
    prediction: torch.Tensor, target: torch.Tensor, edit: np.ndarray
) -> np.ndarray:
    error = (
        (prediction.detach().float().cpu() - target.detach().float().cpu())
        .square().mean(dim=0).numpy()
    )
    # Fixed scale: yellow/red denotes RGB MSE approaching or exceeding 0.04.
    scaled = np.uint8(np.clip(error / 0.04, 0, 1) * 255.0)
    result = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    result[edit <= 0.5] = 0
    return result


def ownership_image(sample: dict[str, torch.Tensor]) -> np.ndarray:
    direct = mask_array(sample["direct_rgb_ownership_mask"]) > 0.5
    reference = mask_array(sample["safe_reference_skin_mask"]) > 0.5
    transition = mask_array(sample["mouth_skin_transition_mask"]) > 0.5
    height, width = direct.shape
    result = np.zeros((height, width, 3), dtype=np.uint8)
    result[reference] = (255, 255, 0)   # cyan
    result[transition] = (0, 165, 255)  # orange
    result[direct] = (40, 40, 255)      # red
    return result


def selected_indices(
    dataset: LowerFaceTextureDatasetV5, samples_per_domain: int
) -> list[int]:
    selected: list[int] = []
    counts: dict[str, int] = {}
    for index in deterministic_validation_indices_v5(dataset, samples_per_identity=2):
        clip, _ = dataset.locate(index)
        domain = str(dataset.rows[clip]["domain"])
        if counts.get(domain, 0) >= samples_per_domain:
            continue
        selected.append(index)
        counts[domain] = counts.get(domain, 0) + 1
    return selected


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = LowerFaceTextureV5Config(**state["config"])
    model = LowerFaceTextureV5(config)
    model.load_state_dict(state["model"])
    device = torch.device(args.device)
    model.to(device).eval()

    dataset = LowerFaceTextureDatasetV5(
        args.manifest, "val", chunk_cache_size=1, image_cache_size=12
    )
    rows = []
    reports = []
    with torch.inference_mode():
        for index in selected_indices(dataset, args.samples_per_domain):
            sample = dataset[index]
            batch = {
                key: value.unsqueeze(0).to(device) if torch.is_tensor(value) else value
                for key, value in sample.items()
            }
            prediction = model(**{key: batch[key] for key in MODEL_KEYS})
            final = prediction["final_output"][0].float().cpu()
            target = sample["target_rgb"].float()
            edit_tensor = sample["edit_union_mask"].float()
            edit = mask_array(edit_tensor)
            squared = (final - target).square()
            edit_mse = float((squared * edit_tensor).sum() / (edit_tensor.sum() * 3).clamp_min(1))
            full_mse = float(squared.mean())
            edit_psnr = -10.0 * math.log10(max(edit_mse, 1e-12))
            full_psnr = -10.0 * math.log10(max(full_mse, 1e-12))
            coverage = float((edit > 0.5).mean() * 100.0)
            edit_pixels = float(edit_tensor.sum().clamp_min(1))
            edit_error = float((squared * edit_tensor).sum())
            region_metrics = {}
            for region_name, mask_name in (
                ("direct", "direct_rgb_ownership_mask"),
                ("reference", "safe_reference_skin_mask"),
                ("transition", "mouth_skin_transition_mask"),
            ):
                region_mask = sample[mask_name].float()
                region_pixels = float(region_mask.sum().clamp_min(1))
                region_error = float((squared * region_mask).sum())
                region_mse = region_error / (region_pixels * 3.0)
                region_metrics[region_name] = {
                    "share_of_edit_percent": 100.0 * region_pixels / edit_pixels,
                    "share_of_squared_error_percent": (
                        100.0 * region_error / edit_error if edit_error > 0 else 0.0
                    ),
                    "final_psnr_db": -10.0 * math.log10(max(region_mse, 1e-12)),
                }

            gt = tensor_bgr(target)
            final_bgr = tensor_bgr(final)
            identity = str(sample["identity"])
            clip_id = str(sample["clip_id"])
            frame = int(sample["frame_index"])
            domain = str(sample["domain"])
            row = np.hstack((
                panel(gt, "GT / source (same frame)", f"{domain} | {clip_id} f{frame}"),
                panel(tensor_bgr(sample["source_masked"]), "Model source input", "edit region removed"),
                panel(final_bgr, "Final prediction", f"edit PSNR {edit_psnr:.3f} dB"),
                panel(mask_image(edit), "Exact PSNR mask", f"coverage {coverage:.1f}%"),
                panel(edit_overlay(gt, edit), "PSNR area overlay", "green pixels are counted"),
                panel(counted_pixels(gt, edit), "GT pixels counted", "dim pixels are ignored"),
                panel(
                    squared_error_heatmap(final, target, edit),
                    "Squared RGB error", "fixed scale: 0 to 0.04",
                ),
                panel(
                    ownership_image(sample), "Ownership partition",
                    "D={:.1f}% R={:.1f}% T={:.1f}% of edit".format(
                        region_metrics["direct"]["share_of_edit_percent"],
                        region_metrics["reference"]["share_of_edit_percent"],
                        region_metrics["transition"]["share_of_edit_percent"],
                    ),
                ),
            ))
            rows.append(row)
            reports.append({
                "domain": domain,
                "identity": identity,
                "clip_id": clip_id,
                "frame_index": frame,
                "edit_mask_coverage_percent": coverage,
                "edit_mse": edit_mse,
                "edit_psnr_db": edit_psnr,
                "full_crop_mse": full_mse,
                "full_crop_psnr_db": full_psnr,
                "ownership_regions": region_metrics,
            })

    if not rows:
        raise RuntimeError("No validation samples were selected")
    sheet = np.vstack(rows)
    banner = np.full((72, sheet.shape[1], 3), 8, dtype=np.uint8)
    cv2.putText(
        banner,
        f"V5 PSNR AREA AUDIT | checkpoint epoch {int(state['epoch'])}",
        (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        "MSE=sum((final-GT)^2 * edit_union)/(sum(edit_union)*3); PSNR=-10*log10(mean sample MSE)",
        (12, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 255), 1, cv2.LINE_AA,
    )
    sheet = np.vstack((banner, sheet))
    sheet_path = args.output_dir / f"psnr_area_epoch_{int(state['epoch']):03d}.jpg"
    cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 96])
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(state["epoch"]),
        "metric": "edit_union_masked_rgb_psnr",
        "coordinate_mode": state.get("coordinate_mode"),
        "formula": "-10*log10(mean_per_domain(sum((final-target)^2*edit)/(sum(edit)*3)))",
        "samples": reports,
        "sheet": str(sheet_path.resolve()),
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
