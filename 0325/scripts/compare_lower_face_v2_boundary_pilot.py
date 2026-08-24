from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch


METRICS = (
    "edit_psnr", "probe_geometry_error_px", "lip_error_px", "teeth_mae",
    "boundary_color_l1", "boundary_gradient_l1", "ring_alpha_l1",
    "ring_alpha_smooth", "exterior_max_abs",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Milestone 3 and Milestone 4 boundary pilot.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (10, 10, 10), -1)
    cv2.putText(result, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((args.baseline / "evaluation.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(args.pilot / "checkpoint_best.pth", map_location="cpu", weights_only=False)
    pilot = checkpoint["metrics"]
    report = {
        "stage": "lower_face_generator_v2_milestone4_boundary_pilot",
        "warm_start_epoch": 8,
        "best_pilot_epoch": int(checkpoint["epoch"]),
        "domains": {},
    }
    for domain in ("aggregate", "hdtf", "voxceleb2"):
        report["domains"][domain] = {
            "milestone3": {key: baseline[domain][key] for key in METRICS},
            "milestone4": {key: pilot[domain][key] for key in METRICS},
            "delta": {key: pilot[domain][key] - baseline[domain][key] for key in METRICS},
        }
    old, new = baseline["aggregate"], pilot["aggregate"]
    report["gate"] = {
        "boundary_color_improves": new["boundary_color_l1"] < old["boundary_color_l1"],
        "boundary_gradient_improves": new["boundary_gradient_l1"] < old["boundary_gradient_l1"],
        "ring_alpha_improves": new["ring_alpha_l1"] < old["ring_alpha_l1"],
        "psnr_regression_within_0_2db": new["edit_psnr"] >= old["edit_psnr"] - 0.2,
        "geometry_regression_within_0_5px": new["probe_geometry_error_px"] <= old["probe_geometry_error_px"] + 0.5,
        "exact_exterior_preservation": new["exterior_max_abs"] == 0.0,
    }
    report["gate"]["all_pass"] = all(report["gate"].values())
    (args.output_dir / "milestone4_boundary_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    baseline_image = cv2.imread(str(args.baseline / "preview_eval.jpg"), cv2.IMREAD_COLOR)
    pilot_image = cv2.imread(str(args.pilot / f"preview_epoch_{checkpoint['epoch']:03d}.jpg"), cv2.IMREAD_COLOR)
    if baseline_image is None or pilot_image is None or baseline_image.shape != pilot_image.shape:
        raise ValueError("Matched baseline/pilot preview sheets are unavailable")
    width, height = 320, 256
    rows = []
    for row in range(baseline_image.shape[0] // height):
        y = slice(row * height, (row + 1) * height)
        domain = "HDTF" if row < 4 else "VoxCeleb2"
        source = baseline_image[y, 0:width]
        target = baseline_image[y, 3 * width:4 * width]
        old_output = baseline_image[y, 4 * width:5 * width]
        new_output = pilot_image[y, 4 * width:5 * width]
        alpha = pilot_image[y, 5 * width:6 * width]
        rows.append(np.concatenate([
            label(source, f"{domain} source"), label(target, "target GT"),
            label(old_output, "Milestone 3"), label(new_output, "Milestone 4 boundary"),
            label(alpha, "Milestone 4 alpha"),
        ], axis=1))
    cv2.imwrite(str(args.output_dir / "milestone3_vs_milestone4_boundary_sheet.jpg"), np.concatenate(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 96])


if __name__ == "__main__":
    main()
