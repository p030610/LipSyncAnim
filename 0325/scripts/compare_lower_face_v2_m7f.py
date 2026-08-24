from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch


METRICS = (
    "edit_psnr",
    "probe_geometry_error_px",
    "lip_error_px",
    "jaw_error_px",
    "flesh_error_px",
    "teeth_mae",
    "lip_gradient_l1",
    "boundary_color_l1",
    "boundary_gradient_l1",
    "upper_boundary_color_l1",
    "upper_boundary_gradient_l1",
    "upper_paired_color_l1",
    "exterior_max_abs",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare M7E and M7F on matched validation frames.")
    parser.add_argument("--baseline-eval", type=Path, required=True)
    parser.add_argument("--m7f-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (10, 10, 10), -1)
    cv2.putText(
        result,
        text,
        (7, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return result


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((args.baseline_eval / "evaluation.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(
        args.m7f_run / "checkpoint_best.pth", map_location="cpu", weights_only=False
    )
    adapted = checkpoint["metrics"]
    report: dict = {
        "stage": "lower_face_generator_v2_milestone7f_boundary_low_frequency_correction",
        "baseline": "M7E best checkpoint under the identical tracked_transition_v4 contract",
        "m7f_epoch": int(checkpoint["epoch"]),
        "parameters": sum(value.numel() for value in checkpoint["model"].values()),
        "domains": {},
    }
    for domain in ("aggregate", "hdtf", "voxceleb2"):
        old = baseline[domain]
        new = adapted[domain]
        report["domains"][domain] = {
            "m7e": {key: old[key] for key in METRICS},
            "m7f": {key: new[key] for key in METRICS},
            "delta": {key: new[key] - old[key] for key in METRICS},
        }
    old = baseline["aggregate"]
    new = adapted["aggregate"]
    report["gate"] = {
        "upper_color_improves_by_at_least_20pct": new["upper_boundary_color_l1"]
        <= 0.8 * old["upper_boundary_color_l1"],
        "upper_gradient_improves": new["upper_boundary_gradient_l1"]
        < old["upper_boundary_gradient_l1"],
        "paired_color_improves": new["upper_paired_color_l1"]
        < old["upper_paired_color_l1"],
        "psnr_regression_within_0_1db": new["edit_psnr"] >= old["edit_psnr"] - 0.1,
        "geometry_regression_within_0_1px": new["probe_geometry_error_px"]
        <= old["probe_geometry_error_px"] + 0.1,
        "lip_regression_within_0_1px": new["lip_error_px"] <= old["lip_error_px"] + 0.1,
        "lip_gradient_does_not_regress": new["lip_gradient_l1"] <= old["lip_gradient_l1"],
        "exact_exterior_preservation": new["exterior_max_abs"] == 0.0,
    }
    report["gate"]["all_pass"] = all(report["gate"].values())
    (args.output_dir / "milestone7f_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    old_image = cv2.imread(str(args.baseline_eval / "preview_eval.jpg"), cv2.IMREAD_COLOR)
    new_image = cv2.imread(
        str(args.m7f_run / f"preview_epoch_{int(checkpoint['epoch']):03d}.jpg"),
        cv2.IMREAD_COLOR,
    )
    if old_image is None or new_image is None or old_image.shape != new_image.shape:
        raise ValueError("Matched M7E/M7F preview sheets are unavailable")
    width, height = 320, 256
    rows = []
    for row in range(old_image.shape[0] // height):
        y = slice(row * height, (row + 1) * height)
        domain = "HDTF" if row < 4 else "VoxCeleb2"
        rows.append(
            np.concatenate(
                [
                    label(old_image[y, 0:width], f"{domain} source"),
                    label(old_image[y, 3 * width : 4 * width], "target GT"),
                    label(old_image[y, 4 * width : 5 * width], "M7E generated"),
                    label(new_image[y, 4 * width : 5 * width], "M7F generated"),
                    label(new_image[y, 5 * width : 6 * width], "tracked alpha"),
                ],
                axis=1,
            )
        )
    cv2.imwrite(
        str(args.output_dir / "m7e_vs_m7f_sheet.jpg"),
        np.concatenate(rows),
        [int(cv2.IMWRITE_JPEG_QUALITY), 96],
    )
    print(json.dumps(report["gate"], indent=2))


if __name__ == "__main__":
    main()
