from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch


COMMON_METRICS = (
    "edit_psnr",
    "probe_geometry_error_px",
    "lip_error_px",
    "teeth_mae",
    "boundary_color_l1",
    "boundary_gradient_l1",
    "ring_alpha_l1",
    "ring_alpha_smooth",
    "exterior_max_abs",
)
UPPER_METRICS = (
    "upper_boundary_color_l1",
    "upper_boundary_gradient_l1",
    "upper_alpha_l1",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare M5 curve and M6 directional overlap.")
    parser.add_argument("--milestone5-run", type=Path, required=True)
    parser.add_argument("--overlap-pretrain-eval", type=Path, required=True)
    parser.add_argument("--milestone6-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (10, 10, 10), -1)
    cv2.putText(result, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def preview(run: Path, checkpoint: dict) -> np.ndarray:
    path = run / f"preview_epoch_{int(checkpoint['epoch']):03d}.jpg"
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    m5_checkpoint = torch.load(
        args.milestone5_run / "checkpoint_best.pth", map_location="cpu", weights_only=False
    )
    m6_checkpoint = torch.load(
        args.milestone6_run / "checkpoint_best.pth", map_location="cpu", weights_only=False
    )
    m5 = m5_checkpoint["metrics"]
    frozen = json.loads(
        (args.overlap_pretrain_eval / "evaluation.json").read_text(encoding="utf-8")
    )
    m6 = m6_checkpoint["metrics"]
    report = {
        "stage": "lower_face_generator_v2_milestone6_directional_upper_overlap",
        "milestone5_epoch": int(m5_checkpoint["epoch"]),
        "milestone6_epoch": int(m6_checkpoint["epoch"]),
        "upper_overlap_px": int(m6_checkpoint.get("args", {}).get("upper_overlap_px", 0)),
        "domains": {},
    }
    for domain in ("aggregate", "hdtf", "voxceleb2"):
        report["domains"][domain] = {
            "milestone5_no_overlap": {
                key: m5[domain][key] for key in COMMON_METRICS
            },
            "milestone5_frozen_with_overlap": {
                key: frozen[domain][key] for key in (*COMMON_METRICS, *UPPER_METRICS)
            },
            "milestone6_trained_overlap": {
                key: m6[domain][key] for key in (*COMMON_METRICS, *UPPER_METRICS)
            },
            "training_delta_on_overlap_contract": {
                key: m6[domain][key] - frozen[domain][key]
                for key in (*COMMON_METRICS, *UPPER_METRICS)
            },
        }
    old = frozen["aggregate"]
    new = m6["aggregate"]
    report["gate"] = {
        "upper_color_improves": new["upper_boundary_color_l1"] < old["upper_boundary_color_l1"],
        "upper_gradient_improves": new["upper_boundary_gradient_l1"] < old["upper_boundary_gradient_l1"],
        "upper_alpha_improves_by_at_least_50pct": new["upper_alpha_l1"] <= 0.5 * old["upper_alpha_l1"],
        "psnr_regression_within_0_3db": new["edit_psnr"] >= old["edit_psnr"] - 0.3,
        "geometry_regression_within_0_5px": new["probe_geometry_error_px"] <= old["probe_geometry_error_px"] + 0.5,
        "exact_exterior_preservation": new["exterior_max_abs"] == 0.0,
    }
    report["gate"]["all_pass"] = all(report["gate"].values())
    (args.output_dir / "milestone6_upper_overlap_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    m5_image = preview(args.milestone5_run, m5_checkpoint)
    frozen_image = cv2.imread(
        str(args.overlap_pretrain_eval / "preview_eval.jpg"), cv2.IMREAD_COLOR
    )
    m6_image = preview(args.milestone6_run, m6_checkpoint)
    if frozen_image is None or not (m5_image.shape == frozen_image.shape == m6_image.shape):
        raise ValueError("Matched preview sheets are unavailable")
    width, height = 320, 256
    rows = []
    for row in range(m5_image.shape[0] // height):
        y = slice(row * height, (row + 1) * height)
        domain = "HDTF" if row < 4 else "VoxCeleb2"
        rows.append(np.concatenate([
            label(m5_image[y, 0:width], f"{domain} source"),
            label(m5_image[y, 3 * width:4 * width], "target GT"),
            label(m5_image[y, 4 * width:5 * width], "M5 curved edge"),
            label(frozen_image[y, 4 * width:5 * width], "frozen + overlap"),
            label(m6_image[y, 4 * width:5 * width], "M6 trained overlap"),
            label(m6_image[y, 5 * width:6 * width], "M6 alpha"),
        ], axis=1))
    cv2.imwrite(
        str(args.output_dir / "milestone5_vs_milestone6_upper_overlap_sheet.jpg"),
        np.concatenate(rows),
        [int(cv2.IMWRITE_JPEG_QUALITY), 96],
    )


if __name__ == "__main__":
    main()
