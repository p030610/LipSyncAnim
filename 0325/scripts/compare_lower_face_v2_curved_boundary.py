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
    "teeth_mae",
    "boundary_color_l1",
    "boundary_gradient_l1",
    "ring_alpha_l1",
    "ring_alpha_smooth",
    "exterior_max_abs",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare legacy M4 and pose-curved M5.")
    parser.add_argument("--legacy-run", type=Path, required=True)
    parser.add_argument("--curved-pretrain-eval", type=Path, required=True)
    parser.add_argument("--curved-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (10, 10, 10), -1)
    cv2.putText(result, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def selected_preview(run: Path, checkpoint: dict) -> np.ndarray:
    path = run / f"preview_epoch_{int(checkpoint['epoch']):03d}.jpg"
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    legacy_checkpoint = torch.load(
        args.legacy_run / "checkpoint_best.pth", map_location="cpu", weights_only=False
    )
    curved_checkpoint = torch.load(
        args.curved_run / "checkpoint_best.pth", map_location="cpu", weights_only=False
    )
    legacy = legacy_checkpoint["metrics"]
    frozen_curved = json.loads(
        (args.curved_pretrain_eval / "evaluation.json").read_text(encoding="utf-8")
    )
    trained_curved = curved_checkpoint["metrics"]
    report = {
        "stage": "lower_face_generator_v2_milestone5_pose_curved_boundary",
        "legacy_checkpoint_epoch": int(legacy_checkpoint["epoch"]),
        "curved_checkpoint_epoch": int(curved_checkpoint["epoch"]),
        "domains": {},
    }
    for domain in ("aggregate", "hdtf", "voxceleb2"):
        report["domains"][domain] = {
            "milestone4_legacy_support": {key: legacy[domain][key] for key in METRICS},
            "milestone4_frozen_curved_support": {
                key: frozen_curved[domain][key] for key in METRICS
            },
            "milestone5_trained_curved_support": {
                key: trained_curved[domain][key] for key in METRICS
            },
            "training_delta_on_curved_support": {
                key: trained_curved[domain][key] - frozen_curved[domain][key]
                for key in METRICS
            },
        }
    old = frozen_curved["aggregate"]
    new = trained_curved["aggregate"]
    report["gate"] = {
        "boundary_color_improves_after_adaptation": new["boundary_color_l1"] < old["boundary_color_l1"],
        "ring_alpha_improves_after_adaptation": new["ring_alpha_l1"] < old["ring_alpha_l1"],
        "psnr_regression_within_0_2db": new["edit_psnr"] >= old["edit_psnr"] - 0.2,
        "geometry_regression_within_0_5px": new["probe_geometry_error_px"] <= old["probe_geometry_error_px"] + 0.5,
        "exact_exterior_preservation": new["exterior_max_abs"] == 0.0,
    }
    report["gate"]["all_pass"] = all(report["gate"].values())
    (args.output_dir / "milestone5_curved_boundary_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    legacy_image = selected_preview(args.legacy_run, legacy_checkpoint)
    frozen_image = cv2.imread(
        str(args.curved_pretrain_eval / "preview_eval.jpg"), cv2.IMREAD_COLOR
    )
    curved_image = selected_preview(args.curved_run, curved_checkpoint)
    if frozen_image is None or not (
        legacy_image.shape == frozen_image.shape == curved_image.shape
    ):
        raise ValueError("Matched preview sheets are unavailable")
    width, height = 320, 256
    rows = []
    for row in range(legacy_image.shape[0] // height):
        y = slice(row * height, (row + 1) * height)
        domain = "HDTF" if row < 4 else "VoxCeleb2"
        rows.append(np.concatenate([
            label(legacy_image[y, 0:width], f"{domain} source"),
            label(legacy_image[y, 3 * width:4 * width], "target GT"),
            label(legacy_image[y, 4 * width:5 * width], "M4 legacy edge"),
            label(frozen_image[y, 4 * width:5 * width], "M4 frozen + curve"),
            label(curved_image[y, 4 * width:5 * width], "M5 trained curve"),
            label(curved_image[y, 5 * width:6 * width], "M5 alpha"),
        ], axis=1))
    cv2.imwrite(
        str(args.output_dir / "milestone4_vs_milestone5_curved_boundary_sheet.jpg"),
        np.concatenate(rows),
        [int(cv2.IMWRITE_JPEG_QUALITY), 96],
    )


if __name__ == "__main__":
    main()
