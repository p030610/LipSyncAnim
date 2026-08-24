from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare matched one- and five-reference Milestone 3 pilots.")
    parser.add_argument("--ref1", type=Path, required=True)
    parser.add_argument("--ref5", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (10, 10, 10), -1)
    cv2.putText(result, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint1 = torch.load(args.ref1 / "checkpoint_best.pth", map_location="cpu", weights_only=False)
    checkpoint5 = torch.load(args.ref5 / "checkpoint_best.pth", map_location="cpu", weights_only=False)
    report1 = checkpoint1["metrics"]
    report5 = checkpoint5["metrics"]
    summary = {
        "stage": "lower_face_generator_v2_milestone3_reference_ablation",
        "best_epochs": {"one_reference": int(checkpoint1["epoch"]), "five_references": int(checkpoint5["epoch"])},
        "rows": {},
    }
    for domain in ("aggregate", "hdtf", "voxceleb2"):
        one, five = report1[domain], report5[domain]
        summary["rows"][domain] = {
            "one_reference": one,
            "five_references": five,
            "delta_five_minus_one": {
                "edit_psnr": five["edit_psnr"] - one["edit_psnr"],
                "probe_geometry_error_px": five["probe_geometry_error_px"] - one["probe_geometry_error_px"],
                "lip_gradient_l1": five["lip_gradient_l1"] - one["lip_gradient_l1"],
            },
        }
    summary["gate"] = {
        "five_reference_psnr_improves": report5["aggregate"]["edit_psnr"] > report1["aggregate"]["edit_psnr"],
        "five_reference_geometry_improves": report5["aggregate"]["probe_geometry_error_px"] < report1["aggregate"]["probe_geometry_error_px"],
        "beats_source_copy_geometry": report5["aggregate"]["probe_geometry_error_px"] < report5["aggregate"]["source_copy_geometry_error_px"],
        "exact_exterior_preservation": report5["aggregate"]["exterior_max_abs"] == 0.0,
    }
    (args.output_dir / "milestone3_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    image1 = cv2.imread(str(args.ref1 / f"preview_epoch_{checkpoint1['epoch']:03d}.jpg"), cv2.IMREAD_COLOR)
    image5 = cv2.imread(str(args.ref5 / f"preview_epoch_{checkpoint5['epoch']:03d}.jpg"), cv2.IMREAD_COLOR)
    if image1 is None or image5 is None or image1.shape != image5.shape:
        raise ValueError("Matched epoch-2 preview sheets are missing or incompatible")
    width, height = 320, 256
    rows = []
    for row in range(image1.shape[0] // height):
        source = image5[row * height : (row + 1) * height, 0:width]
        target = image5[row * height : (row + 1) * height, 3 * width : 4 * width]
        output1 = image1[row * height : (row + 1) * height, 4 * width : 5 * width]
        output5 = image5[row * height : (row + 1) * height, 4 * width : 5 * width]
        domain = "HDTF" if row < 4 else "VoxCeleb2"
        rows.append(np.concatenate([
            label(source, f"{domain} source"), label(target, "target GT"),
            label(output1, "1 reference"), label(output5, "5 references"),
        ], axis=1))
    cv2.imwrite(str(args.output_dir / "reference_ablation_sheet.jpg"), np.concatenate(rows, axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 96])


if __name__ == "__main__":
    main()
