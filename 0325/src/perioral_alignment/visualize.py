from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from .dataset import PerioralAlignmentDataset
from .inference import load_alignnet


def image(tensor: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(tensor.detach().float().cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255.0 + 0.5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label(panel: np.ndarray, text: str) -> np.ndarray:
    panel = panel.copy()
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(panel, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Render an AlignNet stage QA sheet")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_alignnet(args.checkpoint, device)
    dataset = PerioralAlignmentDataset(args.manifest, training=False)
    indices = np.linspace(0, len(dataset) - 1, args.samples, dtype=np.int64)
    rows = []
    for index in indices:
        sample = dataset[int(index)]
        keys = (
            "source_face", "candidate_face", "raw_alpha", "geometry81", "pose6",
            "projection63", "original_geometry81", "original_projection63",
        )
        values = [sample[key][None].to(device) for key in keys]
        with torch.inference_mode():
            output = model(*values)
        masks = np.stack(
            [
                output["ring"][0, 0].cpu().numpy(),
                output["hole"][0, 0].cpu().numpy(),
                output["core"][0, 0].cpu().numpy(),
            ],
            axis=2,
        )
        masks = np.uint8(np.clip(masks, 0, 1) * 255.0 + 0.5)
        error = np.abs(
            output["output"][0].float().cpu().numpy()
            - sample["target_face"].numpy()
        ).mean(axis=0)
        error = cv2.applyColorMap(np.uint8(np.clip(error * 5.0, 0, 1) * 255), cv2.COLORMAP_TURBO)
        panels = [
            label(image(sample["source_face"]), "SOURCE / WRONG MOUTH"),
            label(image(sample["candidate_face"]), "GFPGAN CANDIDATE"),
            label(masks, "CORE / HOLE / RING"),
            label(image(output["warped_candidate"][0]), "FLOW-WARPED"),
            label(image(output["context_completion"][0]), "COMPLETION"),
            label(image(output["output"][0]), "ALIGNNET OUTPUT"),
            label(image(sample["target_face"]), "INTACT GT"),
            label(error, "ABS ERROR X5"),
        ]
        rows.append(np.concatenate(panels, axis=1))
    sheet = np.concatenate(rows, axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    print(args.output.resolve())


if __name__ == "__main__":
    main()
