from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .dataset import ConditionalGFPGANDataset


def tensor_bgr(tensor) -> np.ndarray:
    rgb = np.uint8(
        np.clip(tensor.detach().cpu().permute(1, 2, 0).numpy(), 0, 1) * 255 + 0.5
    )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def header(image: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    band = np.full((58, image.shape[1], 3), 14, dtype=np.uint8)
    cv2.putText(band, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(band, subtitle, (12, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (185, 185, 185), 1, cv2.LINE_AA)
    return np.concatenate([band, image], axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the actual Conditional GFPGAN raw-face inputs")
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=4)
    args = parser.parse_args()

    rows: list[dict] = []
    for manifest in args.manifests:
        dataset = ConditionalGFPGANDataset(manifest)
        manifest_rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        for index in range(len(dataset)):
            rows.append({"sample": dataset[index], "record": manifest_rows[index]})
            if len(rows) >= args.max_samples:
                break
        if len(rows) >= args.max_samples:
            break
    if not rows:
        raise RuntimeError("No samples found")

    rendered_rows = []
    for item in rows:
        sample, record = item["sample"], item["record"]
        target = tensor_bgr(sample["target_face"])
        raw_face = tensor_bgr(sample["raw_face"])
        raw_roi = cv2.imread(record["raw_roi"], cv2.IMREAD_COLOR)
        alpha = cv2.imread(record["raw_alpha"], cv2.IMREAD_GRAYSCALE)
        if raw_roi is None or alpha is None:
            raise FileNotFoundError(record["raw_roi"] if raw_roi is None else record["raw_alpha"])
        raw_roi_view = cv2.resize(raw_roi, (512, 512), interpolation=cv2.INTER_NEAREST)
        alpha_view = cv2.resize(alpha, (512, 512), interpolation=cv2.INTER_NEAREST)
        alpha_view = cv2.cvtColor(alpha_view, cv2.COLOR_GRAY2BGR)
        difference = np.abs(raw_face.astype(np.float32) - target.astype(np.float32))
        difference = np.uint8(np.clip(difference * 8.0, 0, 255))
        difference = cv2.applyColorMap(difference.max(axis=2), cv2.COLORMAP_TURBO)
        identity = f"{sample['video_id']}  frame {sample['frame_idx']}"
        box = ",".join(str(int(value)) for value in sample["roi_box"])
        panels = [
            header(target, "GT FACE", f"{identity} | native 512x512"),
            header(raw_roi_view, "V8 RAW ROI", "native 192x192 | nearest-neighbor display"),
            header(alpha_view, "RAW ALPHA", f"native 192x192 | face box [{box}]"),
            header(raw_face, "ACTUAL MODEL INPUT", "raw_face 512x512 | GT + alpha-composited ROI"),
            header(difference, "INPUT - GT DIFFERENCE", "absolute RGB difference | 8x gain"),
        ]
        rendered_rows.append(np.concatenate(panels, axis=1))

    sheet = np.concatenate(rendered_rows, axis=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.out), sheet, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise RuntimeError(f"Failed to write {args.out}")
    print(f"saved={args.out.resolve()} shape={sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == "__main__":
    main()
