from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path("/home/ser/Wav2vec2.0")
ROOT = PROJECT_ROOT / "0506_image_editing/cam01_12_elastica/edge_poisson/outputs"
X1_DIR = ROOT / "fixed10_cam01_12_edge_poisson"
X2_DIR = ROOT / "fixed10_cam01_12_edge_poisson_x2"
X3_DIR = ROOT / "fixed10_cam01_12_edge_poisson_x3"
OUT_DIR = ROOT / "fixed10_cam01_12_edge_poisson_x123_compare"
FRAME_INDICES = [0, 31, 62, 92, 123, 154, 185, 215, 246, 277]


def crop_panel(panel: np.ndarray, index: int, total: int = 3) -> np.ndarray:
    h, w = panel.shape[:2]
    margin = 16
    header = 42
    inner_h = h - (header + margin * 2)
    tile_w = (w - margin * (total + 1)) // total
    x0 = margin + index * (tile_w + margin)
    y0 = header + margin
    return panel[y0 : y0 + inner_h, x0 : x0 + tile_w]


def build_compare(masked: np.ndarray, edited: np.ndarray, x1: np.ndarray, x2: np.ndarray, x3: np.ndarray, title: str) -> np.ndarray:
    panels = [("masked", masked), ("edited_base", edited), ("x1", x1), ("x2", x2), ("x3", x3)]
    margin = 16
    header = 42
    h, w = masked.shape[:2]
    sheet = Image.new("RGB", (margin * (len(panels) + 1) + w * len(panels), header + margin * 2 + h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 10), title, fill=(235, 235, 235))
    for i, (label, panel) in enumerate(panels):
        x = margin + i * (w + margin)
        sheet.paste(Image.fromarray(panel), (x, header + margin))
        draw.text((x, header - 18), label, fill=(220, 220, 220))
    return np.asarray(sheet)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for frame_idx in FRAME_INDICES:
        stem = f"frame{frame_idx:03d}_panel.png"
        p1 = np.asarray(Image.open(X1_DIR / stem).convert("RGB"))
        p2 = np.asarray(Image.open(X2_DIR / stem).convert("RGB"))
        p3 = np.asarray(Image.open(X3_DIR / stem).convert("RGB"))
        masked = crop_panel(p1, 0)
        edited = crop_panel(p1, 1)
        x1 = crop_panel(p1, 2)
        x2 = crop_panel(p2, 2)
        x3 = crop_panel(p3, 2)
        compare = build_compare(masked, edited, x1, x2, x3, title=f"frame={frame_idx:03d} cam01-12 edge poisson x1 vs x2 vs x3")
        Image.fromarray(compare).save(OUT_DIR / stem)
        print(frame_idx)


if __name__ == "__main__":
    main()
