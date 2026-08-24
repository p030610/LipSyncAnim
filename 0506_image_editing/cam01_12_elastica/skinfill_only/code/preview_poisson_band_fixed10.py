from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from elastica_inpainter import (
    ElasticaInpainter,
    build_roi_lookup,
    expand_hole_mask_for_fill,
    extract_precise_hole_mask,
    find_coord_meta,
    load_rgb,
    masked_frame_lookup,
    refine_hole_mask_contour,
    sorted_masked_frames,
)


PROJECT_ROOT = Path("/home/ser/Wav2vec2.0")
EXPERIMENT_ROOT = PROJECT_ROOT / "0506_image_editing/cam01_12_elastica/skinfill_only"
OUT_DIR = EXPERIMENT_ROOT / "outputs/fixed10_cam01_12_poisson_band_preview"
BASE_VIDEO_ID = "P8_101"
IMAGE_SIZE = 192
FRAME_INDICES = [0, 31, 62, 92, 123, 154, 185, 215, 246, 277]


def make_band_preview(masked_rgb: np.ndarray, hole_mask: np.ndarray, filled_base: np.ndarray, title: str) -> np.ndarray:
    inner_dist = distance_transform_edt(hole_mask).astype(np.float32)
    outer_dist = distance_transform_edt(~hole_mask).astype(np.float32)
    inner_band = hole_mask & (inner_dist <= 4.0)
    outer_band = (~hole_mask) & (outer_dist <= 10.0)
    poisson_band = inner_band | outer_band

    overlay = filled_base.copy().astype(np.float32)
    # Mark only the boundary bands on top of filled_base so the user can judge
    # whether the intended Poisson action area is correct without the whole hole
    # being visually flooded.
    overlay[inner_band] = overlay[inner_band] * 0.15 + np.array([255, 230, 40], dtype=np.float32) * 0.85
    overlay[outer_band] = overlay[outer_band] * 0.20 + np.array([50, 220, 255], dtype=np.float32) * 0.80
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    band_vis = np.stack([poisson_band.astype(np.uint8) * 255] * 3, axis=2)
    hole_vis = np.stack([hole_mask.astype(np.uint8) * 255] * 3, axis=2)

    panels = [
        ("masked", masked_rgb),
        ("hole mask", hole_vis),
        ("filled_base", filled_base),
        ("filled_base + poisson band", overlay),
    ]

    margin = 16
    header = 42
    h, w = masked_rgb.shape[:2]
    sheet = Image.new("RGB", (margin * (len(panels) + 1) + w * len(panels), header + margin * 2 + h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 10), title, fill=(235, 235, 235))
    legend = "yellow=inner-band  cyan=outer-band"
    draw.text((margin + 360, 10), legend, fill=(220, 220, 220))
    for i, (label, panel) in enumerate(panels):
        x = margin + i * (w + margin)
        sheet.paste(Image.fromarray(panel), (x, header + margin))
        draw.text((x, header - 18), label, fill=(220, 220, 220))
    return np.asarray(sheet)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_frames = sorted_masked_frames(PROJECT_ROOT / "data/processed/masked_landmark", BASE_VIDEO_ID)
    frame_lookup = masked_frame_lookup(PROJECT_ROOT / "data/processed/masked_landmark", BASE_VIDEO_ID)
    coord_info = find_coord_meta(PROJECT_ROOT / "mask_coordinates", BASE_VIDEO_ID)
    if coord_info is None:
        raise FileNotFoundError("mask_coordinates not found")
    meta_path, rois = coord_info
    roi_lookup = build_roi_lookup(meta_path, rois)

    inpainter = ElasticaInpainter()

    for frame_idx in FRAME_INDICES:
        masked_path = frame_lookup.get(frame_idx)
        if masked_path is None:
            if 0 <= frame_idx < len(base_frames):
                masked_path = base_frames[frame_idx]
            else:
                raise IndexError(frame_idx)
        frame_key = masked_path.stem[:-5] if masked_path.stem.endswith("_mask") else masked_path.stem
        roi_ids = roi_lookup.get(frame_key, [])
        if not roi_ids:
            raise KeyError(frame_key)

        masked_rgb_full = load_rgb(masked_path)
        hole_mask_full = extract_precise_hole_mask(masked_rgb_full, rois[roi_ids[0]])
        masked_rgb = np.asarray(Image.fromarray(masked_rgb_full).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
        hole_mask = (
            np.asarray(
                Image.fromarray((hole_mask_full.astype(np.uint8) * 255)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
            )
            > 0
        )
        hole_mask = expand_hole_mask_for_fill(hole_mask, iterations=2)
        hole_mask = refine_hole_mask_contour(hole_mask)

        filled = inpainter.fill(masked_rgb, hole_mask)
        panel = make_band_preview(
            masked_rgb,
            hole_mask,
            filled,
            title=f"frame={frame_idx:03d} cam01-12 poisson-band preview on filled_base",
        )
        Image.fromarray(panel).save(OUT_DIR / f"frame{frame_idx:03d}_panel.png")
        print(frame_idx)


if __name__ == "__main__":
    main()
