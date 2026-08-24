from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from coherence_transport_inpainter import (
    CoherenceTransportInpainter,
    build_roi_lookup,
    expand_hole_mask_for_fill,
    extract_precise_hole_mask,
    find_coord_meta,
    load_rgb,
    make_panel,
    masked_frame_lookup,
    refine_hole_mask_contour,
    sorted_masked_frames,
)


PROJECT_ROOT = Path("/home/ser/Wav2vec2.0")
EXPERIMENT_ROOT = PROJECT_ROOT / "0506_image_editing/fast_coherence_transport/skinfill_only"
OUT_DIR = EXPERIMENT_ROOT / "outputs/v3_fixed10_edge_luma_strict"
BASE_VIDEO_ID = "P8_101"
IMAGE_SIZE = 192
FRAME_INDICES = [0, 31, 62, 92, 123, 154, 185, 215, 246, 277]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_frames = sorted_masked_frames(PROJECT_ROOT / "data/processed/masked_landmark", BASE_VIDEO_ID)
    frame_lookup = masked_frame_lookup(PROJECT_ROOT / "data/processed/masked_landmark", BASE_VIDEO_ID)
    coord_info = find_coord_meta(PROJECT_ROOT / "mask_coordinates", BASE_VIDEO_ID)
    if coord_info is None:
        raise FileNotFoundError("mask_coordinates not found")
    meta_path, rois = coord_info
    roi_lookup = build_roi_lookup(meta_path, rois)

    inpainter = CoherenceTransportInpainter()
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
        panel = make_panel(
            masked_rgb,
            hole_mask,
            filled,
            title=f"v3 frame={frame_idx:03d} coherence-transport edge-luma strict",
        )
        Image.fromarray(panel).save(OUT_DIR / f"frame{frame_idx:03d}_panel.png")
        print(f"frame{frame_idx:03d}")


if __name__ == "__main__":
    main()
