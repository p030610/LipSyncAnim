from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr

PROJECT_ROOT = Path("/home/ser/Wav2vec2.0")
ELASTICA_CODE = PROJECT_ROOT / "0506_image_editing/cam01_12_elastica/skinfill_only/code"
sys.path.insert(0, str(ELASTICA_CODE))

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

EXPERIMENT_ROOT = PROJECT_ROOT / "0506_image_editing/cam01_12_elastica/edge_poisson"
OUT_DIR = EXPERIMENT_ROOT / "outputs/fixed10_cam01_12_edge_poisson"
BASE_VIDEO_ID = "P8_101"
IMAGE_SIZE = 192
FRAME_INDICES = [0, 31, 62, 92, 123, 154, 185, 215, 246, 277]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed10 edge-band Poisson passes.")
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


def make_panel(masked_rgb: np.ndarray, edited_base: np.ndarray, poisson_result: np.ndarray, title: str) -> np.ndarray:
    panels = [("masked", masked_rgb), ("edited_base", edited_base), ("edge_poisson", poisson_result)]
    margin = 16
    header = 42
    h, w = masked_rgb.shape[:2]
    sheet = Image.new("RGB", (margin * (len(panels) + 1) + w * len(panels), header + margin * 2 + h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 10), title, fill=(235, 235, 235))
    for i, (label, panel) in enumerate(panels):
        x = margin + i * (w + margin)
        sheet.paste(Image.fromarray(panel), (x, header + margin))
        draw.text((x, header - 18), label, fill=(220, 220, 220))
    return np.asarray(sheet)


def build_poisson_band(hole_mask: np.ndarray) -> np.ndarray:
    inner_dist = distance_transform_edt(hole_mask).astype(np.float32)
    outer_dist = distance_transform_edt(~hole_mask).astype(np.float32)
    inner_band = hole_mask & (inner_dist <= 4.0)
    outer_band = (~hole_mask) & (outer_dist <= 10.0)
    return inner_band | outer_band


def poisson_blend(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    mode: str = "seamless",
    solver_iter: int = 2000,
    atol: float = 1e-6,
    btol: float = 1e-6,
) -> np.ndarray:
    h, w = mask.shape
    idx_map = -np.ones((h, w), dtype=np.int32)
    ys, xs = np.where(mask)
    for i, (y, x) in enumerate(zip(ys, xs)):
        idx_map[y, x] = i
    n = len(ys)
    if n == 0:
        return target.copy()

    A = lil_matrix((n, n), dtype=np.float64)
    result = target.astype(np.float64).copy()
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for ch in range(3):
        b = np.zeros(n, dtype=np.float64)
        src = source[:, :, ch].astype(np.float64)
        dst = target[:, :, ch].astype(np.float64)

        for row, (y, x) in enumerate(zip(ys, xs)):
            A[row, row] = 4.0
            rhs = 0.0
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if ny < 0 or ny >= h or nx < 0 or nx >= w:
                    continue
                if mode == "mixed":
                    src_grad = src[y, x] - src[ny, nx]
                    dst_grad = dst[y, x] - dst[ny, nx]
                    v_pq = dst_grad if abs(dst_grad) > abs(src_grad) else src_grad
                else:
                    v_pq = src[y, x] - src[ny, nx]
                rhs += v_pq
                if mask[ny, nx]:
                    A[row, idx_map[ny, nx]] = -1.0
                else:
                    rhs += dst[ny, nx]
            b[row] = rhs

        sol = lsqr(A.tocsr(), b, atol=float(atol), btol=float(btol), iter_lim=max(int(solver_iter), n * 4))[0]
        channel = result[:, :, ch]
        channel[ys, xs] = np.clip(sol, 0, 255)
        result[:, :, ch] = channel

    return np.clip(result, 0, 255).astype(np.uint8)


def apply_edge_poisson(original_rgb: np.ndarray, edited_base: np.ndarray, hole_mask: np.ndarray) -> np.ndarray:
    band = build_poisson_band(hole_mask)
    if not band.any():
        return edited_base
    return poisson_blend(
        source=original_rgb,
        target=edited_base,
        mask=band,
        mode="seamless",
        solver_iter=2000,
    )


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    if out_dir is None:
        suffix = "" if int(args.passes) == 1 else f"_x{int(args.passes)}"
        out_dir = EXPERIMENT_ROOT / f"outputs/fixed10_cam01_12_edge_poisson{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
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
        original_rgb_full = load_rgb(PROJECT_ROOT / "data/processed/masked_landmark" / BASE_VIDEO_ID / "original" / masked_path.name)
        hole_mask_full = extract_precise_hole_mask(masked_rgb_full, rois[roi_ids[0]])
        masked_rgb = np.asarray(Image.fromarray(masked_rgb_full).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
        original_rgb = np.asarray(Image.fromarray(original_rgb_full).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
        hole_mask = (
            np.asarray(
                Image.fromarray((hole_mask_full.astype(np.uint8) * 255)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
            )
            > 0
        )
        hole_mask = expand_hole_mask_for_fill(hole_mask, iterations=2)
        hole_mask = refine_hole_mask_contour(hole_mask)

        filled_base = inpainter.fill(masked_rgb, hole_mask)
        edited_base = original_rgb.copy()
        edited_base[hole_mask] = filled_base[hole_mask]
        poisson_result = edited_base.copy()
        for _ in range(max(1, int(args.passes))):
            poisson_result = apply_edge_poisson(original_rgb, poisson_result, hole_mask)
        panel = make_panel(
            masked_rgb,
            edited_base,
            poisson_result,
            title=f"frame={frame_idx:03d} cam01-12 edge poisson x{max(1, int(args.passes))}",
        )
        Image.fromarray(panel).save(out_dir / f"frame{frame_idx:03d}_panel.png")
        print(frame_idx)


if __name__ == "__main__":
    main()
