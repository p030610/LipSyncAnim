from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "0406_face") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "0406_face"))

from infer_face_from_roionly import sorted_masked_frames
from multimodal_embedding.fullface_compositor_utils import load_rgb
from precompute_training_assets import (
    build_cross_boundary_edge_ring,
    build_roi_lookup,
    extract_precise_hole_mask,
    find_coord_meta,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Poisson blend on edge ring only.")
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--frame-idx", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-side", type=int, default=192)
    parser.add_argument("--inward-px", type=int, default=4)
    parser.add_argument("--outward-px", type=int, default=6)
    parser.add_argument("--mode", type=str, default="seamless", choices=["seamless", "mixed"])
    parser.add_argument("--solver-iter", type=int, default=2000)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--btol", type=float, default=1e-6)
    parser.add_argument("--passes", type=int, default=1)
    return parser.parse_args()


def build_direct_paste(original: np.ndarray, pred_roi: np.ndarray, roi_mask: np.ndarray, cx: int, cy: int) -> np.ndarray:
    out = original.copy()
    rh, rw = pred_roi.shape[:2]
    x0 = cx - rh // 2
    y0 = cy - rw // 2
    x1 = x0 + rh
    y1 = y0 + rw
    xx0 = max(0, x0)
    yy0 = max(0, y0)
    xx1 = min(out.shape[0], x1)
    yy1 = min(out.shape[1], y1)
    if xx1 <= xx0 or yy1 <= yy0:
        return out
    sx0 = xx0 - x0
    sy0 = yy0 - y0
    sx1 = sx0 + (xx1 - xx0)
    sy1 = sy0 + (yy1 - yy0)
    patch = pred_roi[sx0:sx1, sy0:sy1]
    patch_mask = roi_mask[sx0:sx1, sy0:sy1]
    region = out[xx0:xx1, yy0:yy1]
    region[patch_mask] = patch[patch_mask]
    out[xx0:xx1, yy0:yy1] = region
    return out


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


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    coord_info = find_coord_meta(PROJECT_ROOT / "mask_coordinates", "P8_101")
    if coord_info is None:
        raise FileNotFoundError("mask_coordinates for P8_101 not found")
    meta_path, rois = coord_info
    roi_lookup = build_roi_lookup(meta_path, rois)
    base_frames = sorted_masked_frames(PROJECT_ROOT / "data/processed/masked_landmark", "P8_101")
    masked_path = base_frames[int(args.frame_idx)]
    frame_key = masked_path.stem[:-5] if masked_path.stem.endswith("_mask") else masked_path.stem
    roi_ids = roi_lookup.get(frame_key, [])
    if not roi_ids:
        raise KeyError(f"No roi id for {frame_key}")

    masked_rgb = load_rgb(masked_path)
    original_full = load_rgb(PROJECT_ROOT / "data/processed/masked_landmark" / "P8_101" / "original" / masked_path.name)
    hole_mask = extract_precise_hole_mask(masked_rgb, rois[roi_ids[0]])

    ys, xs = np.where(hole_mask)
    cx = float((ys.min() + ys.max() + 1) * 0.5)
    cy = float((xs.min() + xs.max() + 1) * 0.5)
    target_side = int(args.target_side)
    oh, ow = original_full.shape[:2]
    original = np.asarray(Image.fromarray(original_full).resize((target_side, target_side), Image.Resampling.BICUBIC))
    cx = int(round(cx * (target_side / oh)))
    cy = int(round(cy * (target_side / ow)))
    hole_resized = np.asarray(
        Image.fromarray(hole_mask.astype(np.uint8) * 255).resize((target_side, target_side), Image.Resampling.NEAREST)
    ) > 0
    edge_ring = build_cross_boundary_edge_ring(
        hole_resized, inward_px=int(args.inward_px), outward_px=int(args.outward_px)
    )

    pred_roi = np.load(
        args.result_root / "stage2_roionly" / "stage3_roionly" / "P8_101_roionly" / "pred_roi.npy"
    ).astype(np.uint8)[int(args.frame_idx)]
    roi_mask = pred_roi.max(axis=2) > 12
    direct_paste = build_direct_paste(original, pred_roi, roi_mask, cx, cy)

    source_preview = np.full_like(original, 18)
    source_preview[edge_ring] = original[edge_ring]
    pass_outputs: list[np.ndarray] = []
    current = direct_paste.copy()
    for _ in range(max(1, int(args.passes))):
        current = poisson_blend(
            source=original,
            target=current,
            mask=edge_ring,
            mode=str(args.mode),
            solver_iter=int(args.solver_iter),
            atol=float(args.atol),
            btol=float(args.btol),
        )
        pass_outputs.append(current.copy())
    poisson = current

    Image.fromarray(original).save(args.out_dir / "original.png")
    Image.fromarray(direct_paste).save(args.out_dir / "direct_paste.png")
    Image.fromarray(source_preview).save(args.out_dir / "edge_ring_source.png")
    Image.fromarray((edge_ring.astype(np.uint8) * 255)).save(args.out_dir / "edge_ring_mask.png")
    Image.fromarray(poisson).save(args.out_dir / "poisson_edge_ring_blend.png")
    for i, img in enumerate(pass_outputs, start=1):
        Image.fromarray(img).save(args.out_dir / f"poisson_pass_{i}.png")

    w = h = target_side
    margin = 16
    header = 40
    labels = ["original", "direct paste", "edge source"] + [f"pass {i}" for i in range(1, len(pass_outputs) + 1)]
    panels = [original, direct_paste, source_preview] + pass_outputs
    sheet = Image.new("RGB", (w * len(panels) + margin * (len(panels) + 1), h + header + margin * 2), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (margin, 10),
        f"{args.result_root.name} frame={args.frame_idx} mode={args.mode} passes={int(args.passes)}",
        fill=(235, 235, 235),
    )
    for i, panel in enumerate(panels):
        x = margin + i * (w + margin)
        sheet.paste(Image.fromarray(panel), (x, header + margin))
        draw.text((x, header - 18), labels[i], fill=(220, 220, 220))
    sheet.save(args.out_dir / "contact_sheet.png")

    payload = {
        "result_root": str(args.result_root),
        "frame_idx": int(args.frame_idx),
        "mode": str(args.mode),
        "passes": int(args.passes),
        "solver_iter": int(args.solver_iter),
        "atol": float(args.atol),
        "btol": float(args.btol),
        "center_x": int(cx),
        "center_y": int(cy),
        "original_png": str(args.out_dir / "original.png"),
        "direct_paste_png": str(args.out_dir / "direct_paste.png"),
        "edge_ring_source_png": str(args.out_dir / "edge_ring_source.png"),
        "edge_ring_mask_png": str(args.out_dir / "edge_ring_mask.png"),
        "poisson_edge_ring_blend_png": str(args.out_dir / "poisson_edge_ring_blend.png"),
        "contact_sheet": str(args.out_dir / "contact_sheet.png"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
