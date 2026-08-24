from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr
from tqdm import tqdm

PROJECT_ROOT = Path("/home/ser/Wav2vec2.0")
SKINFILL_CODE = PROJECT_ROOT / "0506_image_editing/fast_coherence_transport/skinfill_only/code"
if str(SKINFILL_CODE) not in sys.path:
    sys.path.insert(0, str(SKINFILL_CODE))

from coherence_transport_inpainter import (  # noqa: E402
    CoherenceTransportInpainter,
    build_roi_lookup,
    expand_hole_mask_for_fill,
    extract_precise_hole_mask,
    find_coord_meta,
    load_rgb,
    masked_frame_lookup,
    refine_hole_mask_contour,
    sorted_masked_frames,
)

EXPERIMENT_ROOT = PROJECT_ROOT / "0506_image_editing/fast_coherence_transport/lockedrange_roi_poisson_video_o6_i2"
OUT_DIR = EXPERIMENT_ROOT / "outputs/v3_video_lockedrange_roi_poisson_s110_o6_i2"
FRAMES_DIR = OUT_DIR / "frames"
DEFAULT_PRED_ROI = PROJECT_ROOT / "0409_roionly_quality_plus/compare_ref144_vs_ref192/P8_101_from_P1_33/ref144_out144/P8_101_roionly/pred_roi.npy"
GEOM81_NPY = PROJECT_ROOT / "0409_roionly_quality_plus/fresh_compare_for_user/P8_101_from_P1_33/pred_geometry81_sequence.npy"
DEFAULT_WAV = PROJECT_ROOT / "data/raw/audio/P1_16khz/P1_033.wav"
BASE_VIDEO_ID = "P8_101"
IMAGE_SIZE = 192
FPS = 29.97
SCALE = 1.10
OUTER_LIP_ORDER = [0, 4, 5, 6, 20, 7, 17, 15, 19, 12, 3, 30, 37, 33, 35, 25, 38, 24, 23, 22]


def transform_points_to_canvas(points: np.ndarray, canvas_size: int, margin: int = 14) -> np.ndarray:
    min_xy = points.min(axis=0)
    max_xy = points.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-6)
    scale = min((canvas_size - 2 * margin) / span[0], (canvas_size - 2 * margin) / span[1])
    centered = points - (min_xy + max_xy) / 2.0
    transformed = centered * scale
    transformed[:, 0] += canvas_size / 2.0
    transformed[:, 1] += canvas_size / 2.0
    return transformed


def reflect_point_across_line(point: np.ndarray, line_a: np.ndarray, line_b: np.ndarray) -> np.ndarray:
    ab = line_b - line_a
    denom = float(np.dot(ab, ab))
    if denom < 1e-8:
        return point.copy()
    t = float(np.dot(point - line_a, ab) / denom)
    foot = line_a + t * ab
    return (2.0 * foot - point).astype(np.float32)


def build_locked_mask(points40: np.ndarray, roi_shape: tuple[int, int], scale: float = SCALE) -> np.ndarray:
    canvas_pts = transform_points_to_canvas(points40, roi_shape[0])
    outer = canvas_pts[OUTER_LIP_ORDER].astype(np.float32).copy()
    outer[0] = reflect_point_across_line(canvas_pts[0], canvas_pts[4], canvas_pts[22])
    center = outer.mean(axis=0, keepdims=True)
    poly = center + (outer - center) * float(scale)
    poly_i = np.round(poly).astype(np.int32)
    mask = np.zeros(roi_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [poly_i], 255)
    return mask > 0


def roi_bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        h, w = mask.shape
        return 0, 0, h, w
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def trim_roi_top_bottom(pred_roi: np.ndarray, roi_mask: np.ndarray, top: int = 3, bottom: int = 3) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    y0, x0, y1, x1 = roi_bbox_from_mask(roi_mask)
    y0 = min(max(0, y0 + top), pred_roi.shape[0] - 1)
    y1 = max(y0 + 1, min(pred_roi.shape[0], y1 - bottom))
    return pred_roi[y0:y1, x0:x1], roi_mask[y0:y1, x0:x1], (y0, x0, y1, x1)


def compute_fit_scale(roi_mask: np.ndarray, hole_mask: np.ndarray) -> tuple[float, tuple[int, int, int, int]]:
    ry0, rx0, ry1, rx1 = roi_bbox_from_mask(roi_mask)
    hy0, hx0, hy1, hx1 = roi_bbox_from_mask(hole_mask)
    roi_h = max(1, ry1 - ry0)
    roi_w = max(1, rx1 - rx0)
    hole_h = max(1, hy1 - hy0)
    hole_w = max(1, hx1 - hx0)
    scale = min(hole_h / roi_h, hole_w / roi_w)
    return float(scale), (hy0, hx0, hy1, hx1)


def resize_roi_patch(pred_roi: np.ndarray, roi_mask: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    ph, pw = pred_roi.shape[:2]
    nh = max(1, int(round(ph * scale)))
    nw = max(1, int(round(pw * scale)))
    patch_resized = np.asarray(Image.fromarray(pred_roi).resize((nw, nh), Image.Resampling.BICUBIC))
    mask_resized = np.asarray(Image.fromarray((roi_mask.astype(np.uint8) * 255)).resize((nw, nh), Image.Resampling.NEAREST)) > 0
    return patch_resized, mask_resized


def place_roi_center(canvas: np.ndarray, pred_roi: np.ndarray, roi_mask: np.ndarray, hole_bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    out = canvas.copy()
    placed_mask = np.zeros(canvas.shape[:2], dtype=bool)
    ry0, rx0, ry1, rx1 = roi_bbox_from_mask(roi_mask)
    hy0, hx0, hy1, hx1 = hole_bbox
    roi_cy = (ry0 + ry1) * 0.5
    roi_cx = (rx0 + rx1) * 0.5
    hole_cy = (hy0 + hy1) * 0.5
    hole_cx = (hx0 + hx1) * 0.5
    top = int(round(hole_cy - roi_cy))
    left = int(round(hole_cx - roi_cx))

    ph, pw = pred_roi.shape[:2]
    y0 = max(0, top)
    x0 = max(0, left)
    y1 = min(out.shape[0], top + ph)
    x1 = min(out.shape[1], left + pw)
    if y1 <= y0 or x1 <= x0:
        return out, placed_mask

    sy0 = y0 - top
    sx0 = x0 - left
    sy1 = sy0 + (y1 - y0)
    sx1 = sx0 + (x1 - x0)
    patch = pred_roi[sy0:sy1, sx0:sx1]
    patch_mask = roi_mask[sy0:sy1, sx0:sx1]
    region = out[y0:y1, x0:x1]
    region[patch_mask] = patch[patch_mask]
    out[y0:y1, x0:x1] = region
    placed_mask[y0:y1, x0:x1] = patch_mask
    return out, placed_mask


def place_mask_center(mask: np.ndarray, target_shape: tuple[int, int], hole_bbox: tuple[int, int, int, int]) -> np.ndarray:
    out = np.zeros(target_shape, dtype=bool)
    ry0, rx0, ry1, rx1 = roi_bbox_from_mask(mask)
    hy0, hx0, hy1, hx1 = hole_bbox
    roi_cy = (ry0 + ry1) * 0.5
    roi_cx = (rx0 + rx1) * 0.5
    hole_cy = (hy0 + hy1) * 0.5
    hole_cx = (hx0 + hx1) * 0.5
    top = int(round(hole_cy - roi_cy))
    left = int(round(hole_cx - roi_cx))

    ph, pw = mask.shape
    y0 = max(0, top)
    x0 = max(0, left)
    y1 = min(out.shape[0], top + ph)
    x1 = min(out.shape[1], left + pw)
    if y1 <= y0 or x1 <= x0:
        return out
    sy0 = y0 - top
    sx0 = x0 - left
    sy1 = sy0 + (y1 - y0)
    sx1 = sx0 + (x1 - x0)
    out[y0:y1, x0:x1] = mask[sy0:sy1, sx0:sx1]
    return out


def build_edge_band(mask: np.ndarray, inner_px: float = 2.0, outer_px: float = 6.0) -> np.ndarray:
    inner_dist = distance_transform_edt(mask).astype(np.float32)
    outer_dist = distance_transform_edt(~mask).astype(np.float32)
    inner_band = mask & (inner_dist <= inner_px)
    outer_band = (~mask) & (outer_dist <= outer_px)
    return inner_band | outer_band


def poisson_blend(source: np.ndarray, target: np.ndarray, mask: np.ndarray, solver_iter: int = 2000) -> np.ndarray:
    h, w = mask.shape
    idx_map = -np.ones((h, w), dtype=np.int32)
    ys, xs = np.where(mask)
    for i, (y, x) in enumerate(zip(ys, xs)):
        idx_map[y, x] = i
    n = len(ys)
    if n == 0:
        return target.copy()

    result = target.astype(np.float64).copy()
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for ch in range(3):
        A = lil_matrix((n, n), dtype=np.float64)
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
                rhs += src[y, x] - src[ny, nx]
                if mask[ny, nx]:
                    A[row, idx_map[ny, nx]] = -1.0
                else:
                    rhs += dst[ny, nx]
            b[row] = rhs
        sol = lsqr(A.tocsr(), b, atol=1e-6, btol=1e-6, iter_lim=max(int(solver_iter), n * 4))[0]
        channel = result[:, :, ch]
        channel[ys, xs] = np.clip(sol, 0, 255)
        result[:, :, ch] = channel
    return np.clip(result, 0, 255).astype(np.uint8)


def mux_audio(silent_mp4: Path, wav_path: Path, out_mp4: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(silent_mp4),
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    pred_roi_seq = np.load(DEFAULT_PRED_ROI).astype(np.uint8)
    geom81 = np.load(GEOM81_NPY).astype(np.float32)
    base_frames = sorted_masked_frames(PROJECT_ROOT / "data/processed/masked_landmark", BASE_VIDEO_ID)
    frame_lookup = masked_frame_lookup(PROJECT_ROOT / "data/processed/masked_landmark", BASE_VIDEO_ID)
    coord_info = find_coord_meta(PROJECT_ROOT / "mask_coordinates", BASE_VIDEO_ID)
    if coord_info is None:
        raise FileNotFoundError("mask_coordinates not found")
    meta_path, rois = coord_info
    roi_lookup = build_roi_lookup(meta_path, rois)

    silent_mp4 = OUT_DIR / f"{BASE_VIDEO_ID}_lockedrange_roi_poisson_s110_o6_i2_silent.mp4"
    audio_mp4 = OUT_DIR / f"{BASE_VIDEO_ID}_lockedrange_roi_poisson_s110_o6_i2_with_audio.mp4"
    writer = cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(FPS), (IMAGE_SIZE, IMAGE_SIZE))

    inpainter = CoherenceTransportInpainter()
    total = len(pred_roi_seq)
    for frame_idx in tqdm(range(total), desc="render-video-s110-o6-i2"):
        masked_path = frame_lookup.get(frame_idx)
        if masked_path is None:
            if 0 <= frame_idx < len(base_frames):
                masked_path = base_frames[frame_idx]
            else:
                break
        frame_key = masked_path.stem[:-5] if masked_path.stem.endswith("_mask") else masked_path.stem
        roi_ids = roi_lookup.get(frame_key, [])
        if not roi_ids:
            continue

        masked_rgb_full = load_rgb(masked_path)
        original_rgb_full = load_rgb(PROJECT_ROOT / "data/processed/masked_landmark" / BASE_VIDEO_ID / "original" / masked_path.name)
        hole_mask_full = extract_precise_hole_mask(masked_rgb_full, rois[roi_ids[0]])

        masked_rgb = np.asarray(Image.fromarray(masked_rgb_full).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
        original_rgb = np.asarray(Image.fromarray(original_rgb_full).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
        hole_mask = np.asarray(Image.fromarray((hole_mask_full.astype(np.uint8) * 255)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)) > 0
        hole_mask = expand_hole_mask_for_fill(hole_mask, iterations=2)
        hole_mask = refine_hole_mask_contour(hole_mask)

        filled_base = inpainter.fill(masked_rgb, hole_mask)
        edited_base = original_rgb.copy()
        edited_base[hole_mask] = filled_base[hole_mask]

        pred_roi = pred_roi_seq[frame_idx]
        roi_mask = pred_roi.max(axis=2) > 12
        trimmed_roi, trimmed_roi_mask, _trim_box = trim_roi_top_bottom(pred_roi, roi_mask, top=3, bottom=3)
        fit_scale, hole_bbox = compute_fit_scale(trimmed_roi_mask, hole_mask)
        scaled_roi, scaled_roi_mask = resize_roi_patch(trimmed_roi, trimmed_roi_mask, fit_scale)
        roi_paste, _placed_roi_mask = place_roi_center(edited_base, scaled_roi, scaled_roi_mask, hole_bbox)

        points40 = geom81[frame_idx, :80].reshape(40, 2)
        locked_mask_full = build_locked_mask(points40, pred_roi.shape[:2], scale=SCALE)
        locked_mask = locked_mask_full[_trim_box[0]:_trim_box[2], _trim_box[1]:_trim_box[3]]
        if locked_mask.shape[:2] != trimmed_roi.shape[:2]:
            new_size = (trimmed_roi.shape[1], trimmed_roi.shape[0])
            locked_mask = np.asarray(Image.fromarray((locked_mask.astype(np.uint8) * 255)).resize(new_size, Image.Resampling.NEAREST)) > 0
        scaled_locked_mask = np.asarray(
            Image.fromarray((locked_mask.astype(np.uint8) * 255)).resize(
                (scaled_roi.shape[1], scaled_roi.shape[0]), Image.Resampling.NEAREST
            )
        ) > 0
        placed_locked_mask = place_mask_center(scaled_locked_mask, hole_mask.shape, hole_bbox)

        lockedrange_paste = edited_base.copy()
        lockedrange_paste[placed_locked_mask] = roi_paste[placed_locked_mask]
        poisson_mask = build_edge_band(placed_locked_mask, inner_px=2.0, outer_px=6.0)
        final_rgb = poisson_blend(source=edited_base, target=lockedrange_paste, mask=poisson_mask, solver_iter=2000)

        Image.fromarray(final_rgb).save(FRAMES_DIR / f"{frame_idx:04d}.png")
        writer.write(cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))

    writer.release()

    if DEFAULT_WAV.exists():
        mux_audio(silent_mp4, DEFAULT_WAV, audio_mp4)

    summary = {
        "base_video_id": BASE_VIDEO_ID,
        "pred_roi_npy": str(DEFAULT_PRED_ROI),
        "geometry81_npy": str(GEOM81_NPY),
        "wav_path": str(DEFAULT_WAV) if DEFAULT_WAV.exists() else None,
        "frames": int(total),
        "fps": float(FPS),
        "scale": float(SCALE),
        "outer_px": 6,
        "inner_px": 2,
        "roi_scaling": True,
        "frames_dir": str(FRAMES_DIR),
        "silent_mp4": str(silent_mp4),
        "audio_mp4": str(audio_mp4) if DEFAULT_WAV.exists() else None,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
