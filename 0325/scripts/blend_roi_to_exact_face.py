from __future__ import annotations

import argparse
import json
import re
import tempfile
import subprocess
from pathlib import Path

import cv2
import numpy as np


FRAME_RE = re.compile(r"crop_f(?P<frame>\d+)_p\d+_(?P<kind>mask|roi)\.(jpg|png)$", re.IGNORECASE)


def parse_frame_idx(path: Path) -> int | None:
    match = FRAME_RE.match(path.name)
    if match is None:
        return None
    return int(match.group("frame"))


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def sorted_frame_paths(frame_dir: Path, suffix_kind: str) -> list[Path]:
    paths = []
    for path in frame_dir.glob("*.jpg"):
        frame_idx = parse_frame_idx(path)
        if frame_idx is None:
            continue
        if not path.stem.lower().endswith(f"_{suffix_kind}"):
            continue
        paths.append(path)
    return sorted(paths, key=lambda p: (parse_frame_idx(p), p.name))


def build_roi_image_map(roi_dir: Path) -> dict[int, Path]:
    mapping: dict[int, Path] = {}
    for path in list(roi_dir.glob("*.jpg")) + list(roi_dir.glob("*.png")):
        frame_idx = parse_frame_idx(path)
        if frame_idx is not None:
            mapping[frame_idx] = path
    return mapping


def load_roi_npy(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 4:
        raise ValueError(f"Expected ROI npy with 4 dims, got {arr.shape}")
    if arr.shape[1] == 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    arr = arr.astype(np.float32)
    if arr.max() <= 1.5:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def resample_paths(paths: list[Path], target_len: int) -> tuple[list[Path], list[int]]:
    if target_len <= 0:
        return [], []
    if not paths:
        raise ValueError("Cannot resample an empty path list")
    if target_len == 1:
        return [paths[0]], [0]
    indices = np.rint(np.linspace(0, len(paths) - 1, target_len)).astype(np.int64)
    indices = np.clip(indices, 0, len(paths) - 1)
    return [paths[int(i)] for i in indices], [int(i) for i in indices]


def load_roi_sequence(args: argparse.Namespace, frame_ids: list[int], roi_npy_arr: np.ndarray | None = None) -> list[np.ndarray]:
    if args.roi_npy is not None:
        arr = roi_npy_arr if roi_npy_arr is not None else load_roi_npy(args.roi_npy)
        if len(arr) < len(frame_ids):
            raise ValueError(f"ROI npy has {len(arr)} frames, but face sequence has {len(frame_ids)} frames")
        return [arr[i] for i in range(len(frame_ids))]

    if args.roi_dir is None:
        raise ValueError("Provide either --roi-npy or --roi-dir")
    roi_map = build_roi_image_map(args.roi_dir)
    rois: list[np.ndarray] = []
    missing: list[int] = []
    for frame_idx in frame_ids:
        path = roi_map.get(frame_idx)
        if path is None:
            missing.append(frame_idx)
            continue
        rois.append(load_rgb(path))
    if missing:
        raise FileNotFoundError(f"Missing ROI images for frame ids: {missing[:10]} ... total={len(missing)}")
    return rois


def extract_dark_hole_mask(masked_rgb: np.ndarray, threshold: int, min_area: int) -> np.ndarray:
    gray = cv2.cvtColor(masked_rgb, cv2.COLOR_RGB2GRAY)
    dark = (gray <= int(threshold)).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    best_idx = -1
    best_area = 0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < int(min_area):
            continue
        if area > best_area:
            best_idx = idx
            best_area = area
    if best_idx < 0:
        raise RuntimeError("Failed to find a dark mouth hole in masked frame")
    mask = (labels == best_idx).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    nz = cv2.findNonZero(mask.astype(np.uint8))
    if nz is None:
        raise RuntimeError("Mask is empty")
    x, y, w, h = cv2.boundingRect(nz)
    return int(x), int(y), int(w), int(h)


def clamp_bbox_to_shape(bbox: tuple[int, int, int, int], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    img_h, img_w = shape
    x, y, w, h = bbox
    x = int(np.clip(x, 0, max(0, img_w - 1)))
    y = int(np.clip(y, 0, max(0, img_h - 1)))
    w = int(np.clip(w, 1, max(1, img_w - x)))
    h = int(np.clip(h, 1, max(1, img_h - y)))
    return x, y, w, h


def expand_bbox(
    bbox: tuple[int, int, int, int],
    scale: float,
    shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    if scale <= 1.0:
        return clamp_bbox_to_shape(bbox, shape)
    x, y, w, h = bbox
    cx = x + w * 0.5
    cy = y + h * 0.5
    nw = max(1.0, w * float(scale))
    nh = max(1.0, h * float(scale))
    out = (int(round(cx - nw * 0.5)), int(round(cy - nh * 0.5)), int(round(nw)), int(round(nh)))
    return clamp_bbox_to_shape(out, shape)


def union_bbox(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0 = min(ax, bx)
    y0 = min(ay, by)
    x1 = max(ax + aw, bx + bw)
    y1 = max(ay + ah, by + bh)
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def smooth_bboxes(
    bboxes: list[tuple[int, int, int, int]],
    shapes: list[tuple[int, int]],
    window: int,
) -> list[tuple[int, int, int, int]]:
    window = int(window)
    if window <= 1 or len(bboxes) <= 2:
        return bboxes
    if window % 2 == 0:
        window += 1

    norm = []
    for (x, y, w, h), (img_h, img_w) in zip(bboxes, shapes):
        norm.append([x / img_w, y / img_h, w / img_w, h / img_h])
    arr = np.asarray(norm, dtype=np.float32)
    pad = window // 2
    padded = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones((window,), dtype=np.float32) / float(window)
    smoothed = np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(4)], axis=1)

    out = []
    for row, shape in zip(smoothed, shapes):
        img_h, img_w = shape
        x = int(round(row[0] * img_w))
        y = int(round(row[1] * img_h))
        w = int(round(row[2] * img_w))
        h = int(round(row[3] * img_h))
        out.append(clamp_bbox_to_shape((x, y, max(1, w), max(1, h)), shape))
    return out


def fit_roi_to_box(roi_rgb: np.ndarray, width: int, height: int, fit_mode: str) -> np.ndarray:
    width = max(1, int(width))
    height = max(1, int(height))
    src_h, src_w = roi_rgb.shape[:2]

    if fit_mode == "stretch":
        return cv2.resize(roi_rgb, (width, height), interpolation=cv2.INTER_CUBIC)

    if fit_mode == "keep_aspect_pad":
        scale = min(width / max(1, src_w), height / max(1, src_h))
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        resized = cv2.resize(roi_rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        left = max(0, (width - new_w) // 2)
        right = max(0, width - new_w - left)
        top = max(0, (height - new_h) // 2)
        bottom = max(0, height - new_h - top)
        return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_REPLICATE)

    if fit_mode == "keep_aspect_crop":
        scale = max(width / max(1, src_w), height / max(1, src_h))
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        resized = cv2.resize(roi_rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        x0 = max(0, (new_w - width) // 2)
        y0 = max(0, (new_h - height) // 2)
        return resized[y0 : y0 + height, x0 : x0 + width]

    raise ValueError(f"Unsupported ROI fit mode: {fit_mode}")


def paste_roi_to_hole_canvas(
    original: np.ndarray,
    roi_rgb: np.ndarray,
    hole_mask: np.ndarray,
    placement_bbox: tuple[int, int, int, int] | None = None,
    fit_mode: str = "stretch",
) -> tuple[np.ndarray, np.ndarray]:
    x, y, w, h = placement_bbox if placement_bbox is not None else bbox_from_mask(hole_mask)
    x, y, w, h = clamp_bbox_to_shape((x, y, w, h), original.shape[:2])
    resized = fit_roi_to_box(roi_rgb, w, h, fit_mode=fit_mode)
    fg = original.copy()
    local_mask = hole_mask[y : y + h, x : x + w].astype(bool)
    patch = fg[y : y + h, x : x + w]
    patch[local_mask] = resized[local_mask]
    fg[y : y + h, x : x + w] = patch
    return fg, resized


def color_match_inside_mask(fg: np.ndarray, bg: np.ndarray, mask: np.ndarray, radius: int) -> np.ndarray:
    radius = max(1, int(radius))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    mask_u8 = mask.astype(np.uint8)
    eroded = cv2.erode(mask_u8, kernel)
    dilated = cv2.dilate(mask_u8, kernel)
    inner_ring = (mask_u8 > 0) & (eroded == 0)
    outer_ring = (dilated > 0) & (mask_u8 == 0)
    if inner_ring.sum() < 16 or outer_ring.sum() < 16:
        return fg
    src = fg[inner_ring].astype(np.float32)
    tgt = bg[outer_ring].astype(np.float32)
    src_mean = src.mean(axis=0)
    src_std = src.std(axis=0) + 1e-6
    tgt_mean = tgt.mean(axis=0)
    tgt_std = tgt.std(axis=0) + 1e-6
    out = fg.astype(np.float32).copy()
    pixels = out[mask_u8 > 0]
    pixels = (pixels - src_mean) / src_std * tgt_std + tgt_mean
    out[mask_u8 > 0] = np.clip(pixels, 0, 255)
    return out.astype(np.uint8)


def safe_color_match_inside_mask(
    fg: np.ndarray,
    bg: np.ndarray,
    mask: np.ndarray,
    radius: int,
    gain_min: float,
    gain_max: float,
    shift_limit: float,
    strength: float,
) -> np.ndarray:
    radius = max(1, int(radius))
    gain_min = float(gain_min)
    gain_max = max(gain_min, float(gain_max))
    shift_limit = max(0.0, float(shift_limit))
    strength = float(np.clip(strength, 0.0, 1.0))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    mask_u8 = mask.astype(np.uint8)
    eroded = cv2.erode(mask_u8, kernel)
    dilated = cv2.dilate(mask_u8, kernel)
    inner_ring = (mask_u8 > 0) & (eroded == 0)
    outer_ring = (dilated > 0) & (mask_u8 == 0)
    if inner_ring.sum() < 16 or outer_ring.sum() < 16:
        return fg

    src = fg[inner_ring].astype(np.float32)
    tgt = bg[outer_ring].astype(np.float32)
    src_mean = src.mean(axis=0)
    src_std = src.std(axis=0) + 1e-6
    tgt_mean = tgt.mean(axis=0)
    tgt_std = tgt.std(axis=0) + 1e-6

    gain = np.clip(tgt_std / src_std, gain_min, gain_max)
    shift = np.clip(tgt_mean - src_mean, -shift_limit, shift_limit)

    out = fg.astype(np.float32).copy()
    pixels = out[mask_u8 > 0]
    matched = (pixels - src_mean) * gain + src_mean + shift
    pixels = pixels * (1.0 - strength) + matched * strength
    out[mask_u8 > 0] = np.clip(pixels, 0, 255)
    return out.astype(np.uint8)


def build_soft_alpha(mask: np.ndarray, radius: int) -> np.ndarray:
    radius = max(1, int(radius))
    mask_f = mask.astype(np.float32)
    kernel = radius * 2 + 1
    alpha = cv2.GaussianBlur(mask_f, (kernel, kernel), sigmaX=radius / 2.0)
    max_val = float(alpha.max())
    if max_val > 1e-6:
        alpha = alpha / max_val
    return np.clip(alpha[..., None], 0.0, 1.0)


def alpha_blend(fg: np.ndarray, bg: np.ndarray, mask: np.ndarray, radius: int) -> np.ndarray:
    alpha = build_soft_alpha(mask, radius)
    out = fg.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def laplacian_blend(fg: np.ndarray, bg: np.ndarray, mask: np.ndarray, radius: int, levels: int) -> np.ndarray:
    levels = max(1, int(levels))
    alpha = build_soft_alpha(mask, radius).astype(np.float32)
    fg_f = fg.astype(np.float32)
    bg_f = bg.astype(np.float32)

    gp_alpha = [alpha]
    gp_fg = [fg_f]
    gp_bg = [bg_f]
    for _ in range(levels):
        gp_alpha.append(cv2.pyrDown(gp_alpha[-1]))
        gp_fg.append(cv2.pyrDown(gp_fg[-1]))
        gp_bg.append(cv2.pyrDown(gp_bg[-1]))

    lp_fg = []
    lp_bg = []
    for i in range(levels):
        size = (gp_fg[i].shape[1], gp_fg[i].shape[0])
        lp_fg.append(gp_fg[i] - cv2.pyrUp(gp_fg[i + 1], dstsize=size))
        lp_bg.append(gp_bg[i] - cv2.pyrUp(gp_bg[i + 1], dstsize=size))
    lp_fg.append(gp_fg[-1])
    lp_bg.append(gp_bg[-1])

    blended_pyr = []
    for la, lf, lb in zip(gp_alpha, lp_fg, lp_bg):
        if la.ndim == 2:
            la = la[..., None]
        blended_pyr.append(lf * la + lb * (1.0 - la))

    out = blended_pyr[-1]
    for i in range(levels - 1, -1, -1):
        size = (blended_pyr[i].shape[1], blended_pyr[i].shape[0])
        out = cv2.pyrUp(out, dstsize=size) + blended_pyr[i]
    return np.clip(out, 0, 255).astype(np.uint8)


def seamless_blend(fg: np.ndarray, bg: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x, y, w, h = bbox_from_mask(mask)
    center = (int(x + w / 2), int(y + h / 2))
    mask_u8 = (mask.astype(np.uint8) * 255)
    try:
        bgr_src = cv2.cvtColor(fg, cv2.COLOR_RGB2BGR)
        bgr_dst = cv2.cvtColor(bg, cv2.COLOR_RGB2BGR)
        cloned = cv2.seamlessClone(bgr_src, bgr_dst, mask_u8, center, cv2.MIXED_CLONE)
        return cv2.cvtColor(cloned, cv2.COLOR_BGR2RGB)
    except cv2.error:
        return alpha_blend(fg, bg, mask, radius=9)


def put_label(rgb: np.ndarray, label: str) -> np.ndarray:
    out = rgb.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def write_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    pad_h = h + (h % 2)
    pad_w = w + (w % 2)
    with tempfile.TemporaryDirectory(prefix="exact_face_blend_frames_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        for idx, frame in enumerate(frames):
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_CUBIC)
            if pad_h != h or pad_w != w:
                padded = np.zeros((pad_h, pad_w, 3), dtype=np.uint8)
                padded[:h, :w] = frame
                if pad_h != h:
                    padded[h:, :w] = frame[-1:, :, :]
                if pad_w != w:
                    padded[:, w:] = padded[:, w - 1 : w, :]
                frame = padded
            cv2.imwrite(str(tmp_dir / f"frame_{idx:06d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-framerate",
                str(float(fps)),
                "-i",
                str(tmp_dir / "frame_%06d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            check=True,
        )


def mux_audio(silent_mp4: Path, wav_path: Path, out_mp4: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(silent_mp4),
            "-i",
            str(wav_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blend generated ROI frames into exact masked face holes.")
    parser.add_argument("--video-id", type=str, required=True)
    parser.add_argument("--face-root", type=Path, default=Path("data/processed/masked_landmark_out"))
    parser.add_argument("--roi-npy", type=Path, default=None)
    parser.add_argument("--roi-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--method", choices=["alpha", "laplacian", "seamless"], default="laplacian")
    parser.add_argument("--feather-radius", type=int, default=13)
    parser.add_argument("--laplacian-levels", type=int, default=4)
    parser.add_argument("--hole-threshold", type=int, default=8)
    parser.add_argument("--min-hole-area", type=int, default=256)
    parser.add_argument(
        "--roi-fit-mode",
        choices=["stretch", "keep_aspect_pad", "keep_aspect_crop"],
        default="stretch",
        help="How to fit generated square ROI into the face mouth-hole bbox.",
    )
    parser.add_argument(
        "--bbox-smooth-window",
        type=int,
        default=1,
        help="Centered moving-average window for mouth-hole bbox x/y/w/h. <=1 disables smoothing.",
    )
    parser.add_argument(
        "--bbox-expand-scale",
        type=float,
        default=1.0,
        help="Expand placement bbox around its center before fitting ROI. Useful with keep-aspect crop/pad.",
    )
    parser.add_argument(
        "--bbox-contain-mask",
        action="store_true",
        help="Union the smoothed placement bbox with the original mask bbox to avoid uncovered mouth-hole pixels.",
    )
    parser.add_argument("--color-match", action="store_true")
    parser.add_argument("--safe-color-match", action="store_true")
    parser.add_argument("--color-match-gain-min", type=float, default=0.75)
    parser.add_argument("--color-match-gain-max", type=float, default=1.35)
    parser.add_argument("--color-match-shift-limit", type=float, default=24.0)
    parser.add_argument("--color-match-strength", type=float, default=0.45)
    parser.add_argument(
        "--face-length-mode",
        choices=["face", "roi"],
        default="face",
        help="Use native face frame count, or resample face frames to the ROI npy length.",
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--save-compare", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_dir = out_dir / "frames"
    compare_dir = out_dir / "compare_frames"
    if args.save_frames:
        frame_dir.mkdir(parents=True, exist_ok=True)
    if args.save_compare:
        compare_dir.mkdir(parents=True, exist_ok=True)

    face_dir = args.face_root / args.video_id
    masked_paths = sorted_frame_paths(face_dir / "masked", "mask")
    original_dir = face_dir / "original"
    if not masked_paths:
        raise FileNotFoundError(f"No masked frames found under {face_dir / 'masked'}")
    native_face_frame_count = len(masked_paths)

    roi_npy_arr = load_roi_npy(args.roi_npy) if args.roi_npy is not None else None
    face_source_indices = list(range(len(masked_paths)))
    if args.face_length_mode == "roi":
        if roi_npy_arr is None:
            raise ValueError("--face-length-mode roi requires --roi-npy")
        target_len = len(roi_npy_arr)
        if args.max_frames and args.max_frames > 0:
            target_len = min(target_len, int(args.max_frames))
        masked_paths, face_source_indices = resample_paths(masked_paths, target_len)
    elif args.max_frames and args.max_frames > 0:
        masked_paths = masked_paths[: int(args.max_frames)]
        face_source_indices = face_source_indices[: int(args.max_frames)]

    frame_ids = [parse_frame_idx(p) for p in masked_paths]
    if any(x is None for x in frame_ids):
        raise RuntimeError("Failed to parse one or more frame ids")
    frame_ids_i = [int(x) for x in frame_ids if x is not None]
    rois = load_roi_sequence(args, frame_ids_i, roi_npy_arr=roi_npy_arr)

    raw_bboxes: list[tuple[int, int, int, int]] = []
    frame_shapes: list[tuple[int, int]] = []
    if args.bbox_smooth_window > 1 or args.bbox_expand_scale > 1.0 or args.bbox_contain_mask:
        for masked_path in masked_paths:
            masked = load_rgb(masked_path)
            hole_mask = extract_dark_hole_mask(masked, threshold=args.hole_threshold, min_area=args.min_hole_area)
            raw_bboxes.append(bbox_from_mask(hole_mask))
            frame_shapes.append(masked.shape[:2])
    placement_bboxes = smooth_bboxes(raw_bboxes, frame_shapes, args.bbox_smooth_window) if raw_bboxes else []

    out_frames: list[np.ndarray] = []
    compare_frames: list[np.ndarray] = []
    bbox_samples: list[dict[str, int]] = []
    for i, (masked_path, frame_idx, roi) in enumerate(zip(masked_paths, frame_ids_i, rois)):
        original_path = original_dir / masked_path.name
        if not original_path.exists():
            raise FileNotFoundError(f"Missing original frame: {original_path}")
        masked = load_rgb(masked_path)
        original = load_rgb(original_path)
        if masked.shape != original.shape:
            original = cv2.resize(original, (masked.shape[1], masked.shape[0]), interpolation=cv2.INTER_CUBIC)

        hole_mask = extract_dark_hole_mask(masked, threshold=args.hole_threshold, min_area=args.min_hole_area)
        raw_bbox = bbox_from_mask(hole_mask)
        placement_bbox = placement_bboxes[i] if placement_bboxes else raw_bbox
        if args.bbox_contain_mask:
            placement_bbox = union_bbox(placement_bbox, raw_bbox)
        placement_bbox = expand_bbox(placement_bbox, args.bbox_expand_scale, original.shape[:2])

        fg, _ = paste_roi_to_hole_canvas(
            original,
            roi,
            hole_mask,
            placement_bbox=placement_bbox,
            fit_mode=args.roi_fit_mode,
        )
        if args.safe_color_match:
            fg = safe_color_match_inside_mask(
                fg,
                original,
                hole_mask,
                radius=max(3, args.feather_radius // 2),
                gain_min=args.color_match_gain_min,
                gain_max=args.color_match_gain_max,
                shift_limit=args.color_match_shift_limit,
                strength=args.color_match_strength,
            )
        elif args.color_match:
            fg = color_match_inside_mask(fg, original, hole_mask, radius=max(3, args.feather_radius // 2))

        if args.method == "alpha":
            blended = alpha_blend(fg, original, hole_mask, radius=args.feather_radius)
        elif args.method == "laplacian":
            blended = laplacian_blend(
                fg,
                original,
                hole_mask,
                radius=args.feather_radius,
                levels=args.laplacian_levels,
            )
        else:
            blended = seamless_blend(fg, original, hole_mask)

        out_frames.append(blended)
        if args.save_frames:
            cv2.imwrite(str(frame_dir / f"frame_{i:04d}_f{frame_idx}.jpg"), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

        if args.save_compare:
            compare = np.concatenate(
                [
                    put_label(original, f"original f{frame_idx}"),
                    put_label(masked, "masked"),
                    put_label(cv2.resize(roi, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_CUBIC), "ROI resized preview"),
                    put_label(blended, f"{args.method} blend"),
                ],
                axis=1,
            )
            compare_frames.append(compare)
            cv2.imwrite(str(compare_dir / f"compare_{i:04d}_f{frame_idx}.jpg"), cv2.cvtColor(compare, cv2.COLOR_RGB2BGR))

        if len(bbox_samples) < 10:
            x, y, w, h = bbox_from_mask(hole_mask)
            px, py, pw, ph = placement_bbox
            bbox_samples.append(
                {
                    "frame_idx": int(frame_idx),
                    "x": x,
                    "y": y,
                    "width": w,
                    "height": h,
                    "placement_x": px,
                    "placement_y": py,
                    "placement_width": pw,
                    "placement_height": ph,
                }
            )

    silent = out_dir / f"{args.video_id}_{args.method}_blend_silent.mp4"
    write_video(silent, out_frames, fps=args.fps)
    with_audio = None
    if args.wav_path is not None:
        with_audio = out_dir / f"{args.video_id}_{args.method}_blend_with_audio.mp4"
        mux_audio(silent, args.wav_path, with_audio)

    compare_silent = None
    compare_audio = None
    if args.save_compare and compare_frames:
        compare_silent = out_dir / f"{args.video_id}_{args.method}_blend_compare_silent.mp4"
        write_video(compare_silent, compare_frames, fps=args.fps)
        if args.wav_path is not None:
            compare_audio = out_dir / f"{args.video_id}_{args.method}_blend_compare_with_audio.mp4"
            mux_audio(compare_silent, args.wav_path, compare_audio)

    summary = {
        "video_id": args.video_id,
        "face_root": str(args.face_root),
        "roi_npy": None if args.roi_npy is None else str(args.roi_npy),
        "roi_dir": None if args.roi_dir is None else str(args.roi_dir),
        "frames": len(out_frames),
        "native_face_frame_count": int(native_face_frame_count),
        "face_length_mode": str(args.face_length_mode),
        "face_source_indices_sample": face_source_indices[:10],
        "fps": float(args.fps),
        "method": args.method,
        "feather_radius": int(args.feather_radius),
        "laplacian_levels": int(args.laplacian_levels),
        "roi_fit_mode": str(args.roi_fit_mode),
        "bbox_smooth_window": int(args.bbox_smooth_window),
        "bbox_expand_scale": float(args.bbox_expand_scale),
        "bbox_contain_mask": bool(args.bbox_contain_mask),
        "color_match": bool(args.color_match),
        "safe_color_match": bool(args.safe_color_match),
        "color_match_gain_min": float(args.color_match_gain_min),
        "color_match_gain_max": float(args.color_match_gain_max),
        "color_match_shift_limit": float(args.color_match_shift_limit),
        "color_match_strength": float(args.color_match_strength),
        "silent_video": str(silent),
        "audio_video": None if with_audio is None else str(with_audio),
        "compare_silent_video": None if compare_silent is None else str(compare_silent),
        "compare_audio_video": None if compare_audio is None else str(compare_audio),
        "bbox_samples": bbox_samples,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
