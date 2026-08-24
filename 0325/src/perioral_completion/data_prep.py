from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from lipsync_postprocess.masks import bbox_from_mask, expand_bbox, extract_dark_hole_mask
from lipsync_postprocess.parsing import DEFAULT_FACEXFORMER_ROOT, build_face_parser, parse_lip_masks
from lipsync_postprocess.restoration import build_gfpgan, restore_frame_gfpgan


FRAME_RE = re.compile(r"crop_f(?P<frame>\d+)_p\d+_mask\.(jpg|jpeg|png)$", re.IGNORECASE)


def frame_index(path: Path) -> int:
    match = FRAME_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unsupported masked-frame name: {path.name}")
    return int(match.group("frame"))


def sorted_masked_frames(face_root: Path, video_id: str) -> list[Path]:
    directory = face_root / video_id / "masked"
    paths = [path for path in directory.iterdir() if path.is_file() and FRAME_RE.match(path.name)]
    if not paths:
        raise RuntimeError(f"No masked frames in {directory}")
    return sorted(paths, key=lambda path: (frame_index(path), path.name))


def load_roi_sequence(path: Path) -> np.ndarray:
    array = np.load(path).astype(np.float32)
    if array.ndim != 4:
        raise ValueError(f"Expected ROI sequence [T,H,W,3] or [T,3,H,W], got {array.shape}")
    if array.shape[1] == 3:
        array = np.transpose(array, (0, 2, 3, 1))
    if array.shape[-1] != 3:
        raise ValueError(f"Expected RGB channels, got {array.shape}")
    if array.max() <= 1.5:
        array *= 255.0
    return np.clip(array, 0, 255).astype(np.uint8)


def _numeric_key(path: Path) -> tuple[int, str]:
    values = re.findall(r"\d+", path.stem)
    return (int(values[-1]) if values else -1, path.name)


def load_vector_sequence(path: Path, dim: int) -> np.ndarray:
    if path.is_file():
        array = np.load(path).astype(np.float32)
        if array.ndim == 1:
            array = array[None]
    elif path.is_dir():
        files = sorted(path.glob("*.npy"), key=_numeric_key)
        if not files:
            raise RuntimeError(f"No .npy files in {path}")
        array = np.stack([np.load(file).astype(np.float32).reshape(-1)[:dim] for file in files])
    else:
        raise FileNotFoundError(path)
    array = array.reshape(array.shape[0], -1)
    if array.shape[1] < dim:
        raise ValueError(f"Expected at least {dim} values per frame, got {array.shape}")
    return array[:, :dim].astype(np.float32)


def fit_roi_to_box(roi_bgr: np.ndarray, width: int, height: int, mode: str) -> np.ndarray:
    src_h, src_w = roi_bgr.shape[:2]
    width, height = max(1, int(width)), max(1, int(height))
    if mode == "stretch":
        return cv2.resize(roi_bgr, (width, height), interpolation=cv2.INTER_CUBIC)
    if mode == "keep_aspect_pad":
        scale = min(width / src_w, height / src_h)
        resized = cv2.resize(roi_bgr, (max(1, round(src_w * scale)), max(1, round(src_h * scale))), interpolation=cv2.INTER_CUBIC)
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        x = (width - resized.shape[1]) // 2
        y = (height - resized.shape[0]) // 2
        canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        return canvas
    if mode == "keep_aspect_crop":
        scale = max(width / src_w, height / src_h)
        resized = cv2.resize(roi_bgr, (max(1, round(src_w * scale)), max(1, round(src_h * scale))), interpolation=cv2.INTER_CUBIC)
        x = max(0, (resized.shape[1] - width) // 2)
        y = max(0, (resized.shape[0] - height) // 2)
        return resized[y : y + height, x : x + width]
    raise ValueError(f"Unknown ROI fit mode: {mode}")


def place_roi_draft(
    original_bgr: np.ndarray,
    masked_bgr: np.ndarray,
    roi_rgb: np.ndarray,
    fit_mode: str,
    bbox_expand: float,
) -> tuple[np.ndarray, np.ndarray]:
    if masked_bgr.shape[:2] != original_bgr.shape[:2]:
        masked_bgr = cv2.resize(masked_bgr, original_bgr.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    hole = extract_dark_hole_mask(masked_bgr)
    x, y, width, height = expand_bbox(bbox_from_mask(hole), bbox_expand, original_bgr.shape[:2])
    roi_bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
    fitted = fit_roi_to_box(roi_bgr, width, height, fit_mode)
    draft = original_bgr.copy()
    local_mask = hole[y : y + height, x : x + width] > 0
    patch = draft[y : y + height, x : x + width]
    patch[local_mask] = fitted[local_mask]
    draft[y : y + height, x : x + width] = patch
    gate = np.zeros(original_bgr.shape[:2], dtype=np.float32)
    gate[y : y + height, x : x + width] = 1.0
    return draft, gate


def parse_masks_chunked(frames_bgr: list[np.ndarray], parser, batch_size: int) -> list[np.ndarray]:
    result: list[np.ndarray] = []
    for start in range(0, len(frames_bgr), max(1, batch_size)):
        result.extend(parse_lip_masks(frames_bgr[start : start + batch_size], parser))
    return result


def cache_video_samples(
    *,
    face_root: Path,
    video_id: str,
    rois: np.ndarray,
    geometry: np.ndarray,
    pose: np.ndarray,
    output_root: Path,
    split: str,
    lip_parser,
    gfpgan=None,
    parser_batch_size: int = 8,
    roi_fit_mode: str = "keep_aspect_crop",
    bbox_expand: float = 1.0,
    max_frames: int = 0,
) -> list[dict]:
    masked_paths = sorted_masked_frames(face_root, video_id)
    if max_frames > 0:
        count = min(len(masked_paths), int(max_frames))
        counts = {"face": count, "roi": len(rois), "geometry": len(geometry), "pose": len(pose)}
        if any(value < count for value in counts.values()):
            raise ValueError(f"Every source must contain at least {count} frames: {counts}")
    else:
        count = len(masked_paths)
        counts = {"face": count, "roi": len(rois), "geometry": len(geometry), "pose": len(pose)}
        if len(set(counts.values())) != 1:
            raise ValueError(f"Frame counts must match exactly; no linspace resampling is applied: {counts}")

    original_dir = face_root / video_id / "original"
    originals: list[np.ndarray] = []
    drafts: list[np.ndarray] = []
    gates: list[np.ndarray] = []
    pairs = zip(masked_paths[:count], rois[:count])
    for masked_path, roi in tqdm(pairs, total=count, desc=f"{video_id}:place_roi"):
        original = cv2.imread(str(original_dir / masked_path.name), cv2.IMREAD_COLOR)
        masked = cv2.imread(str(masked_path), cv2.IMREAD_COLOR)
        if original is None or masked is None:
            raise FileNotFoundError(original_dir / masked_path.name)
        draft, gate = place_roi_draft(original, masked, roi, roi_fit_mode, bbox_expand)
        originals.append(original)
        drafts.append(draft)
        gates.append(gate)

    parsed = parse_masks_chunked(drafts + originals, lip_parser, parser_batch_size)
    generated_masks = parsed[:count]
    original_masks = parsed[count:]
    for index in range(count):
        generated_masks[index] *= gates[index]
        original_masks[index] *= gates[index]
        if original_masks[index].sum() < 16:
            original_masks[index] = gates[index].copy()
        if generated_masks[index].sum() < 16:
            # A full ROI-gate fallback exposes the rectangular draft boundary.
            # Keep the edit local to the detected source mouth when parsing the
            # generated draft fails.
            generated_masks[index] = original_masks[index].copy()

    if gfpgan is None:
        restored_frames: list[np.ndarray | None] = [None] * count
    else:
        restored_frames = [
            restore_frame_gfpgan(frame, gfpgan) for frame in tqdm(drafts, desc=f"{video_id}:gfpgan")
        ]

    sample_root = output_root / video_id
    for name in ("original", "raw_draft", "restored", "original_mask", "generated_mask"):
        (sample_root / name).mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(count):
        stem = f"{index:08d}"
        paths = {
            "original": sample_root / "original" / f"{stem}.png",
            "raw_draft": sample_root / "raw_draft" / f"{stem}.png",
            "original_mask": sample_root / "original_mask" / f"{stem}.png",
            "generated_mask": sample_root / "generated_mask" / f"{stem}.png",
        }
        cv2.imwrite(str(paths["original"]), originals[index])
        cv2.imwrite(str(paths["raw_draft"]), drafts[index])
        cv2.imwrite(str(paths["original_mask"]), np.uint8(original_masks[index] * 255))
        cv2.imwrite(str(paths["generated_mask"]), np.uint8(generated_masks[index] * 255))
        row = {
            "split": split,
            "video_id": video_id,
            "frame_idx": frame_index(masked_paths[index]),
            "original": str(paths["original"].resolve()),
            "raw_draft": str(paths["raw_draft"].resolve()),
            "original_mask": str(paths["original_mask"].resolve()),
            "generated_mask": str(paths["generated_mask"].resolve()),
            "geometry81": geometry[index].tolist(),
            "pose6": pose[index].tolist(),
        }
        if restored_frames[index] is not None:
            restored_path = sample_root / "restored" / f"{stem}.png"
            cv2.imwrite(str(restored_path), restored_frames[index])
            row["restored"] = str(restored_path.resolve())
        rows.append(row)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache frozen-renderer samples for direct perioral completion training.")
    parser.add_argument("--face-root", type=Path, required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--roi-npy", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True, help="[T,81] npy or a directory of frame npy files.")
    parser.add_argument("--pose", type=Path, required=True, help="[T,6] npy or a directory of frame npy files.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--parsing-checkpoint", type=Path, default=None)
    parser.add_argument("--parser-backend", choices=("facexformer", "parsenet"), default="facexformer")
    parser.add_argument("--facexformer-root", type=Path, default=DEFAULT_FACEXFORMER_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    parser.add_argument("--gfpgan", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--parser-batch-size", type=int, default=8)
    parser.add_argument("--roi-fit-mode", choices=["stretch", "keep_aspect_pad", "keep_aspect_crop"], default="keep_aspect_crop")
    parser.add_argument("--bbox-expand", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rois = load_roi_sequence(args.roi_npy)
    geometry = load_vector_sequence(args.geometry, 81)
    pose = load_vector_sequence(args.pose, 6)
    lip_parser = build_face_parser(
        args.parser_backend,
        args.parsing_checkpoint,
        facexformer_root=args.facexformer_root,
    )
    gfpgan = build_gfpgan(args.checkpoint_root) if args.gfpgan else None
    rows = cache_video_samples(
        face_root=args.face_root,
        video_id=args.video_id,
        rois=rois,
        geometry=geometry,
        pose=pose,
        output_root=args.output_root,
        split=args.split,
        lip_parser=lip_parser,
        gfpgan=gfpgan,
        parser_batch_size=args.parser_batch_size,
        roi_fit_mode=args.roi_fit_mode,
        bbox_expand=args.bbox_expand,
        max_frames=args.max_frames,
    )

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append and args.manifest.exists() else "w"
    with args.manifest.open(mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"video_id": args.video_id, "frames": len(rows), "manifest": str(args.manifest)}, indent=2))


if __name__ == "__main__":
    main()
