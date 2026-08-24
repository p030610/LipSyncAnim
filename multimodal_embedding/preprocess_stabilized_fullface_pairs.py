from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multimodal_embedding.fullface_compositor_utils import (
    bbox_from_mask,
    extract_largest_dark_hole_mask,
    load_rgb,
    parse_masked_frame_idx,
    resolve_clean_image_path,
)


@dataclass
class Config:
    masked_root: Path = PROJECT_ROOT / "data/processed/masked_landmark_out"
    clean_root: Path = PROJECT_ROOT / "data/processed/facial"
    out_masked_root: Path = PROJECT_ROOT / "data/processed/masked_landmark_out_stabilized_v1"
    out_clean_root: Path = PROJECT_ROOT / "data/processed/facial_stabilized_v1"
    masked_subdir: str = "masked"
    clean_subdir: str = "crops"
    split_path: Optional[Path] = PROJECT_ROOT / "data/splits/roi_av_clip_split_holdout_P5_56_rand100_v1.json"
    video_ids: Tuple[str, ...] = ()
    border_mode: str = "reflect"
    overwrite: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stabilize full-face masked/clean pairs with a clip-level affine transform.")
    parser.add_argument("--masked-root", type=Path, default=Config.masked_root)
    parser.add_argument("--clean-root", type=Path, default=Config.clean_root)
    parser.add_argument("--out-masked-root", type=Path, default=Config.out_masked_root)
    parser.add_argument("--out-clean-root", type=Path, default=Config.out_clean_root)
    parser.add_argument("--masked-subdir", type=str, default=Config.masked_subdir)
    parser.add_argument("--clean-subdir", type=str, default=Config.clean_subdir)
    parser.add_argument("--split-path", type=Path, default=Config.split_path)
    parser.add_argument("--video-id", dest="video_ids", action="append", default=[])
    parser.add_argument("--border-mode", choices=["reflect", "replicate", "constant"], default=Config.border_mode)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    ensure_parent(path)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def collect_video_ids(cfg: Config) -> List[str]:
    if cfg.video_ids:
        return sorted(set(cfg.video_ids))
    if cfg.split_path is not None and cfg.split_path.exists():
        split = json.loads(cfg.split_path.read_text(encoding="utf-8"))
        video_ids = set()
        for key in ("train_clips", "val_clips", "test_clips"):
            for clip in split.get(key, []):
                video_ids.add(str(clip))
        return sorted(video_ids)
    return sorted(p.name for p in cfg.masked_root.iterdir() if p.is_dir())


def list_clip_pairs(cfg: Config, video_id: str) -> List[Dict[str, Path]]:
    masked_dir = cfg.masked_root / video_id / cfg.masked_subdir if cfg.masked_subdir else cfg.masked_root / video_id
    if not masked_dir.exists():
        return []
    masked_paths = sorted(
        masked_dir.glob("*.jpg"),
        key=lambda p: (parse_masked_frame_idx(p.name) if parse_masked_frame_idx(p.name) is not None else 10**9, p.name),
    )
    pairs: List[Dict[str, Path]] = []
    for masked_path in masked_paths:
        clean_path = resolve_clean_image_path(cfg.clean_root, video_id, masked_path.name, clean_subdir=cfg.clean_subdir)
        if not clean_path.exists():
            continue
        pairs.append({"masked_path": masked_path, "clean_path": clean_path})
    return pairs


def border_mode_flag(name: str) -> int:
    if name == "replicate":
        return cv2.BORDER_REPLICATE
    if name == "constant":
        return cv2.BORDER_CONSTANT
    return cv2.BORDER_REFLECT_101


def detect_hole_bbox(masked_rgb: np.ndarray) -> Tuple[int, int, int, int]:
    hole_mask = extract_largest_dark_hole_mask(masked_rgb)
    return bbox_from_mask(hole_mask)


def summarize_boxes(boxes: Sequence[Tuple[int, int, int, int]]) -> Dict[str, float]:
    xs = np.asarray([b[0] for b in boxes], dtype=np.float32)
    ys = np.asarray([b[1] for b in boxes], dtype=np.float32)
    ws = np.asarray([b[2] for b in boxes], dtype=np.float32)
    hs = np.asarray([b[3] for b in boxes], dtype=np.float32)
    return {
        "x_std": float(xs.std()),
        "y_std": float(ys.std()),
        "w_std": float(ws.std()),
        "h_std": float(hs.std()),
        "x_min": float(xs.min()),
        "x_max": float(xs.max()),
        "y_min": float(ys.min()),
        "y_max": float(ys.max()),
        "w_min": float(ws.min()),
        "w_max": float(ws.max()),
        "h_min": float(hs.min()),
        "h_max": float(hs.max()),
    }


def compute_reference_geometry(frames: Sequence[Dict[str, object]]) -> Dict[str, float]:
    widths = np.asarray([frame["width"] for frame in frames], dtype=np.float32)
    heights = np.asarray([frame["height"] for frame in frames], dtype=np.float32)
    cx_ratios = np.asarray([frame["cx"] / frame["width"] for frame in frames], dtype=np.float32)
    cy_ratios = np.asarray([frame["cy"] / frame["height"] for frame in frames], dtype=np.float32)
    ref_w = int(np.max(widths))
    ref_h = int(np.max(heights))
    ref_cx = float(np.median(cx_ratios) * ref_w)
    ref_cy = float(np.median(cy_ratios) * ref_h)
    return {"ref_w": ref_w, "ref_h": ref_h, "ref_cx": ref_cx, "ref_cy": ref_cy}


def warp_to_reference(rgb: np.ndarray, scale: float, tx: float, ty: float, out_w: int, out_h: int, border_mode_name: str) -> np.ndarray:
    mat = np.asarray([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
    warped = cv2.warpAffine(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        mat,
        (int(out_w), int(out_h)),
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode_flag(border_mode_name),
        borderValue=(0, 0, 0),
    )
    return cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)


def clean_output_path(cfg: Config, video_id: str, clean_name: str) -> Path:
    if cfg.clean_subdir:
        return cfg.out_clean_root / video_id / cfg.clean_subdir / clean_name
    return cfg.out_clean_root / video_id / clean_name


def masked_output_path(cfg: Config, video_id: str, masked_name: str) -> Path:
    if cfg.masked_subdir:
        return cfg.out_masked_root / video_id / cfg.masked_subdir / masked_name
    return cfg.out_masked_root / video_id / masked_name


def process_video(cfg: Config, video_id: str) -> Optional[Dict[str, object]]:
    pairs = list_clip_pairs(cfg, video_id)
    if not pairs:
        return None

    frames: List[Dict[str, object]] = []
    before_boxes: List[Tuple[int, int, int, int]] = []
    for pair in pairs:
        masked_rgb = load_rgb(pair["masked_path"])
        x, y, bw, bh = detect_hole_bbox(masked_rgb)
        cx = x + 0.5 * bw
        cy = y + 0.5 * bh
        frames.append(
            {
                "masked_path": pair["masked_path"],
                "clean_path": pair["clean_path"],
                "width": int(masked_rgb.shape[1]),
                "height": int(masked_rgb.shape[0]),
                "cx": float(cx),
                "cy": float(cy),
                "bbox": (int(x), int(y), int(bw), int(bh)),
            }
        )
        before_boxes.append((int(x), int(y), int(bw), int(bh)))

    ref = compute_reference_geometry(frames)
    out_w = int(ref["ref_w"])
    out_h = int(ref["ref_h"])
    ref_cx = float(ref["ref_cx"])
    ref_cy = float(ref["ref_cy"])

    after_boxes: List[Tuple[int, int, int, int]] = []
    for frame in frames:
        masked_path = Path(frame["masked_path"])
        clean_path = Path(frame["clean_path"])
        w = float(frame["width"])
        h = float(frame["height"])
        cx = float(frame["cx"])
        cy = float(frame["cy"])

        scale = min(out_w / max(w, 1.0), out_h / max(h, 1.0))
        tx = ref_cx - scale * cx
        ty = ref_cy - scale * cy

        masked_rgb = load_rgb(masked_path)
        clean_rgb = load_rgb(clean_path)
        masked_warp = warp_to_reference(masked_rgb, scale, tx, ty, out_w, out_h, cfg.border_mode)
        clean_warp = warp_to_reference(clean_rgb, scale, tx, ty, out_w, out_h, cfg.border_mode)

        masked_out = masked_output_path(cfg, video_id, masked_path.name)
        clean_out = clean_output_path(cfg, video_id, clean_path.name)
        if cfg.overwrite or not masked_out.exists():
            save_rgb(masked_out, masked_warp)
        if cfg.overwrite or not clean_out.exists():
            save_rgb(clean_out, clean_warp)

        ax, ay, aw, ah = detect_hole_bbox(masked_warp)
        after_boxes.append((ax, ay, aw, ah))

    clip_summary = {
        "video_id": video_id,
        "num_pairs": len(frames),
        "output_size": [out_w, out_h],
        "reference_center": [ref_cx, ref_cy],
        "before": summarize_boxes(before_boxes),
        "after": summarize_boxes(after_boxes),
    }
    meta_path = cfg.out_masked_root / "_meta" / f"{video_id}.json"
    ensure_parent(meta_path)
    meta_path.write_text(json.dumps(clip_summary, indent=2), encoding="utf-8")
    return clip_summary


def main() -> None:
    args = parse_args()
    cfg = Config(
        masked_root=args.masked_root,
        clean_root=args.clean_root,
        out_masked_root=args.out_masked_root,
        out_clean_root=args.out_clean_root,
        masked_subdir=args.masked_subdir,
        clean_subdir=args.clean_subdir,
        split_path=args.split_path,
        video_ids=tuple(args.video_ids),
        border_mode=args.border_mode,
        overwrite=args.overwrite,
    )

    cfg.out_masked_root.mkdir(parents=True, exist_ok=True)
    cfg.out_clean_root.mkdir(parents=True, exist_ok=True)
    (cfg.out_masked_root / "_meta").mkdir(parents=True, exist_ok=True)

    video_ids = collect_video_ids(cfg)
    summaries: List[Dict[str, object]] = []
    for video_id in tqdm(video_ids, desc="Stabilizing full-face pairs"):
        result = process_video(cfg, video_id)
        if result is not None:
            summaries.append(result)

    payload = {
        "masked_root": str(cfg.masked_root),
        "clean_root": str(cfg.clean_root),
        "out_masked_root": str(cfg.out_masked_root),
        "out_clean_root": str(cfg.out_clean_root),
        "num_videos": len(summaries),
        "num_pairs": int(sum(int(item["num_pairs"]) for item in summaries)),
        "videos": summaries,
    }
    summary_path = cfg.out_masked_root / "_meta" / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary_path": str(summary_path), "num_videos": payload["num_videos"], "num_pairs": payload["num_pairs"]}, indent=2))


if __name__ == "__main__":
    main()
