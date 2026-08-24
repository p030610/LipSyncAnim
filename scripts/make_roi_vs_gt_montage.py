from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps


PAPER_ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = Path(r"C:\LipSyncAnim")
if str(LEGACY_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_ROOT))

from multimodal_embedding.infer_audio_landmark_ref_to_rgb_roi import (  # noqa: E402
    encode_reference_roi,
    load_roi_model,
    reconstruct_from_geometry_sequence,
)
from multimodal_embedding.infer_audio_to_rgb_roi import list_gt_roi_frames  # noqa: E402


DEFAULT_LABEL_PATH = (
    LEGACY_ROOT
    / "data"
    / "processed"
    / "moco_landmark_out_teeth_overfit_k_64_with_only_trainsets"
    / "final_all_labels.npy"
)
DEFAULT_GEOMETRY_ROOT = LEGACY_ROOT / "data" / "processed" / "frontalized_facial81_with_only_trainsets"
DEFAULT_ROI_ROOT = LEGACY_ROOT / "data" / "processed" / "Image"
DEFAULT_ROI_CHECKPOINT = (
    LEGACY_ROOT
    / "checkpoints"
    / "landmark_ref_to_rgb_roi_v2_temporal_frontalized_v19_params_holdoutP556_rand100_v1"
    / "checkpoint_best.pth"
)

FRAME_RE = re.compile(r"crop_f(?P<frame>\d+)_p(?P<person>\d+)_mask", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create paper-ready Generated ROI vs GT ROI montages grouped by pronunciation/class labels."
    )
    parser.add_argument("--label-path", type=Path, default=DEFAULT_LABEL_PATH)
    parser.add_argument("--geometry-root", type=Path, default=DEFAULT_GEOMETRY_ROOT)
    parser.add_argument("--roi-root", type=Path, default=DEFAULT_ROI_ROOT)
    parser.add_argument("--roi-checkpoint", type=Path, default=DEFAULT_ROI_CHECKPOINT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PAPER_ROOT / "paper_outputs" / "roi_vs_gt_montage_k64",
    )
    parser.add_argument("--classes", type=int, nargs="*", default=None)
    parser.add_argument("--samples-per-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--tile-scale", type=int, default=2)
    parser.add_argument("--annotate", action="store_true")
    return parser.parse_args()


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = ["arialbd.ttf" if bold else "arial.ttf", "calibrib.ttf" if bold else "calibri.ttf"]
    for name in names:
        path = Path(r"C:\Windows\Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def load_label_dict(path: Path) -> dict[str, int]:
    obj = np.load(path, allow_pickle=True).item()
    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict label npy, got {type(obj)!r}: {path}")
    return {str(k): int(v) for k, v in obj.items()}


def parse_label_key(key: str) -> tuple[str, int, str] | None:
    path = PureWindowsPath(key)
    video_id = path.parent.name
    match = FRAME_RE.search(path.stem)
    if match is None:
        return None
    return video_id, int(match.group("frame")), path.name


def find_geometry_path(geometry_root: Path, video_id: str, frame_idx: int, original_name: str) -> Path | None:
    direct = geometry_root / video_id / original_name
    if direct.exists():
        return direct
    matches = sorted((geometry_root / video_id).glob(f"crop_f{frame_idx}_p*_mask.npy"))
    return matches[0] if matches else None


def find_gt_roi_path(roi_root: Path, video_id: str, frame_idx: int) -> Path | None:
    subject = video_id.split("_", 1)[0]
    path = roi_root / f"{subject}_roi" / f"{video_id}_f{frame_idx}.jpg"
    return path if path.exists() else None


def choose_reference_roi(roi_root: Path, video_id: str) -> Path | None:
    frames = list_gt_roi_frames(roi_root, video_id)
    if not frames:
        return None
    return frames[len(frames) // 2][1]


def build_samples(
    label_path: Path,
    geometry_root: Path,
    roi_root: Path,
    selected_classes: list[int] | None,
    samples_per_class: int,
    seed: int,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    rng = random.Random(seed)
    labels = load_label_dict(label_path)
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    missing = Counter()
    seen: set[tuple[int, str, int]] = set()

    for key, class_id in labels.items():
        if selected_classes is not None and class_id not in selected_classes:
            continue
        parsed = parse_label_key(key)
        if parsed is None:
            missing["parse"] += 1
            continue
        video_id, frame_idx, original_name = parsed
        dedup = (class_id, video_id, frame_idx)
        if dedup in seen:
            continue
        seen.add(dedup)
        geometry_path = find_geometry_path(geometry_root, video_id, frame_idx, original_name)
        gt_roi_path = find_gt_roi_path(roi_root, video_id, frame_idx)
        reference_roi_path = choose_reference_roi(roi_root, video_id)
        if geometry_path is None:
            missing["geometry"] += 1
            continue
        if gt_roi_path is None:
            missing["gt_roi"] += 1
            continue
        if reference_roi_path is None:
            missing["reference_roi"] += 1
            continue
        grouped[class_id].append(
            {
                "class_id": class_id,
                "video_id": video_id,
                "frame_idx": frame_idx,
                "geometry_path": geometry_path,
                "gt_roi_path": gt_roi_path,
                "reference_roi_path": reference_roi_path,
                "label_key": key,
            }
        )

    sampled: dict[int, list[dict[str, Any]]] = {}
    class_ids = sorted(selected_classes if selected_classes is not None else grouped.keys())
    for class_id in class_ids:
        items = sorted(grouped.get(class_id, []), key=lambda x: (x["video_id"], x["frame_idx"]))
        if not items:
            continue
        k = min(samples_per_class, len(items))
        picked = rng.sample(items, k=k)
        sampled[class_id] = sorted(picked, key=lambda x: (x["video_id"], x["frame_idx"]))

    stats = {
        "label_count": len(labels),
        "available_class_count": len(grouped),
        "available_classes": sorted(grouped),
        "selected_classes": sorted(sampled),
        "samples_per_class": samples_per_class,
        "missing": dict(missing),
        "available_counts": {str(k): len(grouped[k]) for k in sorted(grouped)},
    }
    return sampled, stats


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.detach().cpu().clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr, mode="RGB")


def generate_predictions(
    sampled: dict[int, list[dict[str, Any]]],
    roi_checkpoint: Path,
    image_size: int,
    batch_size: int,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vis_model, fuser, geometry_mean, geometry_std, pose_mean, pose_std, pose_dim = load_roi_model(roi_checkpoint, device)
    if pose_dim != 0:
        raise NotImplementedError(f"This montage script currently expects pose_dim=0, got pose_dim={pose_dim}")

    items_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for class_items in sampled.values():
        for item in class_items:
            items_by_video[item["video_id"]].append(item)

    for video_id, items in sorted(items_by_video.items()):
        geometry_seq = np.stack([np.load(item["geometry_path"]).astype(np.float32).reshape(-1)[: len(geometry_mean)] for item in items])
        reference_roi_path = Path(items[0]["reference_roi_path"])
        z_ref = encode_reference_roi(reference_roi_path, vis_model, image_size, device)
        pred_tensors = reconstruct_from_geometry_sequence(
            geometry_seq_raw=geometry_seq.astype(np.float32),
            pose_seq_raw=None,
            z_ref=z_ref,
            vis_model=vis_model,
            fuser=fuser,
            batch_size=batch_size,
            device=device,
            geometry_mean=geometry_mean,
            geometry_std=geometry_std,
            pose_mean=pose_mean,
            pose_std=pose_std,
        )
        for item, pred in zip(items, pred_tensors):
            item["pred_image"] = tensor_to_pil(pred)


def make_gt_panel(path: Path, size: int) -> Image.Image:
    with Image.open(path) as src:
        src = src.convert("RGB")
        src = ImageOps.contain(src, (size, size), method=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size), (0, 0, 0))
        canvas.paste(src, ((size - src.width) // 2, (size - src.height) // 2))
        return canvas


def make_pair_tile(item: dict[str, Any], panel_size: int, annotate: bool) -> Image.Image:
    gap = 10
    label_h = 26
    meta_h = 22 if annotate else 0
    w = panel_size * 2 + gap
    h = meta_h + label_h + panel_size
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    label_font = load_font(13, bold=True)
    meta_font = load_font(11)
    if annotate:
        draw.text((4, 3), f"{item['video_id']} f{item['frame_idx']}", fill=(45, 45, 45), font=meta_font)
    y0 = meta_h
    draw.rectangle((0, y0, panel_size, y0 + label_h - 1), fill=(227, 238, 255))
    draw.rectangle((panel_size + gap, y0, panel_size * 2 + gap, y0 + label_h - 1), fill=(255, 233, 220))
    draw.text((7, y0 + 4), "GT ROI", fill=(20, 52, 105), font=label_font)
    draw.text((panel_size + gap + 7, y0 + 4), "GENERATED", fill=(130, 50, 18), font=label_font)
    gt_panel = make_gt_panel(Path(item["gt_roi_path"]), panel_size)
    pred_panel = ImageOps.contain(item["pred_image"].convert("RGB"), (panel_size, panel_size), method=Image.Resampling.LANCZOS)
    pred_canvas = Image.new("RGB", (panel_size, panel_size), (0, 0, 0))
    pred_canvas.paste(pred_panel, ((panel_size - pred_panel.width) // 2, (panel_size - pred_panel.height) // 2))
    canvas.paste(gt_panel, (0, y0 + label_h))
    canvas.paste(pred_canvas, (panel_size + gap, y0 + label_h))
    return ImageOps.expand(canvas, border=1, fill=(218, 218, 218))


def render_outputs(
    sampled: dict[int, list[dict[str, Any]]],
    output_dir: Path,
    image_size: int,
    tile_scale: int,
    annotate: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    class_dir = output_dir / "class_montages"
    pred_dir = output_dir / "generated_roi_frames"
    gt_dir = output_dir / "gt_roi_frames"
    class_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    panel_size = int(image_size * tile_scale)
    samples_per_class = max(len(v) for v in sampled.values()) if sampled else 0
    tiles_by_class: dict[int, list[Image.Image]] = {}
    rows_for_manifest: list[dict[str, Any]] = []

    for class_id, items in sampled.items():
        tiles: list[Image.Image] = []
        for local_idx, item in enumerate(items):
            stem = f"class_{class_id:02d}_{local_idx:02d}_{item['video_id']}_f{item['frame_idx']:04d}"
            pred_path = pred_dir / f"{stem}_generated.png"
            gt_path = gt_dir / f"{stem}_gt.png"
            item["pred_image"].save(pred_path)
            make_gt_panel(Path(item["gt_roi_path"]), image_size).save(gt_path)
            item["pred_path"] = pred_path
            item["paper_gt_path"] = gt_path
            tile = make_pair_tile(item, panel_size=panel_size, annotate=annotate)
            tiles.append(tile)
            rows_for_manifest.append(
                {
                    "class_id": class_id,
                    "video_id": item["video_id"],
                    "frame_idx": item["frame_idx"],
                    "geometry_path": str(item["geometry_path"]),
                    "gt_roi_path": str(item["gt_roi_path"]),
                    "reference_roi_path": str(item["reference_roi_path"]),
                    "generated_roi_path": str(pred_path),
                    "label_key": item["label_key"],
                }
            )
        tiles_by_class[class_id] = tiles
        render_class_montage(class_id, tiles, class_dir / f"class_{class_id:02d}_roi_vs_gt.png")

    render_combined_montage(tiles_by_class, output_dir / "combined_roi_vs_gt_montage.png", samples_per_class)
    render_combined_montage_pages(
        tiles_by_class,
        output_dir / "combined_pages",
        samples_per_class=samples_per_class,
        classes_per_page=16,
    )
    write_manifest(output_dir / "roi_vs_gt_manifest.csv", rows_for_manifest)


def render_class_montage(class_id: int, tiles: list[Image.Image], output_path: Path) -> None:
    if not tiles:
        return
    gap = 12
    header_h = 42
    tile_w, tile_h = tiles[0].size
    cols = min(4, len(tiles))
    rows = int(np.ceil(len(tiles) / cols))
    canvas = Image.new("RGB", (cols * tile_w + (cols + 1) * gap, header_h + rows * tile_h + (rows + 1) * gap), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 11), f"Class {class_id:02d}: GT ROI vs Generated ROI", fill=(20, 20, 20), font=load_font(16, bold=True))
    for i, tile in enumerate(tiles):
        x = gap + (i % cols) * (tile_w + gap)
        y = header_h + gap + (i // cols) * (tile_h + gap)
        canvas.paste(tile, (x, y))
    canvas.save(output_path)


def render_combined_montage(tiles_by_class: dict[int, list[Image.Image]], output_path: Path, samples_per_class: int) -> None:
    if not tiles_by_class:
        return
    class_ids = sorted(tiles_by_class)
    first_tile = next(tile for tiles in tiles_by_class.values() for tile in tiles)
    tile_w, tile_h = first_tile.size
    gap = 8
    label_w = 112
    header_h = 66
    canvas_w = label_w + samples_per_class * tile_w + (samples_per_class + 1) * gap
    canvas_h = header_h + len(class_ids) * tile_h + (len(class_ids) + 1) * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 9), "Generated ROI vs GT ROI by pronunciation/class", fill=(15, 15, 15), font=load_font(17, bold=True))
    draw.text((gap, 36), "Left panel = GT ROI | Right panel = ROI-only generated result", fill=(75, 75, 75), font=load_font(12))
    for row_idx, class_id in enumerate(class_ids):
        y = header_h + gap + row_idx * (tile_h + gap)
        draw.text((gap, y + tile_h // 2 - 9), f"Class {class_id:02d}", fill=(20, 20, 20), font=load_font(13, bold=True))
        for col_idx, tile in enumerate(tiles_by_class[class_id]):
            x = label_w + gap + col_idx * (tile_w + gap)
            canvas.paste(tile, (x, y))
    canvas.save(output_path)


def render_combined_montage_pages(
    tiles_by_class: dict[int, list[Image.Image]],
    output_dir: Path,
    samples_per_class: int,
    classes_per_page: int,
) -> None:
    class_ids = sorted(tiles_by_class)
    output_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(class_ids), classes_per_page):
        chunk = class_ids[start : start + classes_per_page]
        if not chunk:
            continue
        subset = {class_id: tiles_by_class[class_id] for class_id in chunk}
        output_path = output_dir / f"roi_vs_gt_classes_{chunk[0]:02d}_{chunk[-1]:02d}.png"
        render_combined_montage(subset, output_path, samples_per_class=samples_per_class)


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "class_id",
        "video_id",
        "frame_idx",
        "geometry_path",
        "gt_roi_path",
        "reference_roi_path",
        "generated_roi_path",
        "label_key",
    ]
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    selected_classes = sorted(set(args.classes)) if args.classes is not None else None
    sampled, stats = build_samples(
        label_path=args.label_path,
        geometry_root=args.geometry_root,
        roi_root=args.roi_root,
        selected_classes=selected_classes,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )
    if not sampled:
        raise RuntimeError("No samples were selected. Check label/geometry/ROI roots.")
    generate_predictions(
        sampled=sampled,
        roi_checkpoint=args.roi_checkpoint,
        image_size=args.image_size,
        batch_size=args.batch_size,
    )
    output_dir = args.output_dir if args.output_dir.is_absolute() else PAPER_ROOT / args.output_dir
    render_outputs(
        sampled=sampled,
        output_dir=output_dir,
        image_size=args.image_size,
        tile_scale=args.tile_scale,
        annotate=args.annotate,
    )
    summary = {
        **stats,
        "label_path": str(args.label_path),
        "geometry_root": str(args.geometry_root),
        "roi_root": str(args.roi_root),
        "roi_checkpoint": str(args.roi_checkpoint),
        "output_dir": str(output_dir),
        "combined_montage": str(output_dir / "combined_roi_vs_gt_montage.png"),
        "note": "Generated ROI is produced by the ROI-only renderer from GT geometry81, grouped by pronunciation/class labels.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"classes={summary['selected_classes']}")
    print(f"output_dir={output_dir}")
    print(f"combined_montage={output_dir / 'combined_roi_vs_gt_montage.png'}")


if __name__ == "__main__":
    main()
