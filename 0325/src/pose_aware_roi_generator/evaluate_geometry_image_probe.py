from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from hdtf_pipeline.frontal2d import project_frontal2d_to_roi_numpy
from .model_v7_geometry_driven import GeometryImageProbe
from .rasterizer import INNER_LIP_NODES, INNER_LIP_ORDER, OUTER_LIP_NODES, OUTER_LIP_ORDER
from .train_geometry_image_probe import HDTFGeometryProbeDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an RGB+pose geometry81 probe on an identity-disjoint split."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--roi-root", type=Path, required=True)
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--split-name", choices=("train", "val", "test"), default="test")
    parser.add_argument("--alignment-root", type=Path)
    parser.add_argument("--projection-root", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--base-channels", type=int, default=0)
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--visual-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def smooth_l1_numpy(error: np.ndarray, beta: float) -> np.ndarray:
    absolute = np.abs(error)
    return np.where(absolute < beta, 0.5 * absolute**2 / beta, absolute - 0.5 * beta)


def safe_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    finite = np.isfinite(left) & np.isfinite(right)
    left = left[finite]
    right = right[finite]
    if left.size < 2 or float(left.std()) < 1e-8 or float(right.std()) < 1e-8:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def canonical_to_pixels(geometry: np.ndarray, alignment: np.ndarray) -> np.ndarray:
    points = geometry[:80].reshape(40, 2).astype(np.float32)
    center = alignment[:2].astype(np.float32)
    scale = max(1e-6, abs(float(alignment[2])))
    sine = float(alignment[3])
    cosine = float(alignment[4])
    norm = max(1e-6, math.hypot(sine, cosine))
    sine /= norm
    cosine /= norm
    x = points[:, 0] * cosine - points[:, 1] * sine
    y = points[:, 0] * sine + points[:, 1] * cosine
    return center[None] + scale * np.stack([x, y], axis=1)


def geometry_shape_metrics(points: np.ndarray) -> tuple[float, float, float]:
    outer = points[np.asarray(OUTER_LIP_NODES)]
    inner = points[np.asarray(INNER_LIP_NODES)]
    width = float(np.ptp(outer[:, 0]))
    height = float(np.ptp(outer[:, 1]))
    opening = float(np.ptp(inner[:, 1]))
    return width, height, opening


class AlignmentStore:
    def __init__(self, root: Path | None) -> None:
        self.root = root
        self.cache: dict[str, np.ndarray | None] = {}

    def get(self, clip_id: str, frame_idx: int) -> np.ndarray | None:
        if self.root is None:
            return None
        if clip_id not in self.cache:
            identity = clip_id.rsplit("_", 1)[0]
            path = self.root / f"{identity}_roi" / clip_id / "mouth_alignment5.npy"
            self.cache[clip_id] = (
                np.load(path, mmap_mode="r") if path.exists() else None
            )
        values = self.cache[clip_id]
        if values is None or frame_idx < 0 or frame_idx >= len(values):
            return None
        return np.asarray(values[frame_idx], dtype=np.float32)


class ProjectionStore:
    def __init__(self, root: Path | None) -> None:
        self.root = root
        self.cache: dict[str, np.ndarray | None] = {}

    def get(self, clip_id: str, frame_idx: int) -> np.ndarray | None:
        if self.root is None:
            return None
        if clip_id not in self.cache:
            identity = clip_id.rsplit("_", 1)[0]
            path = (
                self.root
                / f"{identity}_roi"
                / clip_id
                / "mouth_projection63.npy"
            )
            self.cache[clip_id] = (
                np.load(path, mmap_mode="r") if path.exists() else None
            )
        values = self.cache[clip_id]
        if values is None or frame_idx < 0 or frame_idx >= len(values):
            return None
        return np.asarray(values[frame_idx], dtype=np.float32)


def draw_contour(
    image: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    for order in (OUTER_LIP_ORDER, INNER_LIP_ORDER):
        contour = np.rint(points[np.asarray(order)]).astype(np.int32)
        cv2.polylines(image, [contour], True, color, thickness, cv2.LINE_AA)


def put_label(image: np.ndarray, text: str) -> None:
    cv2.rectangle(image, (0, 0), (image.shape[1], 25), (0, 0, 0), -1)
    scale = 0.48
    while scale > 0.28:
        width = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1
        )[0][0]
        if width <= image.shape[1] - 12:
            break
        scale -= 0.02
    cv2.putText(
        image,
        text,
        (6, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def make_visual_sheet(
    rows: list[dict[str, object]],
    out_path: Path,
    title: str,
) -> None:
    rendered_rows: list[np.ndarray] = []
    for row in rows:
        image = cv2.imread(str(row["target_path"]), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image = cv2.resize(image, (192, 192), interpolation=cv2.INTER_AREA)
        original = image.copy()
        gt_panel = image.copy()
        pred_panel = image.copy()
        overlay = image.copy()
        gt_points = np.asarray(row["gt_points"], dtype=np.float32)
        pred_points = np.asarray(row["pred_points"], dtype=np.float32)
        draw_contour(gt_panel, gt_points, (60, 220, 60))
        draw_contour(pred_panel, pred_points, (70, 70, 245))
        draw_contour(overlay, gt_points, (60, 220, 60))
        draw_contour(overlay, pred_points, (70, 70, 245))
        put_label(original, f'{row["clip_id"]} f{int(row["frame_idx"]):06d}')
        put_label(gt_panel, "GT geometry")
        put_label(pred_panel, "Predicted geometry")
        put_label(
            overlay,
            f'RMSE {float(row["pixel_rmse"]):.2f}px  '
            f'T {float(row["gt_teeth"]):.2f}/{float(row["pred_teeth"]):.2f}',
        )
        rendered_rows.append(np.concatenate([original, gt_panel, pred_panel, overlay], axis=1))
    if not rendered_rows:
        return
    sheet = np.concatenate(rendered_rows, axis=0)
    header = np.zeros((38, sheet.shape[1], 3), dtype=np.uint8)
    header_scale = 0.65
    while header_scale > 0.35:
        width = cv2.getTextSize(
            title, cv2.FONT_HERSHEY_SIMPLEX, header_scale, 1
        )[0][0]
        if width <= header.shape[1] - 16:
            break
        header_scale -= 0.03
    cv2.putText(
        header,
        title,
        (8, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        header_scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.concatenate([header, sheet], axis=0))


def mean_metrics(rows: list[dict[str, object]]) -> dict[str, float]:
    keys = (
        "loss",
        "coord_smooth_l1",
        "teeth_smooth_l1",
        "canonical_rmse",
        "pixel_rmse",
        "pixel_nme",
        "teeth_absolute_error",
    )
    result: dict[str, float] = {}
    for key in keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        finite = values[np.isfinite(values)]
        result[key] = float(finite.mean()) if finite.size else float("nan")
    return result


def main() -> None:
    args = parse_args()
    if args.alignment_root is not None and args.projection_root is not None:
        raise ValueError(
            "Provide either --alignment-root or --projection-root, not both."
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_config = checkpoint.get("config", {})
    base_channels = int(
        args.base_channels or checkpoint_config.get("base_channels", 24)
    )
    dataset = HDTFGeometryProbeDataset(
        roi_root=args.roi_root,
        geometry_root=args.geometry_root,
        pose_root=args.pose_root,
        split_path=args.split_path,
        split_name=args.split_name,
        image_size=args.image_size,
    )
    if args.samples > 0 and args.samples < len(dataset):
        indices = np.linspace(
            0,
            len(dataset) - 1,
            args.samples,
            dtype=np.int64,
        ).tolist()
        evaluation_dataset = Subset(dataset, indices)
    else:
        evaluation_dataset = dataset

    loader_kwargs: dict[str, object] = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
    }
    if args.num_workers > 0:
        is_windows = os.name == "nt"
        loader_kwargs.update(
            persistent_workers=not is_windows,
            prefetch_factor=1 if is_windows else 4,
        )
    loader = DataLoader(evaluation_dataset, **loader_kwargs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GeometryImageProbe(base_channels=base_channels).to(device).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    alignment_store = AlignmentStore(args.alignment_root)
    projection_store = ProjectionStore(args.projection_root)
    rows: list[dict[str, object]] = []
    targets: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    shuffled_losses: list[np.ndarray] = []
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if args.amp and device.type == "cuda"
        else nullcontext()
    )

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"probe_{args.split_name}"):
            image = batch["target"].to(device, non_blocking=True)
            pose = batch["pose"].to(device, non_blocking=True)
            target = batch["geometry"].to(device, non_blocking=True).float()
            if args.channels_last and device.type == "cuda":
                image = image.contiguous(memory_format=torch.channels_last)
            with autocast:
                prediction = model(image, pose).float()
                shift = max(1, image.shape[0] // 2)
                shuffled_prediction = model(torch.roll(image, shift, 0), pose).float()

            coord_loss = F.smooth_l1_loss(
                prediction[:, :80],
                target[:, :80],
                beta=0.01,
                reduction="none",
            ).mean(dim=1)
            teeth_loss = F.smooth_l1_loss(
                prediction[:, 80:81],
                target[:, 80:81].clamp(0.0, 1.0),
                beta=0.05,
                reduction="none",
            ).mean(dim=1)
            shuffled_coord = F.smooth_l1_loss(
                shuffled_prediction[:, :80],
                target[:, :80],
                beta=0.01,
                reduction="none",
            ).mean(dim=1)
            shuffled_teeth = F.smooth_l1_loss(
                shuffled_prediction[:, 80:81],
                target[:, 80:81].clamp(0.0, 1.0),
                beta=0.05,
                reduction="none",
            ).mean(dim=1)

            target_np = target.cpu().numpy()
            prediction_np = prediction.cpu().numpy()
            coord_np = coord_loss.cpu().numpy()
            teeth_np = teeth_loss.cpu().numpy()
            shuffled_np = (shuffled_coord + 0.25 * shuffled_teeth).cpu().numpy()
            targets.append(target_np)
            predictions.append(prediction_np)
            shuffled_losses.append(shuffled_np)

            for index in range(len(target_np)):
                clip_id = str(batch["video_id"][index])
                frame_idx = int(batch["frame_idx"][index])
                alignment = alignment_store.get(clip_id, frame_idx)
                projection = projection_store.get(clip_id, frame_idx)
                gt_points = np.full((40, 2), np.nan, dtype=np.float32)
                pred_points = np.full((40, 2), np.nan, dtype=np.float32)
                pixel_rmse = float("nan")
                pixel_nme = float("nan")
                gt_width = gt_height = gt_opening = float("nan")
                pred_width = pred_height = pred_opening = float("nan")
                if projection is not None:
                    gt_points = project_frontal2d_to_roi_numpy(
                        target_np[index, :80].reshape(40, 2),
                        projection,
                    )
                    pred_points = project_frontal2d_to_roi_numpy(
                        prediction_np[index, :80].reshape(40, 2),
                        projection,
                    )
                elif alignment is not None:
                    gt_points = canonical_to_pixels(target_np[index], alignment)
                    pred_points = canonical_to_pixels(prediction_np[index], alignment)
                if projection is not None or alignment is not None:
                    pixel_rmse = float(np.sqrt(np.mean((pred_points - gt_points) ** 2)))
                    outer = gt_points[np.asarray(OUTER_LIP_NODES)]
                    diagonal = float(
                        np.linalg.norm(np.ptp(outer, axis=0))
                    )
                    pixel_nme = pixel_rmse / max(diagonal, 1e-6)
                    gt_width, gt_height, gt_opening = geometry_shape_metrics(gt_points)
                    pred_width, pred_height, pred_opening = geometry_shape_metrics(pred_points)
                canonical_rmse = float(
                    np.sqrt(np.mean((prediction_np[index, :80] - target_np[index, :80]) ** 2))
                )
                rows.append(
                    {
                        "clip_id": clip_id,
                        "frame_idx": frame_idx,
                        "target_path": str(batch["target_path"][index]),
                        "loss": float(coord_np[index] + 0.25 * teeth_np[index]),
                        "coord_smooth_l1": float(coord_np[index]),
                        "teeth_smooth_l1": float(teeth_np[index]),
                        "canonical_rmse": canonical_rmse,
                        "pixel_rmse": pixel_rmse,
                        "pixel_nme": pixel_nme,
                        "gt_width": gt_width,
                        "pred_width": pred_width,
                        "gt_height": gt_height,
                        "pred_height": pred_height,
                        "gt_opening": gt_opening,
                        "pred_opening": pred_opening,
                        "gt_teeth": float(target_np[index, 80]),
                        "pred_teeth": float(prediction_np[index, 80]),
                        "teeth_absolute_error": float(
                            abs(prediction_np[index, 80] - target_np[index, 80])
                        ),
                        "gt_points": gt_points,
                        "pred_points": pred_points,
                    }
                )

    target_all = np.concatenate(targets, axis=0)
    prediction_all = np.concatenate(predictions, axis=0)
    shuffled_loss = np.concatenate(shuffled_losses, axis=0)
    overall = mean_metrics(rows)
    mean_geometry = target_all.mean(axis=0, keepdims=True)
    baseline_coord = smooth_l1_numpy(
        target_all[:, :80] - mean_geometry[:, :80], 0.01
    ).mean()
    baseline_teeth = smooth_l1_numpy(
        np.clip(target_all[:, 80:81], 0.0, 1.0)
        - np.clip(mean_geometry[:, 80:81], 0.0, 1.0),
        0.05,
    ).mean()
    mean_baseline_loss = float(baseline_coord + 0.25 * baseline_teeth)

    gt_opening = np.asarray([row["gt_opening"] for row in rows], dtype=np.float64)
    pred_opening = np.asarray([row["pred_opening"] for row in rows], dtype=np.float64)
    gt_width = np.asarray([row["gt_width"] for row in rows], dtype=np.float64)
    pred_width = np.asarray([row["pred_width"] for row in rows], dtype=np.float64)
    gt_height = np.asarray([row["gt_height"] for row in rows], dtype=np.float64)
    pred_height = np.asarray([row["pred_height"] for row in rows], dtype=np.float64)
    gt_teeth = target_all[:, 80]
    pred_teeth = prediction_all[:, 80]
    correlations = {
        "opening": safe_correlation(gt_opening, pred_opening),
        "width": safe_correlation(gt_width, pred_width),
        "height": safe_correlation(gt_height, pred_height),
        "teeth": safe_correlation(gt_teeth, pred_teeth),
    }
    probe_loss = float(overall["loss"])
    shuffled_mean = float(shuffled_loss.mean())
    pixel_errors = np.asarray(
        [float(row["pixel_rmse"]) for row in rows], dtype=np.float64
    )
    pixel_errors = pixel_errors[np.isfinite(pixel_errors)]
    clip_pixel_errors: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = float(row["pixel_rmse"])
        if np.isfinite(value):
            clip_pixel_errors[str(row["clip_id"])].append(value)
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_metrics": checkpoint.get("metrics", {}),
        "split": args.split_name,
        "sample_count": len(rows),
        "dataset_frame_count": len(dataset),
        "clip_count": len(dataset.clips),
        "device": str(device),
        "metrics": overall,
        "correlations": correlations,
        "shape_standard_deviation_pixels": {
            "gt_width": float(np.nanstd(gt_width)),
            "pred_width": float(np.nanstd(pred_width)),
            "gt_height": float(np.nanstd(gt_height)),
            "pred_height": float(np.nanstd(pred_height)),
            "gt_opening": float(np.nanstd(gt_opening)),
            "pred_opening": float(np.nanstd(pred_opening)),
        },
        "pixel_rmse_distribution": {
            "p50": float(np.percentile(pixel_errors, 50)),
            "p75": float(np.percentile(pixel_errors, 75)),
            "p90": float(np.percentile(pixel_errors, 90)),
            "p95": float(np.percentile(pixel_errors, 95)),
            "p99": float(np.percentile(pixel_errors, 99)),
            "maximum": float(pixel_errors.max()),
            "fraction_over_3px": float(np.mean(pixel_errors > 3.0)),
            "fraction_over_5px": float(np.mean(pixel_errors > 5.0)),
            "macro_clip_mean": float(
                np.mean([np.mean(values) for values in clip_pixel_errors.values()])
            ),
        },
        "teeth_threshold_accuracy": float(
            np.mean((pred_teeth >= 0.5) == (gt_teeth >= 0.5))
        ),
        "mean_geometry_baseline_loss": mean_baseline_loss,
        "probe_improvement_over_test_mean_percent": float(
            100.0 * (mean_baseline_loss - probe_loss) / max(mean_baseline_loss, 1e-8)
        ),
        "shuffled_rgb_loss": shuffled_mean,
        "shuffled_rgb_loss_ratio": float(shuffled_mean / max(probe_loss, 1e-8)),
        "suggested_quality_gates": {
            "pixel_rmse_le_3px": bool(overall["pixel_rmse"] <= 3.0),
            "pixel_nme_le_0_08": bool(overall["pixel_nme"] <= 0.08),
            "opening_correlation_ge_0_80": bool(
                correlations["opening"] is not None and correlations["opening"] >= 0.80
            ),
            "teeth_correlation_ge_0_60": bool(
                correlations["teeth"] is not None and correlations["teeth"] >= 0.60
            ),
            "shuffled_rgb_ratio_ge_1_25": bool(
                shuffled_mean / max(probe_loss, 1e-8) >= 1.25
            ),
            "beats_test_mean_by_30_percent": bool(
                mean_baseline_loss > 0
                and (mean_baseline_loss - probe_loss) / mean_baseline_loss >= 0.30
            ),
        },
    }

    serializable_columns = [
        key
        for key in rows[0]
        if key not in {"gt_points", "pred_points"}
    ]
    with (args.out_dir / "per_frame.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=serializable_columns)
        writer.writeheader()
        writer.writerows(
            {key: row[key] for key in serializable_columns} for row in rows
        )

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["clip_id"])].append(row)
    clip_rows = [
        {"clip_id": clip_id, "sample_count": len(clip_values), **mean_metrics(clip_values)}
        for clip_id, clip_values in sorted(grouped.items())
    ]
    with (args.out_dir / "per_clip.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(clip_rows[0]))
        writer.writeheader()
        writer.writerows(clip_rows)

    visual_candidates = [
        row for row in rows if np.isfinite(float(row["pixel_rmse"]))
    ]
    visual_count = min(args.visual_samples, len(visual_candidates))
    if visual_count:
        worst = sorted(
            visual_candidates,
            key=lambda row: float(row["pixel_rmse"]),
            reverse=True,
        )[:visual_count]
        generator = np.random.default_rng(args.seed)
        shuffled_candidates = [
            visual_candidates[int(index)]
            for index in generator.permutation(len(visual_candidates))
        ]
        random_rows: list[dict[str, object]] = []
        used_clips: set[str] = set()
        for row in shuffled_candidates:
            clip_id = str(row["clip_id"])
            if clip_id in used_clips:
                continue
            random_rows.append(row)
            used_clips.add(clip_id)
            if len(random_rows) == visual_count:
                break
        if len(random_rows) < visual_count:
            used_rows = {id(row) for row in random_rows}
            random_rows.extend(
                row
                for row in shuffled_candidates
                if id(row) not in used_rows
            )
            random_rows = random_rows[:visual_count]
        make_visual_sheet(
            worst,
            args.out_dir / "worst_cases.jpg",
            f"{args.split_name} split: worst projected landmark errors",
        )
        make_visual_sheet(
            random_rows,
            args.out_dir / "random_cases.jpg",
            f"{args.split_name} split: random identity-disjoint samples",
        )

    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
