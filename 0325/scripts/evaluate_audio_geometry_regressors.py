from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hdtf_pipeline.prepare import (  # noqa: E402
    LEGACY_LEFT_CORNER,
    LEGACY_RIGHT_CORNER,
)
from pose_aware_roi_generator.geometry import load_geometry81  # noqa: E402
from pose_aware_roi_generator.train_audio_geometry_v2 import (  # noqa: E402
    AudioGeometryV2Config,
    CompactAudioGeometryDataset,
    build_model as build_new_model,
)
from stage1_0319.train import build_model as build_old_geometry_model  # noqa: E402
from stage1_0319.train_teeth_scalar import (  # noqa: E402
    build_model as build_old_teeth_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare legacy A3+teeth and frontalized-v2 audio geometry "
            "regressors on the same HDTF held-out test clips."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData"),
    )
    parser.add_argument(
        "--old-geometry-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "a3_learned_fusion_compare"
        / (
            "a3_arch_control__ctx2_win5_multi_window_mw1-2-3_"
            "fusionlearned_gate_idxctx6_h512_lat256_g3_t2_bs64_lr2e-4"
        )
        / "best.pt",
    )
    parser.add_argument(
        "--old-teeth-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / (
            "teeth_scalar_a3_arch__ctx2_win5_multi_window_mw1-2-3_"
            "fusionlearned_gate_idxctx6_h512_lat256_bs64_lr2e-4"
        )
        / "best.pt",
    )
    parser.add_argument(
        "--new-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "hdtf_audio_geometry_frontal2d_v2"
        / "checkpoint_best.pth",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "audio_geometry_regressor_comparison_v2",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    return parser.parse_args()


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(x) < 2 or np.std(x) < 1e-10 or np.std(y) < 1e-10:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def geometry_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    shuffled_prediction: np.ndarray,
) -> dict[str, float]:
    pred_points = prediction[:, :80].reshape(-1, 40, 2)
    target_points = target[:, :80].reshape(-1, 40, 2)
    shuffled_points = shuffled_prediction[:, :80].reshape(-1, 40, 2)
    difference = pred_points - target_points
    shuffled_difference = shuffled_points - target_points
    coord_mse = float(np.mean(difference**2))
    shuffled_coord_mse = float(np.mean(shuffled_difference**2))
    point_error = np.linalg.norm(difference, axis=2)
    corner_width = np.linalg.norm(
        target_points[:, LEGACY_RIGHT_CORNER]
        - target_points[:, LEGACY_LEFT_CORNER],
        axis=1,
    )
    corner_width = np.maximum(corner_width, 1e-6)
    target_std = float(np.std(target_points))
    prediction_std = float(np.std(pred_points))
    target_teeth = np.clip(target[:, 80], 0.0, 1.0)
    predicted_teeth = np.clip(prediction[:, 80], 0.0, 1.0)
    shuffled_teeth = np.clip(shuffled_prediction[:, 80], 0.0, 1.0)
    teeth_mae = float(np.mean(np.abs(predicted_teeth - target_teeth)))
    shuffled_teeth_mae = float(
        np.mean(np.abs(shuffled_teeth - target_teeth))
    )
    return {
        "samples": int(len(target)),
        "coord_mse": coord_mse,
        "coord_rmse": float(np.sqrt(coord_mse)),
        "mean_point_error": float(np.mean(point_error)),
        "corner_width_normalized_error": float(
            np.mean(point_error / corner_width[:, None])
        ),
        "prediction_to_target_std_ratio": (
            prediction_std / max(target_std, 1e-10)
        ),
        "teeth_mae": teeth_mae,
        "teeth_corr": pearson(predicted_teeth, target_teeth),
        "shuffled_coord_mse": shuffled_coord_mse,
        "audio_shuffle_coord_mse_increase": (
            shuffled_coord_mse - coord_mse
        ),
        "shuffled_teeth_mae": shuffled_teeth_mae,
        "audio_shuffle_teeth_mae_increase": (
            shuffled_teeth_mae - teeth_mae
        ),
    }


def mean_baseline_metrics(target: np.ndarray) -> dict[str, float]:
    prediction = np.broadcast_to(
        target.mean(axis=0, keepdims=True),
        target.shape,
    ).copy()
    return geometry_metrics(prediction, target, prediction)


def load_one_legacy_target(
    geometry_root: Path,
    cache_root: Path,
    clip,
) -> tuple[str, np.ndarray]:
    clip_root = geometry_root / clip.clip_id
    cache_path = cache_root / clip.clip_id / "geometry81.npy"
    if cache_path.exists():
        array = np.load(cache_path)
        if array.shape != (clip.frame_count, 81):
            raise ValueError(
                f"Invalid legacy compact cache at {cache_path}: "
                f"{array.shape}"
            )
    else:
        rows = [
            load_geometry81(
                clip_root
                / f"{clip.clip_id}_f{frame_idx:06d}_mask.npy"
            )
            for frame_idx in range(clip.frame_count)
        ]
        array = np.stack(rows).astype(np.float32)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, array)
    return clip.clip_id, np.asarray(
        array,
        dtype=np.float32,
    )


def load_legacy_targets(
    geometry_root: Path,
    cache_root: Path,
    clips,
    workers: int = 8,
) -> dict[str, np.ndarray]:
    targets: dict[str, np.ndarray] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, int(workers))
    ) as executor:
        futures = [
            executor.submit(
                load_one_legacy_target,
                geometry_root,
                cache_root,
                clip,
            )
            for clip in clips
        ]
        for future in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc="legacy_targets",
        ):
            clip_id, array = future.result()
            targets[clip_id] = array
    return targets


def main() -> None:
    args = parse_args()
    for path in (
        args.old_geometry_checkpoint,
        args.old_teeth_checkpoint,
        args.new_checkpoint,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    new_payload = torch.load(
        args.new_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    new_cfg = AudioGeometryV2Config(**new_payload["config"])
    new_cfg.audio_feature_root = str(
        args.data_root / "processed" / "features_layer6"
    )
    new_cfg.geometry_metadata_root = str(
        args.data_root / "processed" / "roi_metadata_frontal2d_v2"
    )
    new_cfg.split_path = str(
        args.data_root / "splits" / "hdtf_identity_split_v1.json"
    )
    dataset = CompactAudioGeometryDataset(new_cfg, "test")
    evaluation_dataset = dataset
    if args.max_samples > 0 and args.max_samples < len(dataset):
        indices = np.linspace(
            0,
            len(dataset) - 1,
            args.max_samples,
            dtype=np.int64,
        ).tolist()
        evaluation_dataset = Subset(dataset, indices)
    loader = DataLoader(
        evaluation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    old_geometry_payload = torch.load(
        args.old_geometry_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    old_teeth_payload = torch.load(
        args.old_teeth_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    old_geometry_model = build_old_geometry_model(
        old_geometry_payload["config"],
        device,
    )
    old_geometry_model.load_state_dict(
        old_geometry_payload["model"],
        strict=True,
    )
    old_geometry_model.eval()
    old_teeth_model = build_old_teeth_model(
        old_teeth_payload["config"],
        device,
    )
    old_teeth_model.load_state_dict(
        old_teeth_payload["model"],
        strict=True,
    )
    old_teeth_model.eval()
    new_model = build_new_model(new_cfg).to(device)
    new_model.load_state_dict(new_payload["model"], strict=True)
    new_model.eval()

    old_target_map = load_legacy_targets(
        args.data_root
        / "processed"
        / "frontalized_facial81_with_only_trainsets",
        args.data_root / "processed" / "legacy_geometry81_compact",
        dataset.clips,
    )
    old_predictions: list[np.ndarray] = []
    old_shuffled_predictions: list[np.ndarray] = []
    old_targets: list[np.ndarray] = []
    new_predictions: list[np.ndarray] = []
    new_shuffled_predictions: list[np.ndarray] = []
    new_targets: list[np.ndarray] = []
    generator = torch.Generator(device=device).manual_seed(20260728)
    with torch.inference_mode():
        for batch in tqdm(loader, desc="regressor_eval"):
            audio = batch["audio_window"].to(device, non_blocking=True)
            target_v2 = batch["geometry"].numpy().astype(np.float32)
            permutation = torch.randperm(
                len(audio),
                generator=generator,
                device=device,
            )
            if len(audio) > 1 and torch.equal(
                permutation,
                torch.arange(len(audio), device=device),
            ):
                permutation = torch.roll(permutation, 1)
            shuffled_audio = audio.index_select(0, permutation)

            old_geometry = old_geometry_model(audio)["geometry"]
            old_teeth = old_teeth_model(audio)["score"]
            old_prediction = torch.cat(
                [old_geometry[:, :80], old_teeth],
                dim=1,
            )
            old_geometry_shuffled = old_geometry_model(
                shuffled_audio
            )["geometry"]
            old_teeth_shuffled = old_teeth_model(
                shuffled_audio
            )["score"]
            old_shuffled = torch.cat(
                [old_geometry_shuffled[:, :80], old_teeth_shuffled],
                dim=1,
            )
            new_prediction = new_model(audio)["geometry"]
            new_shuffled = new_model(shuffled_audio)["geometry"]

            video_ids = list(batch["video_id"])
            frame_indices = batch["frame_idx"].numpy().tolist()
            target_old = np.stack(
                [
                    old_target_map[video_id][int(frame_idx)]
                    for video_id, frame_idx in zip(
                        video_ids,
                        frame_indices,
                    )
                ]
            ).astype(np.float32)
            old_predictions.append(old_prediction.cpu().numpy())
            old_shuffled_predictions.append(old_shuffled.cpu().numpy())
            old_targets.append(target_old)
            new_predictions.append(new_prediction.cpu().numpy())
            new_shuffled_predictions.append(new_shuffled.cpu().numpy())
            new_targets.append(target_v2)

    old_prediction = np.concatenate(old_predictions)
    old_shuffled = np.concatenate(old_shuffled_predictions)
    old_target = np.concatenate(old_targets)
    new_prediction = np.concatenate(new_predictions)
    new_shuffled = np.concatenate(new_shuffled_predictions)
    new_target = np.concatenate(new_targets)
    report = {
        "split": "hdtf_identity_split_v1:test",
        "test_clips": len(dataset.clips),
        "evaluated_samples": int(len(new_target)),
        "old": {
            "name": "A3_arch_control + independent teeth",
            "geometry_contract": "legacy_similarity_geometry81",
            "checkpoint": str(args.old_geometry_checkpoint),
            "teeth_checkpoint": str(args.old_teeth_checkpoint),
            "metrics": geometry_metrics(
                old_prediction,
                old_target,
                old_shuffled,
            ),
            "test_mean_baseline": mean_baseline_metrics(old_target),
        },
        "new": {
            "name": "HDTF audio geometry frontalized2d v2",
            "geometry_contract": "frontalized2d_geometry81_v2",
            "checkpoint": str(args.new_checkpoint),
            "checkpoint_epoch": int(new_payload.get("epoch", -1)),
            "metrics": geometry_metrics(
                new_prediction,
                new_target,
                new_shuffled,
            ),
            "test_mean_baseline": mean_baseline_metrics(new_target),
        },
        "comparison_note": (
            "Both models use the same HDTF test clips and audio windows, "
            "but each is scored against its native geometry contract. "
            "Compare normalized error and mean-baseline improvement more "
            "strongly than raw coordinate MSE."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.output_dir / "metrics.json"
    output_json.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    rows = []
    for key in ("old", "new"):
        item = report[key]
        metrics = item["metrics"]
        baseline = item["test_mean_baseline"]
        improvement = 100.0 * (
            baseline["coord_mse"] - metrics["coord_mse"]
        ) / max(baseline["coord_mse"], 1e-12)
        rows.append(
            "| {name} | {mse:.6f} | {rmse:.6f} | {nme:.6f} | "
            "{teeth:.6f} | {corr:.4f} | {std:.4f} | {improvement:.2f}% | "
            "{shuffle:.6f} |".format(
                name=item["name"],
                mse=metrics["coord_mse"],
                rmse=metrics["coord_rmse"],
                nme=metrics["corner_width_normalized_error"],
                teeth=metrics["teeth_mae"],
                corr=metrics["teeth_corr"],
                std=metrics["prediction_to_target_std_ratio"],
                improvement=improvement,
                shuffle=metrics["audio_shuffle_coord_mse_increase"],
            )
        )
    markdown = "\n".join(
        [
            "# Audio Geometry Regressor Comparison",
            "",
            f"- split: `{report['split']}`",
            f"- test clips: {report['test_clips']}",
            f"- evaluated frames: {report['evaluated_samples']}",
            "",
            "| Model | Coord MSE (lower) | Coord RMSE (lower) | "
            "Corner NME (lower) | Teeth MAE (lower) | "
            "Teeth Corr (higher) | Pred/GT Std | "
            "Mean baseline improvement | Shuffle delta MSE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "Raw coordinate MSE values use different native geometry "
            "contracts. Corner-normalized error and improvement over each "
            "contract's test-mean baseline are the fairer comparisons.",
        ]
    )
    output_md = args.output_dir / "comparison.md"
    output_md.write_text(markdown + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"metrics_json={output_json}")
    print(f"comparison_md={output_md}")


if __name__ == "__main__":
    main()
