from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from .config import Config, load_config
from .dataset import Stage1Dataset
from .evaluate_ablation_teeth import binary_metrics, gap_ratio_to_teeth_score, pearson
from .infer import build_model as build_geometry_model
from .infer import load_checkpoint_config as load_geometry_checkpoint_config
from .losses import inner_lip_gap, outer_lip_gap
from .topology import MouthTopology
from .train import make_loader, split_dataset
from .train_teeth_scalar import build_model as build_teeth_model


RUN_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate A3_arch geometry plus an independent teeth scalar regressor.")
    parser.add_argument("--geometry-checkpoint", type=Path, required=True)
    parser.add_argument("--geometry-config", type=Path, default=Path("configs/ablations/a3_arch_control.yaml"))
    parser.add_argument("--teeth-checkpoint", type=Path, required=True)
    parser.add_argument("--teeth-config", type=Path, default=Path("configs/teeth_scalar_a3_arch.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/a3_arch_plus_teeth_scalar_eval"))
    parser.add_argument("--compare-reports", nargs="*", type=Path, default=[])
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--audio-root", type=str, default=None)
    parser.add_argument("--landmark-root", type=str, default=None)
    parser.add_argument("--label-path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.exists():
        return path
    candidate = RUN_ROOT / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(path)


def resolve_output_dir(path: Path) -> Path:
    return path if path.is_absolute() else RUN_ROOT / path


def override_paths(cfg: Config, args: argparse.Namespace) -> None:
    if args.audio_root:
        cfg.data.audio_root = args.audio_root
    if args.landmark_root:
        cfg.data.landmark_root = args.landmark_root
    if args.label_path:
        cfg.ablation.label_path = args.label_path


def load_teeth_checkpoint_config(ckpt_path: Path, fallback_cfg: Config) -> tuple[dict[str, object], Config]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", fallback_cfg)
    if not isinstance(cfg, Config):
        cfg = fallback_cfg
    return ckpt, cfg


def evaluate_combined(args: argparse.Namespace) -> dict[str, float | int | str]:
    geometry_ckpt_path = resolve_path(args.geometry_checkpoint)
    geometry_cfg_path = resolve_path(args.geometry_config)
    teeth_ckpt_path = resolve_path(args.teeth_checkpoint)
    teeth_cfg_path = resolve_path(args.teeth_config)

    geometry_fallback = load_config(geometry_cfg_path)
    geometry_ckpt, geometry_cfg = load_geometry_checkpoint_config(geometry_ckpt_path, geometry_fallback)
    override_paths(geometry_cfg, args)

    teeth_fallback = load_config(teeth_cfg_path)
    teeth_ckpt, teeth_cfg = load_teeth_checkpoint_config(teeth_ckpt_path, teeth_fallback)

    device = torch.device(args.device)
    dataset = Stage1Dataset(geometry_cfg, split_name="all")
    _, val_ds = split_dataset(dataset, val_ratio=args.val_ratio, seed=geometry_cfg.train.seed)
    batch_size = args.batch_size or geometry_cfg.train.batch_size
    loader = make_loader(val_ds, batch_size=batch_size, shuffle=False)

    geometry_model = build_geometry_model(geometry_cfg, device)
    geometry_model.load_state_dict(geometry_ckpt["model"])
    geometry_model.eval()

    teeth_model = build_teeth_model(teeth_cfg, device)
    teeth_model.load_state_dict(teeth_ckpt["model"])
    teeth_model.eval()

    topo = MouthTopology(num_points=geometry_cfg.data.num_points)
    inner_nodes = torch.as_tensor(topo.inner_nodes, device=device, dtype=torch.long)
    outer_nodes = torch.as_tensor(topo.outer_nodes, device=device, dtype=torch.long)

    coord_sse = 0.0
    coord_count = 0
    inner_sse = 0.0
    inner_count = 0
    outer_sse = 0.0
    outer_count = 0

    pred_teeth_all: list[np.ndarray] = []
    target_teeth_all: list[np.ndarray] = []
    pred_inner_gap_all: list[np.ndarray] = []
    target_inner_gap_all: list[np.ndarray] = []
    pred_outer_gap_all: list[np.ndarray] = []
    target_outer_gap_all: list[np.ndarray] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break

            audio = batch.audio_window_seq.to(device, non_blocking=True)
            target_coords = batch.coords.to(device, non_blocking=True)
            target_teeth = batch.teeth.to(device, non_blocking=True)

            geometry_outputs = geometry_model(audio)
            teeth_outputs = teeth_model(audio)
            pred_coords = geometry_outputs["coords"]
            pred_teeth = teeth_outputs["score"]

            diff = pred_coords - target_coords
            coord_sse += float((diff**2).sum().detach().cpu())
            coord_count += int(diff.numel())

            inner_diff = pred_coords.index_select(-2, inner_nodes) - target_coords.index_select(-2, inner_nodes)
            outer_diff = pred_coords.index_select(-2, outer_nodes) - target_coords.index_select(-2, outer_nodes)
            inner_sse += float((inner_diff**2).sum().detach().cpu())
            inner_count += int(inner_diff.numel())
            outer_sse += float((outer_diff**2).sum().detach().cpu())
            outer_count += int(outer_diff.numel())

            pred_teeth_all.append(pred_teeth.squeeze(-1).detach().cpu().numpy())
            target_teeth_all.append(target_teeth.squeeze(-1).detach().cpu().numpy())
            pred_inner_gap_all.append(inner_lip_gap(pred_coords.unsqueeze(1), topo).squeeze(1).detach().cpu().numpy())
            target_inner_gap_all.append(inner_lip_gap(target_coords.unsqueeze(1), topo).squeeze(1).detach().cpu().numpy())
            pred_outer_gap_all.append(outer_lip_gap(pred_coords.unsqueeze(1), topo).squeeze(1).detach().cpu().numpy())
            target_outer_gap_all.append(outer_lip_gap(target_coords.unsqueeze(1), topo).squeeze(1).detach().cpu().numpy())

    pred_teeth_np = np.concatenate(pred_teeth_all) if pred_teeth_all else np.empty((0,), dtype=np.float32)
    target_teeth_np = np.concatenate(target_teeth_all) if target_teeth_all else np.empty((0,), dtype=np.float32)
    pred_inner_gap_np = np.concatenate(pred_inner_gap_all) if pred_inner_gap_all else np.empty((0,), dtype=np.float32)
    target_inner_gap_np = np.concatenate(target_inner_gap_all) if target_inner_gap_all else np.empty((0,), dtype=np.float32)
    pred_outer_gap_np = np.concatenate(pred_outer_gap_all) if pred_outer_gap_all else np.empty((0,), dtype=np.float32)
    target_outer_gap_np = np.concatenate(target_outer_gap_all) if target_outer_gap_all else np.empty((0,), dtype=np.float32)
    implicit_teeth_np = gap_ratio_to_teeth_score(pred_inner_gap_np, pred_outer_gap_np)

    row: dict[str, float | int | str] = {
        "scenario": "A3_arch_plus_independent_teeth_scalar",
        "checkpoint": f"geometry={geometry_ckpt_path}; teeth={teeth_ckpt_path}",
        "epoch": int(geometry_ckpt.get("epoch", -1)),
        "teeth_epoch": int(teeth_ckpt.get("epoch", -1)),
        "n_val": int(len(target_teeth_np)),
        "shared_val_frames": True,
        "n_shared_val_keys": int(len(target_teeth_np)),
        "coord_mse": coord_sse / max(coord_count, 1),
        "coord_rmse": math.sqrt(coord_sse / max(coord_count, 1)),
        "inner_coord_mse": inner_sse / max(inner_count, 1),
        "outer_coord_mse": outer_sse / max(outer_count, 1),
        "teeth_mae": float(np.mean(np.abs(pred_teeth_np - target_teeth_np))) if len(target_teeth_np) else math.nan,
        "teeth_mse": float(np.mean((pred_teeth_np - target_teeth_np) ** 2)) if len(target_teeth_np) else math.nan,
        "pred_teeth_mean": float(pred_teeth_np.mean()) if len(pred_teeth_np) else math.nan,
        "target_teeth_mean": float(target_teeth_np.mean()) if len(target_teeth_np) else math.nan,
        "pred_teeth_target_corr": pearson(pred_teeth_np, target_teeth_np),
        "pred_teeth_target_inner_gap_corr": pearson(pred_teeth_np, target_inner_gap_np),
        "pred_teeth_pred_inner_gap_corr": pearson(pred_teeth_np, pred_inner_gap_np),
        "pred_inner_gap_target_inner_gap_corr": pearson(pred_inner_gap_np, target_inner_gap_np),
        "pred_outer_gap_target_outer_gap_corr": pearson(pred_outer_gap_np, target_outer_gap_np),
        "implicit_gap_teeth_mae": float(np.mean(np.abs(implicit_teeth_np - target_teeth_np)))
        if len(target_teeth_np)
        else math.nan,
        "implicit_gap_teeth_mse": float(np.mean((implicit_teeth_np - target_teeth_np) ** 2))
        if len(target_teeth_np)
        else math.nan,
        "implicit_gap_teeth_corr": pearson(implicit_teeth_np, target_teeth_np),
    }
    row.update(binary_metrics(target_teeth_np, pred_teeth_np, threshold=args.threshold))
    row.update(
        {
            f"implicit_gap_{key}": value
            for key, value in binary_metrics(target_teeth_np, implicit_teeth_np, threshold=args.threshold).items()
        }
    )
    row["control_inner_gap_delta_0_to_1"] = math.nan
    row["control_outer_l2_0_to_1"] = math.nan
    row["control_selectivity"] = math.nan
    return row


def read_report_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def as_float(row: dict[str, object], key: str) -> float:
    try:
        return float(row.get(key, "nan"))
    except (TypeError, ValueError):
        return math.nan


def fmt(value: float, digits: int = 6) -> str:
    if not math.isfinite(value):
        return "nan"
    return f"{value:.{digits}f}"


def pct_delta(value: float, baseline: float) -> str:
    if not math.isfinite(value) or not math.isfinite(baseline) or abs(baseline) < 1e-12:
        return "nan"
    return f"{(value - baseline) / baseline * 100.0:+.2f}%"


def write_markdown(path: Path, rows: list[dict[str, object]]) -> None:
    selected = [
        "A0_baseline_ctx5",
        "A3_arch_control",
        "A3_learned_fusion",
        "A5_scalar_only",
        "A3_arch_plus_independent_teeth_scalar",
    ]
    by_name = {str(row.get("scenario")): row for row in rows}
    table_rows = [by_name[name] for name in selected if name in by_name]
    if "A3_arch_plus_independent_teeth_scalar" not in by_name:
        table_rows.append(rows[-1])

    baseline = by_name.get("A0_baseline_ctx5", table_rows[0] if table_rows else {})
    base_coord = as_float(baseline, "coord_mse")
    base_teeth_mae = as_float(baseline, "teeth_mae")

    lines = [
        "# A3 Arch + Independent Teeth Scalar Evaluation",
        "",
        "동일한 validation split에서 A3_arch geometry checkpoint와 별도 teeth scalar regressor를 조합해 평가했습니다.",
        "이 조합은 inference-time 결합이며, teeth scalar 학습 gradient는 geometry 모델에 전달되지 않습니다.",
        "",
        "## Core Metrics",
        "",
        "| Scenario | n_val | Coord MSE ↓ | Δ Coord vs A0 | Teeth MAE ↓ | Δ Teeth MAE vs A0 | Teeth Corr ↑ | Teeth AUC ↑ | Teeth AP ↑ | F1@0.5 ↑ | Best F1 ↑ | Pred Mean | Target Mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table_rows:
        coord = as_float(row, "coord_mse")
        teeth_mae = as_float(row, "teeth_mae")
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("scenario", "")),
                    str(row.get("n_val", "")),
                    fmt(coord, 9),
                    pct_delta(coord, base_coord),
                    fmt(teeth_mae, 6),
                    pct_delta(teeth_mae, base_teeth_mae),
                    fmt(as_float(row, "pred_teeth_target_corr"), 4),
                    fmt(as_float(row, "teeth_auc"), 4),
                    fmt(as_float(row, "teeth_ap"), 4),
                    fmt(as_float(row, "teeth_f1"), 4),
                    fmt(as_float(row, "teeth_best_f1"), 4),
                    fmt(as_float(row, "pred_teeth_mean"), 4),
                    fmt(as_float(row, "target_teeth_mean"), 4),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Metric Meaning",
            "",
            "- `Coord MSE`: 40개 mouth landmark 좌표의 평균 제곱 오차입니다. 낮을수록 geometry regression이 좋습니다.",
            "- `Teeth MAE/MSE`: 예측 teeth scalar와 GT teeth scalar의 오차입니다. 낮을수록 scalar regression이 좋습니다.",
            "- `Teeth Corr`: 예측 scalar와 GT scalar의 Pearson correlation입니다. 높을수록 연속적인 치아 노출 변화 추적이 좋습니다.",
            "- `Teeth AUC/AP`: GT scalar를 `> 0` 기준 binary visibility로 보고, 예측 scalar의 ranking 품질을 본 값입니다.",
            "- `F1@0.5`: threshold 0.5로 teeth visible 여부를 자른 F1입니다.",
            "- `Best F1`: validation set에서 가능한 threshold를 훑었을 때의 최대 F1입니다. scalar가 calibration은 안 맞아도 ranking이 좋은지 확인하는 보조 지표입니다.",
            "",
            "## Interpretation",
            "",
            "- `A3_arch_plus_independent_teeth_scalar`의 geometry metric은 A3_arch와 같아야 정상입니다. scalar 모델이 geometry graph 밖에 있기 때문입니다.",
            "- 이 row에서 teeth metric만 개선된다면, 논문 주장 방향은 `geometry 성능 향상`이 아니라 `geometry를 건드리지 않는 독립 teeth scalar representation`으로 잡는 것이 안전합니다.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = resolve_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    combined_row = evaluate_combined(args)
    rows: list[dict[str, object]] = []
    for report in args.compare_reports:
        rows.extend(read_report_rows(resolve_path(report)))
    rows.append(combined_row)

    csv_path = output_dir / "a3_arch_plus_teeth_scalar_report.csv"
    md_path = output_dir / "a3_arch_plus_teeth_scalar_comparison.md"
    write_csv(csv_path, rows)
    write_markdown(md_path, rows)
    print(f"saved_csv={csv_path}")
    print(f"saved_markdown={md_path}")
    print(f"combined_coord_mse={combined_row['coord_mse']}")
    print(f"combined_teeth_mae={combined_row['teeth_mae']}")
    print(f"combined_teeth_corr={combined_row['pred_teeth_target_corr']}")
    print(f"combined_teeth_auc={combined_row['teeth_auc']}")


if __name__ == "__main__":
    main()
