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
from .infer import build_model, load_checkpoint_config
from .losses import inner_lip_gap, outer_lip_gap
from .topology import MouthTopology
from .train import make_loader, split_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCENARIOS = [
    "a0_baseline_ctx5",
    "a1_tail_rounded",
    "a2_multi_window",
    "a3_speed_aware",
    "a4_tail_rounded_speed_aware",
    "a5_scalar_only",
    "a6_rounded_latent_disentangle",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ablation checkpoints with landmark and explicit teeth-scalar metrics."
    )
    parser.add_argument("--run-root", type=Path, default=Path("runs/ec2_ablations"))
    parser.add_argument(
        "--run-roots",
        nargs="*",
        type=Path,
        default=None,
        help="Optional ordered checkpoint roots. The first root containing each scenario is used.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--audio-root", type=str, default=None)
    parser.add_argument("--landmark-root", type=str, default=None)
    parser.add_argument("--label-path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--scenarios", nargs="*", default=SCENARIOS)
    parser.add_argument(
        "--shared-val-frames",
        action="store_true",
        help="Evaluate every scenario only on the intersection of validation (video_id, frame_idx) keys.",
    )
    return parser.parse_args()


def find_checkpoint(run_roots: list[Path], scenario: str) -> Path:
    searched: list[str] = []
    for run_root in run_roots:
        matches = sorted(run_root.glob(f"{scenario}__*/best.pt"))
        searched.append(str(run_root))
        if matches:
            return matches[-1]
    raise FileNotFoundError(f"No best.pt found for scenario={scenario} under run_roots={searched}")


def override_paths(cfg: Config, args: argparse.Namespace) -> None:
    if args.audio_root:
        cfg.data.audio_root = args.audio_root
    if args.landmark_root:
        cfg.data.landmark_root = args.landmark_root
    if args.label_path:
        cfg.ablation.label_path = args.label_path


def sample_key(dataset: Stage1Dataset, index: int) -> tuple[str, int]:
    item = dataset.items[int(index)]
    return str(item["video_id"]), int(item["frame_idx"])


def validation_keys_for_config(cfg: Config, args: argparse.Namespace) -> set[tuple[str, int]]:
    dataset = Stage1Dataset(cfg, split_name="all")
    _, val_ds = split_dataset(dataset, val_ratio=args.val_ratio, seed=cfg.train.seed)
    return {sample_key(dataset, index) for index in val_ds.indices}


def compute_shared_validation_keys(
    checkpoint_plan: list[tuple[str, Path, Path]],
    args: argparse.Namespace,
) -> set[tuple[str, int]]:
    shared: set[tuple[str, int]] | None = None
    for scenario, ckpt_path, fallback_config in checkpoint_plan:
        fallback = load_config(fallback_config)
        _, cfg = load_checkpoint_config(ckpt_path, fallback)
        override_paths(cfg, args)
        keys = validation_keys_for_config(cfg, args)
        print(f"shared_val_scan={scenario} n_val_keys={len(keys)}")
        shared = keys if shared is None else shared & keys
    out = shared or set()
    print(f"shared_val_intersection={len(out)}")
    if not out:
        raise RuntimeError("No shared validation frames found across requested scenarios.")
    return out


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return math.nan
    x = x[valid]
    y = y[valid]
    if x.std() < 1e-12 or y.std() < 1e-12:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def roc_auc_score_binary(target: np.ndarray, score: np.ndarray) -> float:
    target = np.asarray(target, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    pos = target == 1
    neg = target == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan

    order = np.argsort(score)
    ranks = np.empty_like(score, dtype=np.float64)
    i = 0
    while i < len(score):
        j = i + 1
        while j < len(score) and score[order[j]] == score[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = ranks[pos].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision_binary(target: np.ndarray, score: np.ndarray) -> float:
    target = np.asarray(target, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    n_pos = int(target.sum())
    if n_pos == 0:
        return math.nan
    order = np.argsort(-score)
    sorted_target = target[order]
    precision = np.cumsum(sorted_target) / np.arange(1, len(sorted_target) + 1)
    return float((precision * sorted_target).sum() / n_pos)


def binary_metrics(target_score: np.ndarray, pred_score: np.ndarray, threshold: float) -> dict[str, float]:
    target = (target_score > 0.0).astype(np.int64)
    pred = (pred_score >= threshold).astype(np.int64)
    tp = int(((target == 1) & (pred == 1)).sum())
    tn = int(((target == 0) & (pred == 0)).sum())
    fp = int(((target == 0) & (pred == 1)).sum())
    fn = int(((target == 1) & (pred == 0)).sum())
    total = max(len(target), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    best_f1 = 0.0
    best_threshold = float(threshold)
    if len(pred_score):
        candidates = np.unique(np.concatenate([pred_score, np.asarray([threshold], dtype=pred_score.dtype)]))
        for candidate in candidates:
            candidate_pred = (pred_score >= float(candidate)).astype(np.int64)
            c_tp = int(((target == 1) & (candidate_pred == 1)).sum())
            c_fp = int(((target == 0) & (candidate_pred == 1)).sum())
            c_fn = int(((target == 1) & (candidate_pred == 0)).sum())
            c_precision = c_tp / max(c_tp + c_fp, 1)
            c_recall = c_tp / max(c_tp + c_fn, 1)
            c_f1 = 2.0 * c_precision * c_recall / max(c_precision + c_recall, 1e-12)
            if c_f1 > best_f1:
                best_f1 = c_f1
                best_threshold = float(candidate)

    return {
        "teeth_acc": (tp + tn) / total,
        "teeth_precision": precision,
        "teeth_recall": recall,
        "teeth_f1": f1,
        "teeth_best_f1": best_f1,
        "teeth_best_threshold": best_threshold,
        "teeth_auc": roc_auc_score_binary(target, pred_score),
        "teeth_ap": average_precision_binary(target, pred_score),
        "target_pos_rate": float(target.mean()) if len(target) else math.nan,
        "pred_pos_rate": float(pred.mean()) if len(pred) else math.nan,
    }


def gap_ratio_to_teeth_score(inner_gap: np.ndarray, outer_gap: np.ndarray) -> np.ndarray:
    ratio = np.asarray(inner_gap, dtype=np.float64) / np.maximum(np.asarray(outer_gap, dtype=np.float64), 1e-6)
    # Match the training prior in losses.py: target teeth roughly expands the inner/outer gap ratio.
    return np.clip((ratio - 0.02) / 0.72, 0.0, 1.0)


def raw_decode_with_forced_teeth(
    model: torch.nn.Module,
    audio_window_seq: torch.Tensor,
    teeth_value: float,
) -> torch.Tensor:
    frame_token = model.audio_encoder(audio_window_seq)
    latent = model.latent_proj(frame_token)
    decoder = model.decoder
    bsz = latent.shape[0]

    node_base = decoder.node_queries.unsqueeze(0).expand(bsz, -1, -1)
    node_cond = decoder.audio_to_node(latent).unsqueeze(1)
    nodes = node_base + node_cond
    for layer in decoder.graph:
        nodes = layer(nodes)
    coords = decoder.coord_head(nodes)
    if decoder.predict_delta_from_mean:
        coords = coords + decoder.mean_shape.view(1, decoder.num_points, 2)

    forced = torch.full((bsz, 1), float(teeth_value), device=coords.device, dtype=coords.dtype)
    return decoder._apply_teeth_control(coords, forced)


def evaluate_checkpoint(
    ckpt_path: Path,
    fallback_config: Path,
    args: argparse.Namespace,
    shared_val_keys: set[tuple[str, int]] | None = None,
) -> dict[str, float | int | str]:
    fallback = load_config(fallback_config)
    ckpt, cfg = load_checkpoint_config(ckpt_path, fallback)
    override_paths(cfg, args)

    device = torch.device(args.device)
    dataset = Stage1Dataset(cfg, split_name="all")
    _, val_ds = split_dataset(dataset, val_ratio=args.val_ratio, seed=cfg.train.seed)
    if shared_val_keys is not None:
        filtered_indices = [
            int(index)
            for index in val_ds.indices
            if sample_key(dataset, int(index)) in shared_val_keys
        ]
        val_ds = Subset(dataset, filtered_indices)
    batch_size = args.batch_size or cfg.train.batch_size
    loader = make_loader(val_ds, batch_size=batch_size, shuffle=False)

    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    topo = MouthTopology(num_points=cfg.data.num_points)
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
    control_inner_delta: list[np.ndarray] = []
    control_outer_l2: list[np.ndarray] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            audio = batch.audio_window_seq.to(device, non_blocking=True)
            target_coords = batch.coords.to(device, non_blocking=True)
            target_teeth = batch.teeth.to(device, non_blocking=True)

            outputs = model(audio)
            pred_coords = outputs["coords"]
            pred_teeth = outputs["teeth"]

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

            if bool(getattr(cfg.model, "predict_teeth", False)) and bool(getattr(cfg.model, "use_teeth_control", False)):
                coords0 = raw_decode_with_forced_teeth(model, audio, teeth_value=0.0)
                coords1 = raw_decode_with_forced_teeth(model, audio, teeth_value=1.0)
                gap0 = inner_lip_gap(coords0.unsqueeze(1), topo).squeeze(1)
                gap1 = inner_lip_gap(coords1.unsqueeze(1), topo).squeeze(1)
                outer0 = coords0.index_select(-2, outer_nodes)
                outer1 = coords1.index_select(-2, outer_nodes)
                control_inner_delta.append((gap1 - gap0).detach().cpu().numpy())
                control_outer_l2.append(torch.linalg.norm(outer1 - outer0, dim=-1).mean(dim=-1).detach().cpu().numpy())

    pred_teeth_np = np.concatenate(pred_teeth_all) if pred_teeth_all else np.empty((0,), dtype=np.float32)
    target_teeth_np = np.concatenate(target_teeth_all) if target_teeth_all else np.empty((0,), dtype=np.float32)
    pred_inner_gap_np = np.concatenate(pred_inner_gap_all) if pred_inner_gap_all else np.empty((0,), dtype=np.float32)
    target_inner_gap_np = np.concatenate(target_inner_gap_all) if target_inner_gap_all else np.empty((0,), dtype=np.float32)
    pred_outer_gap_np = np.concatenate(pred_outer_gap_all) if pred_outer_gap_all else np.empty((0,), dtype=np.float32)
    target_outer_gap_np = np.concatenate(target_outer_gap_all) if target_outer_gap_all else np.empty((0,), dtype=np.float32)
    implicit_teeth_np = gap_ratio_to_teeth_score(pred_inner_gap_np, pred_outer_gap_np)

    row: dict[str, float | int | str] = {
        "scenario": str(cfg.ablation.name),
        "checkpoint": str(ckpt_path),
        "epoch": int(ckpt.get("epoch", -1)),
        "n_val": int(len(target_teeth_np)),
        "shared_val_frames": bool(shared_val_keys is not None),
        "n_shared_val_keys": int(len(shared_val_keys)) if shared_val_keys is not None else 0,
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

    if control_inner_delta:
        inner_delta_np = np.concatenate(control_inner_delta)
        outer_l2_np = np.concatenate(control_outer_l2)
        row["control_inner_gap_delta_0_to_1"] = float(inner_delta_np.mean())
        row["control_outer_l2_0_to_1"] = float(outer_l2_np.mean())
        row["control_selectivity"] = float(inner_delta_np.mean() / max(float(outer_l2_np.mean()), 1e-12))
    else:
        row["control_inner_gap_delta_0_to_1"] = math.nan
        row["control_outer_l2_0_to_1"] = math.nan
        row["control_selectivity"] = math.nan
    return row


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    run_roots = [path.resolve() for path in (args.run_roots or [args.run_root])]
    output = args.output or (run_roots[0] / "ablation_teeth_scalar_report.csv")
    checkpoint_plan: list[tuple[str, Path, Path]] = []
    for scenario in args.scenarios:
        ckpt_path = find_checkpoint(run_roots, scenario)
        fallback_cfg = PROJECT_ROOT / "configs/ablations" / f"{scenario}.yaml"
        checkpoint_plan.append((scenario, ckpt_path, fallback_cfg))

    shared_val_keys = compute_shared_validation_keys(checkpoint_plan, args) if args.shared_val_frames else None

    rows: list[dict[str, float | int | str]] = []
    for scenario, ckpt_path, fallback_cfg in checkpoint_plan:
        print(f"evaluating={scenario} checkpoint={ckpt_path}")
        rows.append(evaluate_checkpoint(ckpt_path, fallback_cfg, args, shared_val_keys=shared_val_keys))
    write_csv(output, rows)
    print(f"saved_report={output}")


if __name__ == "__main__":
    main()
