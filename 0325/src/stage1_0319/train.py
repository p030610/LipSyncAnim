from __future__ import annotations

import argparse
import csv
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .config import Config, load_config
from .dataset import Stage1Batch, Stage1Dataset, stage1_collate
from .losses import (
    aperture_loss,
    center_loss,
    closed_inner_lip_loss,
    coord_loss_for_nodes,
    edge_length_loss,
    gap_l1_loss,
    inner_lip_gap,
    inner_lip_containment_loss,
    inner_outer_ratio_loss,
    inner_teeth_loss,
    laplacian_loss,
    outer_lip_gap,
    outer_teeth_loss,
    rounded_latent_triplet_loss,
    rounded_tail_geometry_loss,
    teeth_loss,
)
from .models import Stage1StructuredAudioToLandmark
from .topology import MouthTopology

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUN_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class EpochMetrics:
    loss: float
    coord_loss: float
    inner_coord_loss: float
    outer_coord_loss: float
    teeth_loss: float
    inner_teeth_loss: float
    outer_teeth_loss: float
    ratio_loss: float
    center_loss: float
    closure_loss: float
    containment_loss: float
    edge_loss: float
    laplacian_loss: float
    aperture_loss: float
    velocity_loss: float
    rounded_tail_loss: float
    triplet_loss: float
    inner_gap_l1: float
    outer_gap_l1: float
    teeth_inner_corr: float
    teeth_outer_corr: float
    coord_rmse: float
    num_batches: int


@dataclass
class VisualizationPayload:
    pred_coords: np.ndarray
    target_coords: np.ndarray
    pred_teeth: np.ndarray
    target_teeth: np.ndarray
    rmse: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train clean stage1 reimplementation.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for config.train.epochs")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--audio-root", type=str, default=None, help="Override config.data.audio_root")
    parser.add_argument("--landmark-root", type=str, default=None, help="Override config.data.landmark_root")
    parser.add_argument("--label-path", type=str, default=None, help="Override config.ablation.label_path")
    parser.add_argument("--output-dir", type=str, default=None, help="Override config.project.output_dir")
    return parser.parse_args()


def masked_coord_loss(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    frame_mask = valid_mask[:, :, None, None]
    diff = (pred - target) ** 2
    denom = frame_mask.sum() * pred.shape[2] * pred.shape[3]
    denom = denom.clamp_min(1.0)
    return (diff * frame_mask).sum() / denom


def velocity_loss(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    if pred.shape[1] < 2:
        return pred.new_tensor(0.0)
    pred_vel = pred[:, 1:] - pred[:, :-1]
    target_vel = target[:, 1:] - target[:, :-1]
    pair_mask = (valid_mask[:, 1:] * valid_mask[:, :-1])[:, :, None, None]
    denom = pair_mask.sum() * pred.shape[2] * pred.shape[3]
    denom = denom.clamp_min(1.0)
    return (((pred_vel - target_vel) ** 2) * pair_mask).sum() / denom


def masked_coord_rmse(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(masked_coord_loss(pred, target, valid_mask).clamp_min(1e-12))


def pearson_corrcoef(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or y.size == 0 or x.size != y.size:
        return 0.0
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    x_std = np.sqrt(np.mean(x_centered**2))
    y_std = np.sqrt(np.mean(y_centered**2))
    if x_std < 1e-8 or y_std < 1e-8:
        return 0.0
    return float(np.mean((x_centered / x_std) * (y_centered / y_std)))


def build_model(cfg: Config, device: torch.device) -> Stage1StructuredAudioToLandmark:
    audio_mode = str(getattr(cfg.ablation, "audio_mode", "fixed")).lower()
    fusion_branches = len(getattr(cfg.ablation, "multi_window_contexts", [1, 2, 4])) if audio_mode != "fixed" else 1
    return Stage1StructuredAudioToLandmark(
        feature_dim=cfg.data.feature_dim,
        hidden_dim=cfg.model.hidden_dim,
        latent_dim=cfg.model.latent_dim,
        node_dim=cfg.model.node_dim,
        num_points=cfg.data.num_points,
        temporal_layers=cfg.model.temporal_layers,
        graph_layers=cfg.model.graph_layers,
        dropout=cfg.model.dropout,
        predict_delta_from_mean=cfg.model.predict_delta_from_mean,
        use_teeth_control=cfg.model.use_teeth_control,
        predict_teeth=getattr(cfg.model, "predict_teeth", False),
        audio_fusion=getattr(cfg.model, "audio_fusion", "mean"),
        audio_fusion_branches=fusion_branches,
        audio_fusion_hidden_dim=getattr(cfg.model, "audio_fusion_hidden_dim", 0),
    ).to(device)


def format_lr_token(value: float) -> str:
    token = f"{value:.0e}".replace("+", "")
    return token.replace("-0", "-").replace("+0", "")


def build_run_suffix(cfg: Config) -> str:
    window_size = int(2 * cfg.data.context_frames + 1)
    audio_mode = str(getattr(cfg.ablation, "audio_mode", "fixed")).lower()
    audio_parts = []
    if audio_mode != "fixed":
        contexts = "-".join(str(int(value)) for value in cfg.ablation.multi_window_contexts)
        audio_parts.append(audio_mode)
        audio_parts.append(f"mw{contexts}")
        fusion = str(getattr(cfg.model, "audio_fusion", "mean")).lower()
        if fusion != "mean":
            audio_parts.append(f"fusion{fusion}")
    index_ctx = int(getattr(cfg.ablation, "index_audio_context", 0))
    if index_ctx > 0:
        audio_parts.append(f"idxctx{index_ctx}")
    parts = [
        f"ctx{cfg.data.context_frames}",
        f"win{window_size}",
        *audio_parts,
        f"h{cfg.model.hidden_dim}",
        f"lat{cfg.model.latent_dim}",
        f"g{cfg.model.graph_layers}",
        f"t{cfg.model.temporal_layers}",
        f"bs{cfg.train.batch_size}",
        f"lr{format_lr_token(cfg.train.lr)}",
    ]
    return "_".join(parts)


def resolve_output_dir(cfg: Config) -> Path:
    configured = Path(cfg.project.output_dir)
    base_dir = configured if configured.is_absolute() else RUN_ROOT / configured
    suffix = build_run_suffix(cfg)
    if base_dir.name.endswith(suffix):
        return base_dir
    return base_dir.parent / f"{base_dir.name}__{suffix}"


def split_dataset(dataset: Stage1Dataset, val_ratio: float, seed: int) -> tuple[Subset, Subset]:
    total = len(dataset)
    if total < 2:
        raise RuntimeError("Dataset is too small to split into train/val.")
    val_size = max(1, int(total * val_ratio))
    if val_size >= total:
        val_size = 1
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total, generator=generator).tolist()
    val_indices = perm[:val_size]
    train_indices = perm[val_size:]
    if not train_indices:
        train_indices = perm[: total - 1]
        val_indices = perm[total - 1 :]
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def run_epoch(
    model: Stage1StructuredAudioToLandmark,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    topology: MouthTopology,
    inner_coord_weight: float,
    outer_coord_weight: float,
    teeth_weight: float,
    inner_teeth_weight: float,
    outer_teeth_weight: float,
    ratio_weight: float,
    center_weight: float,
    closure_weight: float,
    containment_weight: float,
    edge_weight: float,
    laplacian_weight: float,
    aperture_weight: float,
    velocity_weight: float,
    rounded_tail_weight: float,
    rounded_inner_width_weight: float,
    rounded_roundness_weight: float,
    rounded_width_ratio_weight: float,
    rounded_aperture_weight: float,
    triplet_weight: float,
    triplet_margin: float,
    max_batches: int | None,
    collect_visualization: bool = False,
) -> tuple[EpochMetrics, VisualizationPayload | None]:
    is_train = optimizer is not None
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_coord = 0.0
    total_inner_coord = 0.0
    total_outer_coord = 0.0
    total_teeth = 0.0
    total_inner_teeth = 0.0
    total_outer_teeth = 0.0
    total_ratio = 0.0
    total_center = 0.0
    total_closure = 0.0
    total_containment = 0.0
    total_edge = 0.0
    total_laplacian = 0.0
    total_aperture = 0.0
    total_velocity = 0.0
    total_rounded_tail = 0.0
    total_triplet = 0.0
    total_inner_gap_l1 = 0.0
    total_outer_gap_l1 = 0.0
    total_coord_rmse = 0.0
    seen_batches = 0
    visualization_payload: VisualizationPayload | None = None
    vis_pred_samples: list[np.ndarray] = []
    vis_target_samples: list[np.ndarray] = []
    vis_rmse_samples: list[float] = []
    vis_seen = 0
    vis_capacity = 10

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            batch = Stage1Batch(
                audio_window_seq=batch.audio_window_seq.to(device, non_blocking=True),
                coords=batch.coords.to(device, non_blocking=True),
                teeth=batch.teeth.to(device, non_blocking=True),
                class_id=batch.class_id.to(device, non_blocking=True),
                rounded_mask=batch.rounded_mask.to(device, non_blocking=True),
                valid_mask=batch.valid_mask.to(device, non_blocking=True),
            )

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(batch.audio_window_seq)
            pred_coords_seq = outputs["coords"].unsqueeze(1)
            target_coords_seq = batch.coords.unsqueeze(1)
            valid_seq = batch.valid_mask.unsqueeze(1)

            coord = masked_coord_loss(pred_coords_seq, target_coords_seq, valid_seq)
            inner_coord = coord_loss_for_nodes(pred_coords_seq, target_coords_seq, topology.inner_nodes, valid_seq)
            outer_coord = coord_loss_for_nodes(pred_coords_seq, target_coords_seq, topology.outer_nodes, valid_seq)
            pred_teeth_seq = outputs["teeth"].unsqueeze(1)
            target_teeth_seq = batch.teeth.unsqueeze(1)
            teeth = teeth_loss(pred_teeth_seq, target_teeth_seq, valid_seq)
            inner_teeth = inner_teeth_loss(pred_coords_seq, target_teeth_seq, topology, valid_seq)
            outer_teeth = outer_teeth_loss(pred_coords_seq, target_teeth_seq, target_coords_seq, topology, valid_seq)
            ratio = inner_outer_ratio_loss(pred_coords_seq, target_teeth_seq, topology, valid_seq)
            center = center_loss(pred_coords_seq, valid_seq)
            closure = closed_inner_lip_loss(pred_coords_seq, target_teeth_seq, topology, valid_seq)
            containment = inner_lip_containment_loss(pred_coords_seq, topology, valid_seq)
            edge = edge_length_loss(pred_coords_seq, target_coords_seq, topology, valid_seq)
            lap = laplacian_loss(pred_coords_seq, target_coords_seq, topology, valid_seq)
            aperture = aperture_loss(pred_coords_seq, target_coords_seq, topology, valid_seq)
            vel = velocity_loss(pred_coords_seq, target_coords_seq, valid_seq)
            rounded_tail = rounded_tail_geometry_loss(
                pred_coords_seq,
                target_coords_seq,
                topology,
                rounded_mask=batch.rounded_mask,
                valid_mask=valid_seq,
                inner_width_weight=rounded_inner_width_weight,
                roundness_weight=rounded_roundness_weight,
                width_ratio_weight=rounded_width_ratio_weight,
                aperture_weight=rounded_aperture_weight,
            )
            triplet = rounded_latent_triplet_loss(
                outputs["latent"],
                rounded_mask=batch.rounded_mask,
                valid_mask=batch.valid_mask,
                margin=triplet_margin,
            )
            pred_inner_gap = inner_lip_gap(pred_coords_seq, topology)
            target_inner_gap = inner_lip_gap(target_coords_seq, topology)
            pred_outer_gap = outer_lip_gap(pred_coords_seq, topology)
            target_outer_gap = outer_lip_gap(target_coords_seq, topology)
            inner_gap_l1 = gap_l1_loss(pred_inner_gap, target_inner_gap, valid_seq)
            outer_gap_l1 = gap_l1_loss(pred_outer_gap, target_outer_gap, valid_seq)
            coord_rmse = masked_coord_rmse(pred_coords_seq, target_coords_seq, valid_seq)
            loss = (
                coord
                + inner_coord_weight * inner_coord
                + outer_coord_weight * outer_coord
                + teeth_weight * teeth
                + inner_teeth_weight * inner_teeth
                + outer_teeth_weight * outer_teeth
                + ratio_weight * ratio
                + center_weight * center
                + closure_weight * closure
                + containment_weight * containment
                + edge_weight * edge
                + laplacian_weight * lap
                + aperture_weight * aperture
                + velocity_weight * vel
                + rounded_tail_weight * rounded_tail
                + triplet_weight * triplet
            )

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += float(loss.detach())
            total_coord += float(coord.detach())
            total_inner_coord += float(inner_coord.detach())
            total_outer_coord += float(outer_coord.detach())
            total_teeth += float(teeth.detach())
            total_inner_teeth += float(inner_teeth.detach())
            total_outer_teeth += float(outer_teeth.detach())
            total_ratio += float(ratio.detach())
            total_center += float(center.detach())
            total_closure += float(closure.detach())
            total_containment += float(containment.detach())
            total_edge += float(edge.detach())
            total_laplacian += float(lap.detach())
            total_aperture += float(aperture.detach())
            total_velocity += float(vel.detach())
            total_rounded_tail += float(rounded_tail.detach())
            total_triplet += float(triplet.detach())
            total_inner_gap_l1 += float(inner_gap_l1.detach())
            total_outer_gap_l1 += float(outer_gap_l1.detach())
            total_coord_rmse += float(coord_rmse.detach())
            seen_batches += 1

            if collect_visualization:
                pred_np = outputs["coords"].detach().cpu().numpy().astype(np.float32)
                target_np = batch.coords.detach().cpu().numpy().astype(np.float32)
                sample_rmse = torch.sqrt(((outputs["coords"] - batch.coords) ** 2).mean(dim=(-1, -2))).detach().cpu().numpy().astype(np.float32)
                for sample_idx in range(pred_np.shape[0]):
                    vis_seen += 1
                    if len(vis_pred_samples) < vis_capacity:
                        vis_pred_samples.append(pred_np[sample_idx].copy())
                        vis_target_samples.append(target_np[sample_idx].copy())
                        vis_rmse_samples.append(float(sample_rmse[sample_idx]))
                    else:
                        replace_idx = random.randrange(vis_seen)
                        if replace_idx < vis_capacity:
                            vis_pred_samples[replace_idx] = pred_np[sample_idx].copy()
                            vis_target_samples[replace_idx] = target_np[sample_idx].copy()
                            vis_rmse_samples[replace_idx] = float(sample_rmse[sample_idx])

    if collect_visualization and vis_pred_samples:
        visualization_payload = VisualizationPayload(
            pred_coords=np.stack(vis_pred_samples, axis=0).astype(np.float32),
            target_coords=np.stack(vis_target_samples, axis=0).astype(np.float32),
            pred_teeth=np.zeros((len(vis_pred_samples),), dtype=np.float32),
            target_teeth=np.zeros((len(vis_pred_samples),), dtype=np.float32),
            rmse=np.asarray(vis_rmse_samples, dtype=np.float32),
        )

    if seen_batches == 0:
        return (
            EpochMetrics(
                loss=0.0,
                coord_loss=0.0,
                inner_coord_loss=0.0,
                outer_coord_loss=0.0,
                teeth_loss=0.0,
                inner_teeth_loss=0.0,
                outer_teeth_loss=0.0,
                ratio_loss=0.0,
                center_loss=0.0,
                closure_loss=0.0,
                containment_loss=0.0,
                edge_loss=0.0,
                laplacian_loss=0.0,
                aperture_loss=0.0,
                velocity_loss=0.0,
                rounded_tail_loss=0.0,
                triplet_loss=0.0,
                inner_gap_l1=0.0,
                outer_gap_l1=0.0,
                teeth_inner_corr=0.0,
                teeth_outer_corr=0.0,
                coord_rmse=0.0,
                num_batches=0,
            ),
            visualization_payload,
        )

    teeth_inner_corr = 0.0
    teeth_outer_corr = 0.0

    return (
        EpochMetrics(
            loss=total_loss / seen_batches,
            coord_loss=total_coord / seen_batches,
            inner_coord_loss=total_inner_coord / seen_batches,
            outer_coord_loss=total_outer_coord / seen_batches,
            teeth_loss=total_teeth / seen_batches,
            inner_teeth_loss=total_inner_teeth / seen_batches,
            outer_teeth_loss=total_outer_teeth / seen_batches,
            ratio_loss=total_ratio / seen_batches,
            center_loss=total_center / seen_batches,
            closure_loss=total_closure / seen_batches,
            containment_loss=total_containment / seen_batches,
            edge_loss=total_edge / seen_batches,
            laplacian_loss=total_laplacian / seen_batches,
            aperture_loss=total_aperture / seen_batches,
            velocity_loss=total_velocity / seen_batches,
            rounded_tail_loss=total_rounded_tail / seen_batches,
            triplet_loss=total_triplet / seen_batches,
            inner_gap_l1=total_inner_gap_l1 / seen_batches,
            outer_gap_l1=total_outer_gap_l1 / seen_batches,
            teeth_inner_corr=teeth_inner_corr,
            teeth_outer_corr=teeth_outer_corr,
            coord_rmse=total_coord_rmse / seen_batches,
            num_batches=seen_batches,
        ),
        visualization_payload,
    )


def make_loader(dataset: Subset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=stage1_collate,
    )


def draw_edges(ax, pts: np.ndarray, edges: list[tuple[int, int]], color: str, linewidth: float, alpha: float) -> None:
    for i, j in edges:
        ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]], color=color, linewidth=linewidth, alpha=alpha, zorder=1)


def draw_frame(ax, pts: np.ndarray, topo: MouthTopology, title: str) -> None:
    draw_edges(ax, pts, topo.outer_loop, color="#1f77b4", linewidth=1.8, alpha=0.9)
    draw_edges(ax, pts, topo.inner_loop, color="#2ca02c", linewidth=1.6, alpha=0.9)
    draw_edges(ax, pts, topo.cross_edges, color="#d62728", linewidth=1.4, alpha=0.85)
    ax.scatter(pts[:, 0], pts[:, 1], s=14, c="#111111", zorder=2)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")


def render_validation_visualization(
    output_dir: Path,
    epoch: int,
    payload: VisualizationPayload,
    topo: MouthTopology,
) -> None:
    import matplotlib.pyplot as plt

    num_examples = int(payload.pred_coords.shape[0])
    if num_examples == 0:
        return
    vis_dir = output_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    triptych_path = vis_dir / f"epoch_{epoch:03d}_val_triptych.png"
    overlay_path = vis_dir / f"epoch_{epoch:03d}_val_overlay.png"

    fig, axes = plt.subplots(num_examples, 3, figsize=(9, 3 * num_examples))
    axes = np.atleast_2d(axes)
    for row in range(num_examples):
        target_pts = payload.target_coords[row]
        pred_pts = payload.pred_coords[row]
        overlay_pts = np.concatenate([target_pts, pred_pts], axis=0)
        rmse = float(payload.rmse[row])
        draw_frame(axes[row, 0], target_pts, topo, title=f"Target #{row + 1}")
        draw_frame(axes[row, 1], pred_pts, topo, title=f"Pred #{row + 1} | RMSE={rmse:.4f}")
        draw_edges(axes[row, 2], target_pts, topo.outer_loop, color="#9ecae1", linewidth=1.5, alpha=0.9)
        draw_edges(axes[row, 2], target_pts, topo.inner_loop, color="#a1d99b", linewidth=1.3, alpha=0.9)
        draw_edges(axes[row, 2], pred_pts, topo.outer_loop, color="#1f77b4", linewidth=1.5, alpha=0.95)
        draw_edges(axes[row, 2], pred_pts, topo.inner_loop, color="#2ca02c", linewidth=1.3, alpha=0.95)
        axes[row, 2].scatter(target_pts[:, 0], target_pts[:, 1], s=12, c="#bbbbbb", zorder=2, label="target")
        axes[row, 2].scatter(pred_pts[:, 0], pred_pts[:, 1], s=12, c="#111111", zorder=3, label="pred")
        axes[row, 2].set_title(f"Overlay #{row + 1} | RMSE={rmse:.4f}", fontsize=10)
        axes[row, 2].set_aspect("equal")
        axes[row, 2].invert_yaxis()
        axes[row, 2].axis("off")
        min_xy = overlay_pts.min(axis=0)
        max_xy = overlay_pts.max(axis=0)
        pad = np.maximum((max_xy - min_xy) * 0.15, 1e-3)
        for col in range(3):
            axes[row, col].set_xlim(min_xy[0] - pad[0], max_xy[0] + pad[0])
            axes[row, col].set_ylim(max_xy[1] + pad[1], min_xy[1] - pad[1])
    plt.tight_layout()
    plt.savefig(triptych_path, dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, num_examples, figsize=(3.2 * num_examples, 3.2))
    axes = np.atleast_1d(axes)
    for idx, ax in enumerate(axes):
        target_pts = payload.target_coords[idx]
        pred_pts = payload.pred_coords[idx]
        overlay_pts = np.concatenate([target_pts, pred_pts], axis=0)
        draw_edges(ax, target_pts, topo.outer_loop, color="#9ecae1", linewidth=1.6, alpha=0.95)
        draw_edges(ax, target_pts, topo.inner_loop, color="#a1d99b", linewidth=1.4, alpha=0.95)
        draw_edges(ax, pred_pts, topo.outer_loop, color="#1f77b4", linewidth=1.6, alpha=0.95)
        draw_edges(ax, pred_pts, topo.inner_loop, color="#2ca02c", linewidth=1.4, alpha=0.95)
        ax.scatter(target_pts[:, 0], target_pts[:, 1], s=12, c="#d9d9d9", zorder=2)
        ax.scatter(pred_pts[:, 0], pred_pts[:, 1], s=12, c="#111111", zorder=3)
        ax.set_title(f"#{idx + 1} | RMSE={float(payload.rmse[idx]):.4f}", fontsize=10)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
        min_xy = overlay_pts.min(axis=0)
        max_xy = overlay_pts.max(axis=0)
        pad = np.maximum((max_xy - min_xy) * 0.15, 1e-3)
        ax.set_xlim(min_xy[0] - pad[0], max_xy[0] + pad[0])
        ax.set_ylim(max_xy[1] + pad[1], min_xy[1] - pad[1])
    plt.tight_layout()
    plt.savefig(overlay_path, dpi=180)
    plt.close(fig)

    print(f"saved_visualization={triptych_path}")
    print(f"saved_visualization={overlay_path}")


def append_history_row(history_path: Path, row: dict[str, float | int]) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not history_path.exists()
    with history_path.open("a", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def render_loss_curve(output_dir: Path, history: list[dict[str, float | int]]) -> None:
    import matplotlib.pyplot as plt

    if not history:
        return
    epochs = [int(item["epoch"]) for item in history]
    train_loss = [float(item["train_loss"]) for item in history]
    val_loss = [float(item["val_loss"]) for item in history]
    train_coord = [float(item["train_coord_mse"]) for item in history]
    val_coord = [float(item["val_coord_mse"]) for item in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, train_loss, label="train_loss", color="#1f77b4", linewidth=2)
    axes[0].plot(epochs, val_loss, label="val_loss", color="#d62728", linewidth=2)
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, train_coord, label="train_coord_mse", color="#2ca02c", linewidth=2)
    axes[1].plot(epochs, val_coord, label="val_coord_mse", color="#9467bd", linewidth=2)
    axes[1].set_title("Coord MSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    curve_path = output_dir / "loss_curve.png"
    plt.savefig(curve_path, dpi=180)
    plt.close(fig)

    late_history = [item for item in history if int(item["epoch"]) >= 10]
    if not late_history:
        return

    late_epochs = [int(item["epoch"]) for item in late_history]
    late_train_loss = [float(item["train_loss"]) for item in late_history]
    late_val_loss = [float(item["val_loss"]) for item in late_history]
    late_train_coord = [float(item["train_coord_mse"]) for item in late_history]
    late_val_coord = [float(item["val_coord_mse"]) for item in late_history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(late_epochs, late_train_loss, label="train_loss", color="#1f77b4", linewidth=2)
    axes[0].plot(late_epochs, late_val_loss, label="val_loss", color="#d62728", linewidth=2)
    axes[0].set_title("Total Loss (Epoch >= 10)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(late_epochs, late_train_coord, label="train_coord_mse", color="#2ca02c", linewidth=2)
    axes[1].plot(late_epochs, late_val_coord, label="val_coord_mse", color="#9467bd", linewidth=2)
    axes[1].set_title("Coord MSE (Epoch >= 10)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    late_curve_path = output_dir / "loss_curve_from10.png"
    plt.savefig(late_curve_path, dpi=180)
    plt.close(fig)


def format_metrics(split: str, metrics: EpochMetrics) -> str:
    return (
        f"{split}: "
        f"loss={metrics.loss:.4f} | "
        f"coord_mse={metrics.coord_loss:.4f} | "
        f"inner_coord={metrics.inner_coord_loss:.4f} | "
        f"outer_coord={metrics.outer_coord_loss:.4f} | "
        f"center_l1={metrics.center_loss:.4f} | "
        f"contain_lip={metrics.containment_loss:.4f} | "
        f"edge_l1={metrics.edge_loss:.4f} | "
        f"lap_l1={metrics.laplacian_loss:.4f} | "
        f"aperture_l1={metrics.aperture_loss:.4f} | "
        f"rounded_tail={metrics.rounded_tail_loss:.4f} | "
        f"triplet={metrics.triplet_loss:.4f} | "
        f"inner_gap_l1={metrics.inner_gap_l1:.4f} | "
        f"outer_gap_l1={metrics.outer_gap_l1:.4f} | "
        f"coord_rmse={metrics.coord_rmse:.4f} | "
        f"vel_mse={metrics.velocity_loss:.4f} | "
        f"batches={metrics.num_batches}"
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.audio_root is not None:
        cfg.data.audio_root = args.audio_root
    if args.landmark_root is not None:
        cfg.data.landmark_root = args.landmark_root
    if args.label_path is not None:
        cfg.ablation.label_path = args.label_path
    if args.output_dir is not None:
        cfg.project.output_dir = args.output_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = Stage1Dataset(cfg, split_name="all")
    train_ds, val_ds = split_dataset(dataset, val_ratio=args.val_ratio, seed=cfg.train.seed)
    train_loader = make_loader(train_ds, batch_size=cfg.train.batch_size, shuffle=True)
    val_loader = make_loader(val_ds, batch_size=cfg.train.batch_size, shuffle=False)

    model = build_model(cfg, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=10,
        min_lr=1e-6,
    )

    epochs = args.epochs if args.epochs is not None else cfg.train.epochs
    output_dir = resolve_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str((output_dir / ".mplconfig").resolve()))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    topo = MouthTopology()

    print(f"project={cfg.project.name}")
    print(f"device={device}")
    print(f"output_dir={output_dir}")
    print(f"dataset_size={len(dataset)} train_size={len(train_ds)} val_size={len(val_ds)}")
    print(f"batch_size={cfg.train.batch_size} epochs={epochs}")
    print(f"audio_root={dataset.audio_root}")
    print(f"landmark_root={dataset.landmark_root}")
    print(
        f"ablation={cfg.ablation.name} "
        f"audio_mode={cfg.ablation.audio_mode} "
        f"audio_fusion={getattr(cfg.model, 'audio_fusion', 'mean')} "
        f"index_audio_context={getattr(cfg.ablation, 'index_audio_context', 0)}"
    )
    print(
        "rounded="
        f"classes={cfg.ablation.rounded_classes} "
        f"tail_weight={cfg.ablation.rounded_tail_weight} "
        f"triplet_weight={cfg.ablation.triplet_weight}"
    )
    print(
        "early_stopping="
        f"patience={cfg.train.early_stopping_patience} "
        f"min_delta={cfg.train.early_stopping_min_delta}"
    )

    best_val = float("inf")
    best_path = output_dir / "best.pt"
    history_path = output_dir / "history.csv"
    if history_path.exists():
        history_path.unlink()
    history_rows: list[dict[str, float | int]] = []
    no_improve_epochs = 0

    for epoch in range(1, epochs + 1):
        train_metrics, _ = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            topology=topo,
            inner_coord_weight=cfg.loss.inner_coord,
            outer_coord_weight=cfg.loss.outer_coord,
            teeth_weight=cfg.loss.teeth,
            inner_teeth_weight=cfg.loss.inner_teeth,
            outer_teeth_weight=cfg.loss.outer_teeth,
            ratio_weight=cfg.loss.ratio,
            center_weight=cfg.loss.center,
            closure_weight=cfg.loss.closure,
            containment_weight=cfg.loss.containment,
            edge_weight=cfg.loss.edge,
            laplacian_weight=cfg.loss.laplacian,
            aperture_weight=cfg.loss.aperture,
            velocity_weight=cfg.loss.velocity,
            rounded_tail_weight=cfg.ablation.rounded_tail_weight,
            rounded_inner_width_weight=cfg.ablation.rounded_inner_width_weight,
            rounded_roundness_weight=cfg.ablation.rounded_roundness_weight,
            rounded_width_ratio_weight=cfg.ablation.rounded_width_ratio_weight,
            rounded_aperture_weight=cfg.ablation.rounded_aperture_weight,
            triplet_weight=cfg.ablation.triplet_weight,
            triplet_margin=cfg.ablation.triplet_margin,
            max_batches=args.max_train_batches,
        )
        val_metrics, val_vis = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=None,
            device=device,
            topology=topo,
            inner_coord_weight=cfg.loss.inner_coord,
            outer_coord_weight=cfg.loss.outer_coord,
            teeth_weight=cfg.loss.teeth,
            inner_teeth_weight=cfg.loss.inner_teeth,
            outer_teeth_weight=cfg.loss.outer_teeth,
            ratio_weight=cfg.loss.ratio,
            center_weight=cfg.loss.center,
            closure_weight=cfg.loss.closure,
            containment_weight=cfg.loss.containment,
            edge_weight=cfg.loss.edge,
            laplacian_weight=cfg.loss.laplacian,
            aperture_weight=cfg.loss.aperture,
            velocity_weight=cfg.loss.velocity,
            rounded_tail_weight=cfg.ablation.rounded_tail_weight,
            rounded_inner_width_weight=cfg.ablation.rounded_inner_width_weight,
            rounded_roundness_weight=cfg.ablation.rounded_roundness_weight,
            rounded_width_ratio_weight=cfg.ablation.rounded_width_ratio_weight,
            rounded_aperture_weight=cfg.ablation.rounded_aperture_weight,
            triplet_weight=cfg.ablation.triplet_weight,
            triplet_margin=cfg.ablation.triplet_margin,
            max_batches=args.max_val_batches,
            collect_visualization=True,
        )

        print(f"[epoch {epoch:03d}] {format_metrics('train', train_metrics)}")
        print(f"[epoch {epoch:03d}] {format_metrics('val', val_metrics)}")
        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_metrics.coord_loss)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr != prev_lr:
            print(f"lr_scheduler=reduce_on_plateau old_lr={prev_lr:.8f} new_lr={new_lr:.8f}")

        history_row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_metrics.loss,
            "train_coord_mse": train_metrics.coord_loss,
            "train_rounded_tail": train_metrics.rounded_tail_loss,
            "train_triplet": train_metrics.triplet_loss,
            "val_loss": val_metrics.loss,
            "val_coord_mse": val_metrics.coord_loss,
            "val_rounded_tail": val_metrics.rounded_tail_loss,
            "val_triplet": val_metrics.triplet_loss,
            "train_coord_rmse": train_metrics.coord_rmse,
            "val_coord_rmse": val_metrics.coord_rmse,
            "lr": new_lr,
        }
        history_rows.append(history_row)
        append_history_row(history_path, history_row)
        render_loss_curve(output_dir, history_rows)

        if val_vis is not None:
            render_validation_visualization(output_dir=output_dir, epoch=epoch, payload=val_vis, topo=topo)

        if val_metrics.coord_loss < best_val - cfg.train.early_stopping_min_delta:
            best_val = val_metrics.coord_loss
            no_improve_epochs = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "val_coord_mse": best_val,
                },
                best_path,
            )
            print(f"saved_best={best_path}")
        else:
            no_improve_epochs += 1
            print(
                "early_stopping_status="
                f"no_improve_epochs={no_improve_epochs}/{cfg.train.early_stopping_patience}"
            )
            if no_improve_epochs >= cfg.train.early_stopping_patience:
                print(f"early_stopping_triggered=epoch_{epoch:03d}")
                break


if __name__ == "__main__":
    main()
