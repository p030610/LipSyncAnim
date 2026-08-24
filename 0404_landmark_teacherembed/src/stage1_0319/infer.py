from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from .config import Config, load_config
from .models import Stage1StructuredAudioToLandmark
from .noise_hold import apply_hold_segments_to_sequence, load_noise_hold_segments
from .topology import MouthTopology

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage1 baseline inference on one audio feature file.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/stage1_landmark_teacherembed/best.pt"),
        help="Checkpoint path.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage1_base.yaml"),
        help="Fallback config path.",
    )
    parser.add_argument("--audio", type=Path, required=True, help="One audio feature npy file.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save inference results.")
    parser.add_argument("--noise-marker-path", type=Path, default=None, help="Optional JSON marker list for low-energy hold.")
    parser.add_argument(
        "--max-frames-vis",
        type=int,
        default=24,
        help="Maximum number of frames to visualize in the time grid.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.exists():
        return path
    candidate = PROJECT_ROOT / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(path)


def build_model(cfg: Config, device: torch.device) -> Stage1StructuredAudioToLandmark:
    return Stage1StructuredAudioToLandmark(
        feature_dim=cfg.data.feature_dim,
        hidden_dim=cfg.model.hidden_dim,
        latent_dim=cfg.model.latent_dim,
        node_dim=cfg.model.node_dim,
        teacher_embed_dim=cfg.model.teacher_embed_dim,
        num_points=cfg.data.num_points,
        temporal_layers=cfg.model.temporal_layers,
        graph_layers=cfg.model.graph_layers,
        dropout=cfg.model.dropout,
        predict_delta_from_mean=cfg.model.predict_delta_from_mean,
        use_teeth_control=cfg.model.use_teeth_control,
    ).to(device)


def load_checkpoint_config(ckpt_path: Path, fallback_cfg: Config) -> tuple[dict[str, object], Config]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", fallback_cfg)
    if not isinstance(cfg, Config):
        cfg = fallback_cfg
    return ckpt, cfg


def run_dir_from_checkpoint(ckpt_path: Path) -> Path:
    return ckpt_path.parent


def build_audio_windows(audio_seq: np.ndarray, context_frames: int) -> np.ndarray:
    windows = []
    for center_idx in range(len(audio_seq)):
        frame_window = []
        for offset in range(-context_frames, context_frames + 1):
            idx = min(max(center_idx + offset, 0), len(audio_seq) - 1)
            frame_window.append(audio_seq[idx])
        windows.append(np.stack(frame_window, axis=0))
    return np.stack(windows, axis=0).astype(np.float32)


def draw_edges(ax, pts: np.ndarray, edges: list[tuple[int, int]], color: str, linewidth: float, alpha: float) -> None:
    for i, j in edges:
        ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]], color=color, linewidth=linewidth, alpha=alpha, zorder=1)


def draw_mouth(ax, pts: np.ndarray, topo: MouthTopology, color_points: str, title: str) -> None:
    draw_edges(ax, pts, topo.outer_loop, color="#1f77b4", linewidth=1.7, alpha=0.95)
    draw_edges(ax, pts, topo.inner_loop, color="#2ca02c", linewidth=1.4, alpha=0.95)
    draw_edges(ax, pts, topo.cross_edges, color="#d62728", linewidth=1.2, alpha=0.9)
    ax.scatter(pts[:, 0], pts[:, 1], s=10, c=color_points, zorder=2)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")


def save_sequence_grid(
    pred_coords: np.ndarray,
    topo: MouthTopology,
    output_path: Path,
    max_frames_vis: int,
) -> None:
    import matplotlib.pyplot as plt

    total_frames = pred_coords.shape[0]
    indices = np.linspace(0, total_frames - 1, num=min(max_frames_vis, total_frames), dtype=int)
    ncols = 6
    nrows = int(np.ceil(len(indices) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.2 * nrows))
    axes = np.asarray(axes).reshape(-1)

    global_min = pred_coords.reshape(-1, 2).min(axis=0)
    global_max = pred_coords.reshape(-1, 2).max(axis=0)
    pad = np.maximum((global_max - global_min) * 0.12, 1e-3)

    for ax, frame_idx in zip(axes, indices):
        pts = pred_coords[frame_idx]
        draw_mouth(ax, pts, topo, color_points="#111111", title=f"t={frame_idx}")
        ax.set_xlim(global_min[0] - pad[0], global_max[0] + pad[0])
        ax.set_ylim(global_max[1] + pad[1], global_min[1] - pad[1])

    for ax in axes[len(indices) :]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def save_time_overlay(pred_coords: np.ndarray, topo: MouthTopology, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7))
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, pred_coords.shape[0]))

    global_min = pred_coords.reshape(-1, 2).min(axis=0)
    global_max = pred_coords.reshape(-1, 2).max(axis=0)
    pad = np.maximum((global_max - global_min) * 0.12, 1e-3)

    sample_indices = np.linspace(0, pred_coords.shape[0] - 1, num=min(32, pred_coords.shape[0]), dtype=int)
    for rank, frame_idx in enumerate(sample_indices):
        pts = pred_coords[frame_idx]
        color = colors[int(frame_idx)]
        for i, j in topo.outer_loop + topo.inner_loop:
            ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]], color=color, linewidth=1.0, alpha=0.45)
        ax.scatter(pts[:, 0], pts[:, 1], s=5, c=[color], alpha=0.45)

    ax.set_title("Predicted Mouth Shape Change Over Time", fontsize=12)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_xlim(global_min[0] - pad[0], global_max[0] + pad[0])
    ax.set_ylim(global_max[1] + pad[1], global_min[1] - pad[1])
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ckpt_path = resolve_path(args.checkpoint)
    cfg_path = resolve_path(args.config)
    audio_path = resolve_path(args.audio)

    fallback_cfg = load_config(cfg_path)
    ckpt, cfg = load_checkpoint_config(ckpt_path, fallback_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = run_dir_from_checkpoint(ckpt_path) / "inference" if args.output_dir is None else (
        args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    )
    run_dir = output_dir / audio_path.stem
    run_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("MPLCONFIGDIR", str((run_dir / ".mplconfig").resolve()))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    audio_seq = np.load(audio_path).astype(np.float32)
    if audio_seq.ndim != 2 or audio_seq.shape[1] != cfg.data.feature_dim:
        raise ValueError(f"Unexpected audio feature shape for {audio_path}: {audio_seq.shape}")

    audio_window_seq = build_audio_windows(audio_seq, context_frames=cfg.data.context_frames)
    audio_window_tensor = torch.from_numpy(audio_window_seq).to(device)

    with torch.no_grad():
        outputs = model(audio_window_tensor)
        pred_coords = outputs["coords"].cpu().numpy().astype(np.float32)
        pred_geometry = outputs["geometry"].cpu().numpy().astype(np.float32)
        pred_teacher_embed = None if outputs["teacher_embed"] is None else outputs["teacher_embed"].cpu().numpy().astype(np.float32)

    if args.noise_marker_path is not None:
        marker_path = resolve_path(args.noise_marker_path)
        hold_segments = load_noise_hold_segments(marker_path, audio_path)
        pred_coords = apply_hold_segments_to_sequence(pred_coords, hold_segments)
        pred_geometry = apply_hold_segments_to_sequence(pred_geometry, hold_segments)
        if pred_teacher_embed is not None:
            pred_teacher_embed = apply_hold_segments_to_sequence(pred_teacher_embed, hold_segments)

    topo = MouthTopology()
    coords_path = run_dir / "pred_coords.npy"
    geometry_path = run_dir / "pred_geometry_sequence.npy"
    teacher_path = run_dir / "pred_teacher_embed_sequence.npy"
    grid_path = run_dir / "pred_sequence_grid.png"
    overlay_path = run_dir / "pred_time_overlay.png"

    np.save(coords_path, pred_coords)
    np.save(geometry_path, pred_geometry)
    if pred_teacher_embed is not None:
        np.save(teacher_path, pred_teacher_embed)
    save_sequence_grid(pred_coords, topo, grid_path, max_frames_vis=args.max_frames_vis)
    save_time_overlay(pred_coords, topo, overlay_path)

    print(f"checkpoint={ckpt_path}")
    print(f"audio={audio_path}")
    print(f"frames={pred_coords.shape[0]}")
    print(f"coords_output={coords_path}")
    print(f"geometry_output={geometry_path}")
    if pred_teacher_embed is not None:
        print(f"teacher_embed_output={teacher_path}")
    print(f"grid_output={grid_path}")
    print(f"overlay_output={overlay_path}")


if __name__ == "__main__":
    main()
