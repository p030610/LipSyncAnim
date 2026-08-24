from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import load_config
from .infer import build_model, load_checkpoint_config
from .topology import MouthTopology


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Variation:
    key: str
    label: str
    checkpoint: Path
    fallback_config: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render A0-A6 variation videos for one precomputed feature file.")
    parser.add_argument("--feature", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/variation_compare"))
    parser.add_argument("--sample-name", type=str, default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--canvas-size", type=int, default=640)
    parser.add_argument("--grid-cell-size", type=int, default=420)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--make-grid", action="store_true", default=True)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    if path.exists():
        return path
    candidate = PROJECT_ROOT / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(path)


def first_matching_checkpoint(patterns: list[str]) -> Path | None:
    for pattern in patterns:
        matches = sorted(PROJECT_ROOT.glob(pattern))
        if matches:
            return matches[-1]
    return None


def default_a5_variation(old_root: Path, cfg_root: Path) -> Variation:
    scalar_checkpoint = first_matching_checkpoint(
        [
            "runs/ec2_ablations_v3/a5_scalar_only__*/best.pt",
            "runs/ec2_ablations_v2/a5_scalar_only__*/best.pt",
            "runs/ec2_ablations/a5_scalar_only__*/best.pt",
            "runs/ablations/A5_scalar_only__*/best.pt",
        ]
    )
    if scalar_checkpoint is not None:
        return Variation("a5", "A5 scalar-only", scalar_checkpoint, cfg_root / "a5_scalar_only.yaml")
    return Variation(
        "a5",
        "A5 explicit teeth",
        old_root / "a5_explicit_teeth__ctx2_win5_h512_lat256_g3_t2_bs64_lr2e-4/best.pt",
        cfg_root / "a5_explicit_teeth.yaml",
    )


def default_variations() -> list[Variation]:
    old = Path("runs/ec2_ablations")
    v2 = Path("runs/ec2_ablations_v2")
    cfg = Path("configs/ablations")
    return [
        Variation(
            "a0",
            "A0 baseline",
            old / "a0_baseline_ctx5__ctx2_win5_h512_lat256_g3_t2_bs64_lr2e-4/best.pt",
            cfg / "a0_baseline_ctx5.yaml",
        ),
        Variation(
            "a1",
            "A1 tail-rounded",
            old / "a1_tail_rounded__ctx2_win5_h512_lat256_g3_t2_bs64_lr2e-4/best.pt",
            cfg / "a1_tail_rounded.yaml",
        ),
        Variation(
            "a2",
            "A2 multi-window",
            old / "a2_multi_window__ctx2_win5_multi_window_mw1-2-4_h512_lat256_g3_t2_bs64_lr2e-4/best.pt",
            cfg / "a2_multi_window.yaml",
        ),
        Variation(
            "a3",
            "A3 speed-aware v2",
            v2 / "a3_speed_aware__ctx2_win5_speed_aware_mw1-2-3_h512_lat256_g3_t2_bs64_lr2e-4/best.pt",
            cfg / "a3_speed_aware.yaml",
        ),
        Variation(
            "a4",
            "A4 tail+speed v2",
            v2 / "a4_tail_rounded_speed_aware__ctx2_win5_speed_aware_mw1-2-3_h512_lat256_g3_t2_bs64_lr2e-4/best.pt",
            cfg / "a4_tail_rounded_speed_aware.yaml",
        ),
        default_a5_variation(old, cfg),
        Variation(
            "a6",
            "A6 latent disentangle",
            old / "a6_rounded_latent_disentangle__ctx2_win5_h512_lat256_g3_t2_bs64_lr2e-4/best.pt",
            cfg / "a6_rounded_latent_disentangle.yaml",
        ),
    ]


def infer_variation(variation: Variation, feature_path: Path, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    fallback_cfg = load_config(resolve(variation.fallback_config))
    ckpt, cfg = load_checkpoint_config(resolve(variation.checkpoint), fallback_cfg)
    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    audio_seq = np.load(feature_path).astype(np.float32)
    if audio_seq.ndim != 2 or audio_seq.shape[1] != cfg.data.feature_dim:
        raise ValueError(f"Unexpected feature shape for {feature_path}: {audio_seq.shape}")

    from .audio_windows import build_audio_windows_for_sequence

    windows = build_audio_windows_for_sequence(audio_seq, cfg)
    tensor = torch.from_numpy(windows).to(device)
    with torch.no_grad():
        outputs = model(tensor)
    coords = outputs["coords"].detach().cpu().numpy().astype(np.float32)
    teeth = outputs["teeth"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    return coords, teeth, float(cfg.data.video_to_audio_scale)


def prediction_to_video_frames(
    coords: np.ndarray,
    teeth: np.ndarray,
    video_to_audio_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_frames = max(1, int(np.floor(coords.shape[0] / max(video_to_audio_scale, 1e-6))))
    frame_indices = np.clip(
        np.round(np.arange(num_frames, dtype=np.float32) * video_to_audio_scale).astype(np.int64),
        0,
        coords.shape[0] - 1,
    )
    return coords[frame_indices], teeth[frame_indices], frame_indices


def global_transform(all_coords: list[np.ndarray], canvas_size: int, margin: int = 72) -> tuple[np.ndarray, float]:
    stacked = np.concatenate([coords.reshape(-1, 2) for coords in all_coords], axis=0)
    min_xy = stacked.min(axis=0)
    max_xy = stacked.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-6)
    scale = min((canvas_size - 2 * margin) / span[0], (canvas_size - 2 * margin) / span[1])
    center = (min_xy + max_xy) / 2.0
    return center.astype(np.float32), float(scale)


def transform_points(pts: np.ndarray, center: np.ndarray, scale: float, canvas_size: int) -> np.ndarray:
    out = (pts.astype(np.float32) - center) * scale
    out[:, 0] += canvas_size / 2.0
    out[:, 1] += canvas_size / 2.0
    return out


def draw_mouth_frame(
    pts: np.ndarray,
    teeth_score: float,
    label: str,
    frame_idx: int,
    total_frames: int,
    topo: MouthTopology,
    center: np.ndarray,
    scale: float,
    canvas_size: int,
) -> np.ndarray:
    img = np.full((canvas_size, canvas_size, 3), 248, dtype=np.uint8)
    pts_canvas = transform_points(pts, center, scale, canvas_size)

    def draw_edges(edges: list[tuple[int, int]], color: tuple[int, int, int], thickness: int) -> None:
        for i, j in edges:
            p1 = tuple(np.round(pts_canvas[i]).astype(int))
            p2 = tuple(np.round(pts_canvas[j]).astype(int))
            cv2.line(img, p1, p2, color, thickness, lineType=cv2.LINE_AA)

    draw_edges(topo.outer_loop, (198, 119, 31), 2)
    draw_edges(topo.inner_loop, (44, 160, 44), 2)
    draw_edges(topo.cross_edges, (38, 38, 214), 1)
    for x, y in pts_canvas:
        cv2.circle(img, (int(round(x)), int(round(y))), 3, (18, 18, 18), -1, lineType=cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (canvas_size, 76), (245, 245, 245), thickness=-1)
    cv2.putText(img, label, (18, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.putText(
        img,
        f"teeth score: {teeth_score:.3f}",
        (18, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (35, 86, 170),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        f"frame {frame_idx + 1}/{total_frames}",
        (18, canvas_size - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (70, 70, 70),
        2,
        cv2.LINE_AA,
    )
    return img


def write_video(frames: list[np.ndarray], output_path: Path, fps: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create writer for {output_path}")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def main() -> None:
    args = parse_args()
    feature_path = resolve(args.feature)
    sample_name = args.sample_name or feature_path.stem.replace("_c", "")
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    output_dir = output_dir / sample_name
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    topo = MouthTopology()
    variations = default_variations()

    rendered: dict[str, dict[str, np.ndarray | str]] = {}
    for variation in variations:
        print(f"infer={variation.key} label={variation.label}")
        coords_audio, teeth_audio, scale = infer_variation(variation, feature_path, device)
        coords, teeth, audio_indices = prediction_to_video_frames(coords_audio, teeth_audio, scale)
        rendered[variation.key] = {
            "label": variation.label,
            "coords": coords,
            "teeth": teeth,
            "audio_indices": audio_indices,
        }
        np.save(output_dir / f"{variation.key}_{sample_name}_pred_coords.npy", coords_audio)
        np.save(output_dir / f"{variation.key}_{sample_name}_pred_teeth.npy", teeth_audio)

    min_frames = min(int(item["coords"].shape[0]) for item in rendered.values())  # type: ignore[union-attr]
    all_video_coords = [item["coords"][:min_frames] for item in rendered.values()]  # type: ignore[index]
    center, scale = global_transform(all_video_coords, canvas_size=args.canvas_size)

    individual_paths: list[Path] = []
    for variation in variations:
        item = rendered[variation.key]
        coords = item["coords"][:min_frames]  # type: ignore[index]
        teeth = item["teeth"][:min_frames]  # type: ignore[index]
        label = str(item["label"])
        frames = [
            draw_mouth_frame(
                pts=coords[i],
                teeth_score=float(teeth[i]),
                label=label,
                frame_idx=i,
                total_frames=min_frames,
                topo=topo,
                center=center,
                scale=scale,
                canvas_size=args.canvas_size,
            )
            for i in range(min_frames)
        ]
        output_path = output_dir / f"{variation.key}_{sample_name}.mp4"
        write_video(frames, output_path, fps=float(args.fps))
        individual_paths.append(output_path)
        print(f"video_output={output_path}")

    if args.make_grid:
        cell = int(args.grid_cell_size)
        grid_center, grid_scale = global_transform(all_video_coords, canvas_size=cell, margin=52)
        grid_frames: list[np.ndarray] = []
        rows, cols = 2, 4
        for frame_idx in range(min_frames):
            canvas = np.full((rows * cell, cols * cell, 3), 238, dtype=np.uint8)
            for idx, variation in enumerate(variations):
                row = idx // cols
                col = idx % cols
                item = rendered[variation.key]
                coords = item["coords"]  # type: ignore[assignment]
                teeth = item["teeth"]  # type: ignore[assignment]
                panel = draw_mouth_frame(
                    pts=coords[frame_idx],
                    teeth_score=float(teeth[frame_idx]),
                    label=str(item["label"]),
                    frame_idx=frame_idx,
                    total_frames=min_frames,
                    topo=topo,
                    center=grid_center,
                    scale=grid_scale,
                    canvas_size=cell,
                )
                canvas[row * cell : (row + 1) * cell, col * cell : (col + 1) * cell] = panel
            cv2.putText(
                canvas,
                f"{sample_name} A0-A6 comparison",
                (cols * cell - cell + 18, cell + 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                (55, 55, 55),
                2,
                cv2.LINE_AA,
            )
            grid_frames.append(canvas)
        grid_path = output_dir / f"{sample_name}_a0_a6_grid.mp4"
        write_video(grid_frames, grid_path, fps=float(args.fps))
        print(f"grid_video_output={grid_path}")

    print(f"feature={feature_path}")
    print(f"sample={sample_name}")
    print(f"frames={min_frames}")
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
