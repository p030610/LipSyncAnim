from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import load_config
from .dataset import Stage1Dataset
from .infer import build_model, load_checkpoint_config, resolve_path, run_dir_from_checkpoint
from .render_videos import audio_duration_seconds, landmark_fps_from_audio, raw_audio_path_from_feature
from .topology import MouthTopology
from .train import split_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render validation prediction videos for Stage1.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("0319/runs/stage1_base/best.pt"),
        help="Checkpoint path.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("0319/configs/stage1_base.yaml"),
        help="Config path.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save validation videos.")
    parser.add_argument("--num-samples", type=int, default=3, help="How many validation samples to export.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--canvas-size", type=int, default=384, help="Per-panel canvas size.")
    return parser.parse_args()


def transform_points_to_canvas(pts: np.ndarray, canvas_size: int, margin: int = 36) -> np.ndarray:
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-6)
    scale = min((canvas_size - 2 * margin) / span[0], (canvas_size - 2 * margin) / span[1])
    centered = pts - (min_xy + max_xy) / 2.0
    transformed = centered * scale
    transformed[:, 0] += canvas_size / 2.0
    transformed[:, 1] += canvas_size / 2.0
    return transformed


def draw_single_panel(
    img: np.ndarray,
    pts: np.ndarray,
    topo: MouthTopology,
    title: str,
    origin_x: int,
    canvas_size: int,
) -> None:
    pts_canvas = transform_points_to_canvas(pts, canvas_size=canvas_size)
    pts_canvas[:, 0] += origin_x

    def draw_edges(edges: list[tuple[int, int]], color: tuple[int, int, int], thickness: int) -> None:
        for i, j in edges:
            p1 = tuple(np.round(pts_canvas[i]).astype(int))
            p2 = tuple(np.round(pts_canvas[j]).astype(int))
            cv2.line(img, p1, p2, color, thickness, lineType=cv2.LINE_AA)

    draw_edges(topo.outer_loop, (198, 119, 31), 2)
    draw_edges(topo.inner_loop, (44, 160, 44), 2)
    draw_edges(topo.cross_edges, (38, 38, 214), 1)

    for x, y in pts_canvas:
        cv2.circle(img, (int(round(x)), int(round(y))), 3, (18, 18, 18), thickness=-1, lineType=cv2.LINE_AA)

    cv2.putText(
        img,
        title,
        (origin_x + 14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )


def draw_overlay_panel(
    img: np.ndarray,
    target_pts: np.ndarray,
    pred_pts: np.ndarray,
    topo: MouthTopology,
    title: str,
    origin_x: int,
    canvas_size: int,
) -> None:
    stacked = np.concatenate([target_pts, pred_pts], axis=0)
    pts_canvas = transform_points_to_canvas(stacked, canvas_size=canvas_size)
    target_canvas = pts_canvas[: len(target_pts)]
    pred_canvas = pts_canvas[len(target_pts) :]
    target_canvas[:, 0] += origin_x
    pred_canvas[:, 0] += origin_x

    def draw_edges(pts_src: np.ndarray, edges: list[tuple[int, int]], color: tuple[int, int, int], thickness: int) -> None:
        for i, j in edges:
            p1 = tuple(np.round(pts_src[i]).astype(int))
            p2 = tuple(np.round(pts_src[j]).astype(int))
            cv2.line(img, p1, p2, color, thickness, lineType=cv2.LINE_AA)

    draw_edges(target_canvas, topo.outer_loop, (220, 220, 220), 2)
    draw_edges(target_canvas, topo.inner_loop, (190, 230, 190), 2)
    draw_edges(pred_canvas, topo.outer_loop, (198, 119, 31), 2)
    draw_edges(pred_canvas, topo.inner_loop, (44, 160, 44), 2)

    for x, y in target_canvas:
        cv2.circle(img, (int(round(x)), int(round(y))), 2, (210, 210, 210), thickness=-1, lineType=cv2.LINE_AA)
    for x, y in pred_canvas:
        cv2.circle(img, (int(round(x)), int(round(y))), 2, (18, 18, 18), thickness=-1, lineType=cv2.LINE_AA)

    cv2.putText(
        img,
        title,
        (origin_x + 14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )


def render_sequence_video(
    pred_coords: np.ndarray,
    target_coords: np.ndarray,
    valid_mask: np.ndarray,
    frame_indices: np.ndarray,
    output_path: Path,
    topo: MouthTopology,
    canvas_size: int,
    fps: float,
) -> None:
    width = canvas_size * 3
    height = canvas_size
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open writer for {output_path}")

    try:
        for frame_idx in range(pred_coords.shape[0]):
            frame = np.full((height, width, 3), 248, dtype=np.uint8)
            draw_single_panel(frame, target_coords[frame_idx], topo, "Ground Truth", 0, canvas_size)
            draw_single_panel(frame, pred_coords[frame_idx], topo, "Prediction", canvas_size, canvas_size)
            draw_overlay_panel(
                frame,
                target_coords[frame_idx],
                pred_coords[frame_idx],
                topo,
                "Overlay",
                canvas_size * 2,
                canvas_size,
            )
            cv2.putText(
                frame,
                f"frame={int(frame_indices[frame_idx])} t={frame_idx / fps:.3f}s valid={int(valid_mask[frame_idx] > 0.5)}",
                (14, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (70, 70, 70),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()


def main() -> None:
    args = parse_args()
    ckpt_path = resolve_path(args.checkpoint)
    cfg_path = resolve_path(args.config)
    output_dir = run_dir_from_checkpoint(ckpt_path) / "val_videos" if args.output_dir is None else (
        args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    fallback_cfg = load_config(cfg_path)
    ckpt, cfg = load_checkpoint_config(ckpt_path, fallback_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    dataset = Stage1Dataset(cfg, split_name="all")
    _, val_ds = split_dataset(dataset, val_ratio=0.1, seed=cfg.train.seed)
    topo = MouthTopology()

    rng = random.Random(args.seed)
    chosen_indices = rng.sample(range(len(val_ds)), k=min(args.num_samples, len(val_ds)))

    print(f"checkpoint={ckpt_path}")
    print(f"val_size={len(val_ds)}")
    print(f"selected={len(chosen_indices)}")

    for rank, subset_idx in enumerate(chosen_indices, start=1):
        sample = val_ds[subset_idx]
        item_idx = val_ds.indices[subset_idx]
        item_meta = dataset.items[item_idx]
        feature_path = Path(item_meta["audio_path"])
        audio_seq = dataset.audio_cache[feature_path]
        raw_audio_path = raw_audio_path_from_feature(feature_path)
        if raw_audio_path is not None:
            duration = audio_duration_seconds(raw_audio_path)
            fps = landmark_fps_from_audio(
                num_audio_frames=audio_seq.shape[0],
                duration=duration,
                video_to_audio_scale=cfg.data.video_to_audio_scale,
            )
        else:
            fps = 50.0 / max(cfg.data.video_to_audio_scale, 1e-6)
        frame_indices = np.asarray([item_meta["frame_idx"]], dtype=np.int32)

        audio_window_seq = sample.audio_window_seq.unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(audio_window_seq)
            pred_coords = outputs["coords"][0].cpu().numpy().astype(np.float32)[None, ...]

        target_coords = sample.coords.cpu().numpy().astype(np.float32)[None, ...]
        valid_mask = np.ones((1,), dtype=np.float32)

        video_path = output_dir / f"val_sample_{rank:02d}_idx_{subset_idx:05d}.mp4"
        render_sequence_video(
            pred_coords=pred_coords,
            target_coords=target_coords,
            valid_mask=valid_mask,
            frame_indices=frame_indices,
            output_path=video_path,
            topo=topo,
            canvas_size=args.canvas_size,
            fps=fps,
        )
        print(f"[{rank}/{len(chosen_indices)}] video_output={video_path} fps={fps:.3f}")


if __name__ == "__main__":
    main()
