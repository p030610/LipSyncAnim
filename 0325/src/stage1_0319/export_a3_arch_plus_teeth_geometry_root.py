from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .audio_windows import build_audio_windows_for_sequence
from .config import Config, load_config
from .infer import build_model as build_geometry_model
from .infer import load_checkpoint_config as load_geometry_checkpoint_config
from .train_teeth_scalar import build_model as build_teeth_model


RUN_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = RUN_ROOT.parent
PAT_LANDMARK_STEM = re.compile(r"^crop_f(?P<frame>\d+)_p\d+_mask$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export frame-level geometry81 root from A3_arch coords plus an independent teeth scalar regressor."
    )
    parser.add_argument("--geometry-checkpoint", type=Path, required=True)
    parser.add_argument("--geometry-config", type=Path, default=Path("configs/ablations/a3_arch_control.yaml"))
    parser.add_argument("--teeth-checkpoint", type=Path, required=True)
    parser.add_argument("--teeth-config", type=Path, default=Path("configs/teeth_scalar_a3_arch.yaml"))
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--source-landmark-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--video-ids", nargs="*", default=None, help="Optional subset, e.g. P5_56 P8_101.")
    parser.add_argument("--max-videos", type=int, default=0)
    parser.add_argument("--max-frames-per-video", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    if path.exists():
        return path
    for root in (RUN_ROOT, PROJECT_ROOT):
        candidate = root / path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(path)


def output_root(path: Path) -> Path:
    return path if path.is_absolute() else RUN_ROOT / path


def load_teeth_checkpoint_config(ckpt_path: Path, fallback_cfg: Config) -> tuple[dict[str, object], Config]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", fallback_cfg)
    if not isinstance(cfg, Config):
        cfg = fallback_cfg
    return ckpt, cfg


def collect_landmarks(root: Path) -> dict[str, list[tuple[int, Path]]]:
    grouped: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for path in root.rglob("*.npy"):
        if path.name.startswith("."):
            continue
        match = PAT_LANDMARK_STEM.match(path.stem)
        if match is None:
            continue
        video_id = path.parent.name
        grouped[video_id].append((int(match.group("frame")), path))
    return {video_id: sorted(items, key=lambda item: item[0]) for video_id, items in grouped.items()}


def find_audio_feature(audio_root: Path, video_id: str) -> Path | None:
    subject = video_id.split("_")[0]
    candidates = [
        audio_root / f"{subject}_16khz" / f"{video_id}_c.npy",
        audio_root / subject / f"{video_id}_c.npy",
        audio_root / f"{video_id}_c.npy",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(audio_root.rglob(f"{video_id}_c.npy"))
    return matches[0] if matches else None


def batched_forward(model: torch.nn.Module, windows: np.ndarray, device: torch.device, batch_size: int, output_key: str) -> np.ndarray:
    values: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(windows[start : start + batch_size]).to(device)
            outputs = model(batch)
            values.append(outputs[output_key].detach().cpu().numpy().astype(np.float32))
    return np.concatenate(values, axis=0)


def infer_video_geometry(
    audio_path: Path,
    geometry_model: torch.nn.Module,
    geometry_cfg: Config,
    teeth_model: torch.nn.Module,
    teeth_cfg: Config,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    audio_seq = np.load(audio_path).astype(np.float32)
    if audio_seq.ndim != 2 or audio_seq.shape[1] != geometry_cfg.data.feature_dim:
        raise ValueError(f"Unexpected audio feature shape for {audio_path}: {audio_seq.shape}")

    geometry_windows = build_audio_windows_for_sequence(audio_seq, geometry_cfg)
    coords = batched_forward(geometry_model, geometry_windows, device, batch_size, "coords")
    coords80 = coords.reshape(coords.shape[0], 80).astype(np.float32)

    teeth_windows = build_audio_windows_for_sequence(audio_seq, teeth_cfg)
    teeth = batched_forward(teeth_model, teeth_windows, device, batch_size, "score").reshape(-1, 1)
    if len(teeth) != len(coords80):
        count = min(len(coords80), len(teeth))
        coords80 = coords80[:count]
        teeth = teeth[:count]
    return coords80, np.clip(teeth.astype(np.float32), 0.0, 1.0)


def save_video_frames(
    video_items: list[tuple[int, Path]],
    source_root: Path,
    out_root: Path,
    coords80: np.ndarray,
    teeth: np.ndarray,
    video_to_audio_scale: float,
    max_frames: int,
    overwrite: bool,
) -> tuple[int, int]:
    saved = 0
    skipped_existing = 0
    items = video_items[:max_frames] if max_frames > 0 else video_items
    for frame_idx, source_path in items:
        rel = source_path.relative_to(source_root)
        out_path = out_root / rel
        if out_path.exists() and not overwrite:
            skipped_existing += 1
            continue
        audio_idx = int(round(float(frame_idx) * float(video_to_audio_scale)))
        audio_idx = min(max(audio_idx, 0), len(coords80) - 1)
        geometry81 = np.concatenate([coords80[audio_idx], teeth[audio_idx]], axis=0).astype(np.float32)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, geometry81)
        saved += 1
    return saved, skipped_existing


def main() -> None:
    args = parse_args()
    source_root = resolve(args.source_landmark_root)
    audio_root = resolve(args.audio_root)
    out_root = output_root(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    geometry_ckpt_path = resolve(args.geometry_checkpoint)
    teeth_ckpt_path = resolve(args.teeth_checkpoint)
    geometry_fallback = load_config(resolve(args.geometry_config))
    geometry_ckpt, geometry_cfg = load_geometry_checkpoint_config(geometry_ckpt_path, geometry_fallback)
    teeth_fallback = load_config(resolve(args.teeth_config))
    teeth_ckpt, teeth_cfg = load_teeth_checkpoint_config(teeth_ckpt_path, teeth_fallback)

    device = torch.device(args.device)
    geometry_model = build_geometry_model(geometry_cfg, device)
    geometry_model.load_state_dict(geometry_ckpt["model"])
    geometry_model.eval()
    teeth_model = build_teeth_model(teeth_cfg, device)
    teeth_model.load_state_dict(teeth_ckpt["model"])
    teeth_model.eval()

    grouped = collect_landmarks(source_root)
    if args.video_ids:
        requested = set(args.video_ids)
        grouped = {video_id: items for video_id, items in grouped.items() if video_id in requested}
    video_ids = sorted(grouped)
    if args.max_videos > 0:
        video_ids = video_ids[: args.max_videos]

    summary = {
        "geometry_checkpoint": str(geometry_ckpt_path),
        "teeth_checkpoint": str(teeth_ckpt_path),
        "source_landmark_root": str(source_root),
        "audio_root": str(audio_root),
        "output_root": str(out_root),
        "video_to_audio_scale": float(geometry_cfg.data.video_to_audio_scale),
        "videos_total": len(video_ids),
        "videos_exported": 0,
        "videos_missing_audio": 0,
        "frames_saved": 0,
        "frames_skipped_existing": 0,
        "missing_audio": [],
    }

    for idx, video_id in enumerate(video_ids, start=1):
        audio_path = find_audio_feature(audio_root, video_id)
        if audio_path is None:
            summary["videos_missing_audio"] += 1
            summary["missing_audio"].append(video_id)
            print(f"[{idx}/{len(video_ids)}] missing_audio={video_id}")
            continue
        coords80, teeth = infer_video_geometry(
            audio_path,
            geometry_model,
            geometry_cfg,
            teeth_model,
            teeth_cfg,
            device,
            int(args.batch_size),
        )
        saved, skipped = save_video_frames(
            grouped[video_id],
            source_root,
            out_root,
            coords80,
            teeth,
            float(geometry_cfg.data.video_to_audio_scale),
            int(args.max_frames_per_video),
            bool(args.overwrite),
        )
        summary["videos_exported"] += 1
        summary["frames_saved"] += saved
        summary["frames_skipped_existing"] += skipped
        print(
            f"[{idx}/{len(video_ids)}] video={video_id} audio_frames={len(coords80)} "
            f"frames_saved={saved} skipped_existing={skipped} teeth_mean={float(teeth.mean()):.4f}"
        )

    manifest_path = out_root / "_export_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"manifest={manifest_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
