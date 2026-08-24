from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from lipsync_postprocess.parsing import DEFAULT_FACEXFORMER_ROOT, build_face_parser
from lipsync_postprocess.restoration import build_gfpgan
from pose_aware_roi_generator.dataset import load_image_tensor
from pose_aware_roi_generator.infer_v3 import load_checkpoint

from .data_prep import cache_video_samples, load_vector_sequence, sorted_masked_frames


INDEX_RE = re.compile(r"crop_f(?P<frame>\d+)_", re.IGNORECASE)


def _file_index(path: Path) -> int:
    match = INDEX_RE.search(path.name)
    if match is None:
        raise ValueError(f"Cannot parse frame index from {path}")
    return int(match.group("frame"))


def _index_set(directory: Path, pattern: str) -> set[int]:
    return {_file_index(path) for path in directory.glob(pattern)}


def validate_video_sources(
    video_id: str,
    face_root: Path,
    geometry_root: Path,
    pose_root: Path,
    roi_root: Path,
) -> tuple[Path, Path, list[int]]:
    masked = sorted_masked_frames(face_root, video_id)
    frame_indices = [_file_index(path) for path in masked]
    geometry_dir = geometry_root / video_id
    pose_dir = pose_root / video_id
    subject = video_id.split("_", 1)[0]
    roi_dir = roi_root / f"{subject}_roi"
    sets = {
        "face": set(frame_indices),
        "geometry": _index_set(geometry_dir, "*.npy"),
        "pose": _index_set(pose_dir, "*.npy"),
        "roi": {
            int(match.group(1))
            for path in roi_dir.glob(f"{video_id}_f*.jpg")
            if (match := re.search(r"_f(\d+)$", path.stem)) is not None
        },
    }
    expected = sets["face"]
    mismatch = {name: sorted(expected.symmetric_difference(values)) for name, values in sets.items() if values != expected}
    if mismatch:
        summary = {name: {"count": len(values), "first": min(values) if values else None, "last": max(values) if values else None} for name, values in sets.items()}
        raise ValueError(f"{video_id} is not frame-intact: summary={summary} mismatch={mismatch}")
    return geometry_dir, pose_dir, frame_indices


def render_predicted_rois(
    model,
    device: torch.device,
    reference_path: Path,
    geometry: np.ndarray,
    pose: np.ndarray,
    image_size: int,
    batch_size: int,
    video_id: str,
) -> np.ndarray:
    reference = load_image_tensor(reference_path, image_size).unsqueeze(0).to(device)
    outputs = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(geometry), batch_size), desc=f"{video_id}:render"):
            geom = torch.from_numpy(geometry[start : start + batch_size]).to(device)
            pose_batch = torch.from_numpy(pose[start : start + batch_size]).to(device)
            ref = reference.expand(len(geom), -1, -1, -1)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                rgb = model(ref, geom, pose_batch)["rgb"]
            outputs.append(rgb.detach().float().cpu().clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy())
    return np.uint8(np.clip(np.concatenate(outputs, axis=0), 0.0, 1.0) * 255.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a real predicted-ROI manifest for direct perioral completion.")
    parser.add_argument("--face-root", type=Path, required=True)
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--roi-root", type=Path, required=True)
    parser.add_argument("--renderer-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    parser.add_argument("--parsing-checkpoint", type=Path, default=None)
    parser.add_argument("--parser-backend", choices=("facexformer", "parsenet"), default="facexformer")
    parser.add_argument("--facexformer-root", type=Path, default=DEFAULT_FACEXFORMER_ROOT)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-videos", nargs="+", required=True)
    parser.add_argument("--val-videos", nargs="+", required=True)
    parser.add_argument("--renderer-batch-size", type=int, default=24)
    parser.add_argument("--parser-batch-size", type=int, default=6)
    parser.add_argument("--gfpgan", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-frames-per-video", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overlap = set(args.train_videos).intersection(args.val_videos)
    if overlap:
        raise ValueError(f"Train/val videos overlap: {sorted(overlap)}")

    jobs = [(video_id, "train") for video_id in args.train_videos] + [(video_id, "val") for video_id in args.val_videos]
    for video_id, _ in jobs:
        validate_video_sources(video_id, args.face_root, args.geometry_root, args.pose_root, args.roi_root)

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: list[dict] = []
    completed_videos: set[str] = set()
    if args.resume and args.manifest.exists():
        existing_rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        completed_videos = {str(row["video_id"]) for row in existing_rows}
    else:
        args.manifest.write_text("", encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    renderer, renderer_cfg = load_checkpoint(args.renderer_checkpoint, device)
    image_size = int(renderer_cfg.get("image_size", 192))
    lip_parser = build_face_parser(
        args.parser_backend,
        args.parsing_checkpoint,
        device=str(device),
        facexformer_root=args.facexformer_root,
    )
    gfpgan = build_gfpgan(args.checkpoint_root) if args.gfpgan else None

    summary = []
    for video_id, split in jobs:
        if video_id in completed_videos:
            summary.append({"video_id": video_id, "split": split, "status": "skipped_existing"})
            continue
        geometry_dir = args.geometry_root / video_id
        pose_dir = args.pose_root / video_id
        geometry = load_vector_sequence(geometry_dir, 81)
        pose = load_vector_sequence(pose_dir, 6)
        frame_paths = sorted_masked_frames(args.face_root, video_id)
        if args.max_frames_per_video > 0:
            limit = min(len(geometry), int(args.max_frames_per_video))
            geometry = geometry[:limit]
            pose = pose[:limit]
            frame_paths = frame_paths[:limit]

        subject = video_id.split("_", 1)[0]
        roi_dir = args.roi_root / f"{subject}_roi"
        reference_position = int(np.argmin(geometry[:, 80]))
        reference_frame = _file_index(frame_paths[reference_position])
        reference_path = roi_dir / f"{video_id}_f{reference_frame}.jpg"
        if not reference_path.exists():
            raise FileNotFoundError(reference_path)

        rois = render_predicted_rois(
            renderer,
            device,
            reference_path,
            geometry,
            pose,
            image_size,
            args.renderer_batch_size,
            video_id,
        )
        renderer_dir = args.output_root / video_id / "renderer"
        renderer_dir.mkdir(parents=True, exist_ok=True)
        np.save(renderer_dir / "pred_roi_rgb.npy", rois)
        np.save(renderer_dir / "geometry81.npy", geometry)
        np.save(renderer_dir / "pose6.npy", pose)

        rows = cache_video_samples(
            face_root=args.face_root,
            video_id=video_id,
            rois=rois,
            geometry=geometry,
            pose=pose,
            output_root=args.output_root,
            split=split,
            lip_parser=lip_parser,
            gfpgan=gfpgan,
            parser_batch_size=args.parser_batch_size,
            max_frames=args.max_frames_per_video,
        )
        with args.manifest.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary.append(
            {
                "video_id": video_id,
                "split": split,
                "frames": len(rows),
                "reference": str(reference_path),
                "status": "completed",
            }
        )
        (args.output_root / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    final = {
        "manifest": str(args.manifest),
        "train_rows": sum(row.get("split") == "train" for row in rows),
        "val_rows": sum(row.get("split") == "val" for row in rows),
        "videos": summary,
    }
    (args.output_root / "build_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
