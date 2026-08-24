from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .audio_conditioning import (
    AudioWindowSpec,
    build_wav2vec_windows_for_frames,
    load_wav2vec_features,
    parse_audio_contexts,
)
from .dataset import build_roi_map, load_image_tensor, resolve_video_roi_root
from .geometry import neutral_pose_sequence
from .infer import load_reference_sequence, mux_audio, write_video
from .model_v8_audio_film import (
    AudioFiLMDINetGenerator,
    load_visual_weights,
)
from .model_v8_detail_residual import load_detail_head


def build_model_from_config(cfg: dict) -> AudioFiLMDINetGenerator:
    contexts = parse_audio_contexts(cfg.get("audio_contexts", "1,2,3"))
    return AudioFiLMDINetGenerator(
        image_size=int(cfg.get("image_size", 192)),
        base_channels=int(cfg.get("base_channels", 48)),
        hole_width_ratio=float(cfg.get("hole_width_ratio", 0.72)),
        hole_height_ratio=float(cfg.get("hole_height_ratio", 0.66)),
        hole_center_y_ratio=float(cfg.get("hole_center_y_ratio", 0.52)),
        feather_radius=int(cfg.get("feather_radius", 5)),
        geometry_sigma=float(cfg.get("geometry_sigma", 2.4)),
        geometry_scale=float(cfg.get("geometry_scale", 0.92)),
        spatial_gain_init=float(cfg.get("spatial_gain_init", 0.15)),
        audio_feature_dim=int(cfg.get("audio_feature_dim", 768)),
        audio_hidden_dim=int(cfg.get("audio_hidden_dim", 256)),
        audio_dropout=float(cfg.get("audio_dropout", 0.1)),
        audio_window_branches=len(contexts),
        audio_fusion=str(cfg.get("audio_fusion", "learned_gate")),
        audio_fusion_hidden_dim=int(cfg.get("audio_fusion_hidden_dim", 256)),
        film_scale=float(cfg.get("film_scale", 0.25)),
        reference_count=int(cfg.get("reference_count", 1)),
    )


def load_checkpoint(
    path: Path,
    device: torch.device,
    reference_count: int | None = None,
) -> tuple[AudioFiLMDINetGenerator, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(payload.get("config", {}))
    checkpoint_reference_count = int(cfg.get("reference_count", 1))
    requested_reference_count = (
        checkpoint_reference_count
        if reference_count is None
        else max(1, int(reference_count))
    )
    cfg["reference_count"] = requested_reference_count
    model = build_model_from_config(cfg).to(device)
    if requested_reference_count == checkpoint_reference_count:
        model.load_state_dict(payload["model"], strict=True)
    else:
        missing, unexpected = load_visual_weights(
            model,
            str(path),
            device,
        )
        if missing or unexpected:
            raise RuntimeError(
                "Could not expand legacy reference weights cleanly: "
                f"missing={missing}, unexpected={unexpected}"
            )
    return model.eval(), cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render raw ROIs with the V8 geometry/pose/audio FiLM model."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--detail-checkpoint",
        type=Path,
        default=None,
        help="Optional lip-confined V8 detail residual checkpoint.",
    )
    parser.add_argument("--source-roi", type=Path, default=None)
    parser.add_argument("--source-sequence-root", type=Path, default=None)
    parser.add_argument("--source-video-id", type=str, default=None)
    parser.add_argument("--source-frame-start", type=int, default=None)
    parser.add_argument("--source-frame-end", type=int, default=None)
    parser.add_argument(
        "--reference-roi",
        type=Path,
        action="append",
        default=None,
        help=(
            "Explicit reference ROI. Repeat exactly reference_count times. "
            "Legacy one-reference checkpoints accept one path."
        ),
    )
    parser.add_argument("--reference-sequence-root", type=Path, default=None)
    parser.add_argument("--reference-video-id", type=str, default=None)
    parser.add_argument("--reference-frame-start", type=int, default=None)
    parser.add_argument("--reference-frame-end", type=int, default=None)
    parser.add_argument("--reference-seed", type=int, default=1234)
    parser.add_argument("--reference-count", type=int, default=5)
    parser.add_argument("--geometry-sequence", type=Path, required=True)
    parser.add_argument("--pose-sequence", type=Path, default=None)
    parser.add_argument("--mouth-alignment-sequence", type=Path, default=None)
    parser.add_argument("--mouth-alignment-frame-start", type=int, default=None)
    parser.add_argument("--mouth-projection-sequence", type=Path, default=None)
    parser.add_argument("--mouth-projection-frame-start", type=int, default=None)
    parser.add_argument("--audio-features", type=Path, required=True)
    parser.add_argument("--target-frame-start", type=int, default=0)
    parser.add_argument("--video-to-audio-scale", type=float, default=None)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-diagnostics", action="store_true")
    return parser.parse_args()


def load_reference_set(
    args: argparse.Namespace,
    image_size: int,
    reference_count: int,
) -> tuple[torch.Tensor, dict[str, object]]:
    if (
        args.reference_sequence_root is not None
        and args.reference_roi is not None
    ):
        raise ValueError(
            "Use either --reference-sequence-root or --reference-roi"
        )
    if args.reference_sequence_root is not None:
        if not args.reference_video_id:
            raise ValueError(
                "--reference-video-id is required with "
                "--reference-sequence-root"
            )
        search_root = resolve_video_roi_root(
            args.reference_sequence_root,
            args.reference_video_id,
        )
        roi_map = build_roi_map(search_root)
        frame_items = sorted(
            (frame_idx, path)
            for (video_id, frame_idx), path in roi_map.items()
            if video_id == args.reference_video_id
        )
        if args.reference_frame_start is not None:
            frame_items = [
                item
                for item in frame_items
                if item[0] >= args.reference_frame_start
            ]
        if args.reference_frame_end is not None:
            frame_items = [
                item
                for item in frame_items
                if item[0] <= args.reference_frame_end
            ]
        if not frame_items:
            raise RuntimeError(
                "No reference frames found for "
                f"{args.reference_video_id} under "
                f"{args.reference_sequence_root}"
            )
        rng = np.random.default_rng(args.reference_seed)
        chosen_positions = rng.choice(
            len(frame_items),
            size=reference_count,
            replace=len(frame_items) < reference_count,
        )
        chosen = [frame_items[int(position)] for position in chosen_positions]
        paths = [path for _, path in chosen]
        frame_indices = [int(frame_idx) for frame_idx, _ in chosen]
        summary: dict[str, object] = {
            "reference_mode": "random_fixed_set",
            "reference_count": reference_count,
            "reference_seed": args.reference_seed,
            "reference_sequence_root": str(args.reference_sequence_root),
            "reference_search_root": str(search_root),
            "reference_video_id": args.reference_video_id,
            "reference_available_frames": len(frame_items),
            "reference_frame_indices": frame_indices,
            "reference_paths": [str(path) for path in paths],
        }
    elif args.reference_roi is not None:
        paths = list(args.reference_roi)
        if len(paths) != reference_count:
            raise ValueError(
                f"Checkpoint expects {reference_count} references, but "
                f"{len(paths)} --reference-roi paths were provided"
            )
        summary = {
            "reference_mode": "explicit_set",
            "reference_count": reference_count,
            "reference_paths": [str(path) for path in paths],
        }
    else:
        raise ValueError(
            "Provide --reference-sequence-root/--reference-video-id or "
            "repeat --reference-roi for the configured reference count"
        )
    references = torch.stack(
        [load_image_tensor(path, image_size) for path in paths],
        dim=0,
    )
    return references.unsqueeze(0), summary


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(
        args.checkpoint,
        device,
        reference_count=args.reference_count,
    )
    detail_head = None
    detail_cfg: dict[str, object] = {}
    if args.detail_checkpoint is not None:
        if not args.detail_checkpoint.exists():
            raise FileNotFoundError(
                f"Detail checkpoint not found: {args.detail_checkpoint}"
            )
        detail_head, detail_cfg = load_detail_head(
            str(args.detail_checkpoint),
            device,
        )
    image_size = int(cfg.get("image_size", 192))
    reference_count = int(cfg.get("reference_count", 1))

    geometry = np.load(args.geometry_sequence).astype(np.float32)
    geometry = geometry[None] if geometry.ndim == 1 else geometry
    if geometry.ndim != 2 or geometry.shape[1] != 81:
        raise ValueError(f"Expected geometry sequence [T, 81], got {geometry.shape}")
    if args.pose_sequence is None:
        pose = neutral_pose_sequence(len(geometry))
    else:
        pose = np.load(args.pose_sequence).astype(np.float32)
        pose = pose[None] if pose.ndim == 1 else pose
        if pose.ndim != 2 or pose.shape[1] < 6:
            raise ValueError(f"Expected pose sequence [T, >=6], got {pose.shape}")
        pose = pose[:, :6]
    mouth_alignment5 = None
    mouth_projection63 = None
    if (
        args.mouth_alignment_sequence is not None
        and args.mouth_projection_sequence is not None
    ):
        raise ValueError(
            "Provide either mouth alignment5 or mouth projection63, not both"
        )
    if args.mouth_projection_sequence is not None:
        mouth_projection63 = np.load(
            args.mouth_projection_sequence
        ).astype(np.float32)
        mouth_projection63 = (
            mouth_projection63[None]
            if mouth_projection63.ndim == 1
            else mouth_projection63
        )
        if (
            mouth_projection63.ndim != 2
            or mouth_projection63.shape[1] != 63
        ):
            raise ValueError(
                "Expected mouth projection sequence [T, 63], "
                f"got {mouth_projection63.shape}"
            )
        if not np.isfinite(mouth_projection63).all():
            raise ValueError("mouth projection contains invalid values")
        projection_start = (
            args.mouth_projection_frame_start
            if args.mouth_projection_frame_start is not None
            else (args.source_frame_start or 0)
        )
        mouth_projection63 = mouth_projection63[projection_start:]
    if args.mouth_alignment_sequence is not None:
        mouth_alignment5 = np.load(args.mouth_alignment_sequence).astype(
            np.float32
        )
        mouth_alignment5 = (
            mouth_alignment5[None]
            if mouth_alignment5.ndim == 1
            else mouth_alignment5
        )
        if mouth_alignment5.ndim != 2 or mouth_alignment5.shape[1] != 5:
            raise ValueError(
                "Expected mouth alignment sequence [T, 5], "
                f"got {mouth_alignment5.shape}"
            )
        if (
            not np.isfinite(mouth_alignment5).all()
            or np.any(mouth_alignment5[:, 2] <= 0)
        ):
            raise ValueError("mouth alignment contains invalid values")
        alignment_start = (
            args.mouth_alignment_frame_start
            if args.mouth_alignment_frame_start is not None
            else (args.source_frame_start or 0)
        )
        mouth_alignment5 = mouth_alignment5[alignment_start:]
    elif (
        mouth_projection63 is None
        and bool(cfg.get("require_mouth_alignment", False))
        and not bool(cfg.get("require_mouth_projection", False))
    ):
        raise ValueError(
            "This checkpoint was trained with exact mouth alignment. "
            "Provide --mouth-alignment-sequence."
        )
    if (
        mouth_projection63 is None
        and bool(cfg.get("require_mouth_projection", False))
    ):
        raise ValueError(
            "This checkpoint was trained with frontal2d projection63. "
            "Provide --mouth-projection-sequence."
        )

    length = min(len(geometry), len(pose))
    if mouth_alignment5 is not None:
        length = min(length, len(mouth_alignment5))
    if mouth_projection63 is not None:
        length = min(length, len(mouth_projection63))
    geometry, pose = geometry[:length], pose[:length]
    if mouth_alignment5 is not None:
        mouth_alignment5 = mouth_alignment5[:length]
    if mouth_projection63 is not None:
        mouth_projection63 = mouth_projection63[:length]

    audio_features = load_wav2vec_features(
        args.audio_features,
        feature_dim=int(cfg.get("audio_feature_dim", 768)),
    )
    contexts = parse_audio_contexts(cfg.get("audio_contexts", "1,2,3"))
    scale = (
        float(args.video_to_audio_scale)
        if args.video_to_audio_scale is not None
        else float(cfg.get("video_to_audio_scale", 1.6666667))
    )
    audio_spec = AudioWindowSpec(
        feature_dim=int(cfg.get("audio_feature_dim", 768)),
        video_to_audio_scale=scale,
        contexts=contexts,
        speed_aware=bool(cfg.get("audio_speed_aware", True)),
    )
    target_frame_indices = np.arange(
        args.target_frame_start,
        args.target_frame_start + length,
        dtype=np.int64,
    )
    audio_windows, audio_centers = build_wav2vec_windows_for_frames(
        audio_features,
        target_frame_indices,
        audio_spec,
    )

    if args.source_sequence_root is not None:
        if not args.source_video_id:
            raise ValueError("--source-video-id is required with --source-sequence-root")
        source_sequence, loaded_summary = load_reference_sequence(
            args.source_sequence_root,
            args.source_video_id,
            image_size,
            length,
            frame_start=args.source_frame_start,
            frame_end=args.source_frame_end,
        )
        source_summary = {
            key.replace("reference_", "source_", 1): value
            for key, value in loaded_summary.items()
        }
        source_single = None
    elif args.source_roi is not None:
        source_single = load_image_tensor(
            args.source_roi, image_size
        ).unsqueeze(0).to(device)
        source_sequence = None
        source_summary = {
            "source_mode": "single",
            "source_roi": str(args.source_roi),
        }
    else:
        raise ValueError(
            "Provide --source-roi or --source-sequence-root/--source-video-id"
        )
    reference, reference_summary = load_reference_set(
        args,
        image_size,
        reference_count,
    )
    reference = reference.to(device)

    frame_groups: list[np.ndarray] = []
    diagnostic_groups: dict[str, list[np.ndarray]] = {
        "synthesis_rgb": [],
        "replace_alpha": [],
        "masked_source": [],
        "geometry_lip_mask": [],
        "geometry_inner_mouth_mask": [],
    }
    if detail_head is not None:
        diagnostic_groups.update(
            {
                "base_rgb": [],
                "detail_residual": [],
                "detail_support": [],
                "detail_gate": [],
            }
        )
    fusion_weight_groups: list[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(
            range(0, length, args.batch_size),
            desc="render_v8_audio_film",
        ):
            end = min(length, start + args.batch_size)
            geometry_t = torch.from_numpy(geometry[start:end]).to(device)
            pose_t = torch.from_numpy(pose[start:end]).to(device)
            audio_t = torch.from_numpy(audio_windows[start:end]).to(device)
            alignment_t = (
                None
                if mouth_alignment5 is None
                else torch.from_numpy(mouth_alignment5[start:end]).to(device)
            )
            projection_t = (
                None
                if mouth_projection63 is None
                else torch.from_numpy(
                    mouth_projection63[start:end]
                ).to(device)
            )
            if source_sequence is None:
                source_t = source_single.expand(end - start, -1, -1, -1)
            else:
                source_t = source_sequence[start:end].to(device)
            reference_t = reference.expand(
                end - start,
                -1,
                -1,
                -1,
                -1,
            )
            out = model(
                source_t,
                reference_t,
                geometry_t,
                pose_t,
                audio_t,
                mouth_alignment5=alignment_t,
                mouth_projection63=projection_t,
            )
            if detail_head is not None:
                detail_out = detail_head(
                    out["rgb"],
                    out["synthesis_rgb"],
                    out["masked_source"],
                    out["geometry_lip_mask"],
                    out["geometry_inner_mouth_mask"],
                )
                out["base_rgb"] = out["rgb"]
                out["rgb"] = detail_out["rgb"]
                out["detail_residual"] = detail_out["detail_residual"]
                out["detail_support"] = detail_out["detail_support"]
                out["detail_gate"] = detail_out["detail_gate"]
            frame_groups.append(
                out["rgb"].cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy()
            )
            if "audio_fusion_weights" in out:
                fusion_weight_groups.append(
                    out["audio_fusion_weights"].cpu().numpy()
                )
            if args.save_diagnostics:
                for name in diagnostic_groups:
                    diagnostic_groups[name].append(
                        out[name].cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy()
                    )

    frames = np.concatenate(frame_groups, axis=0).astype(np.float32)
    np.save(args.out_dir / "pred_roi_rgb.npy", frames)
    np.save(args.out_dir / "audio_center_indices.npy", audio_centers)
    Image.fromarray(np.uint8(frames[0] * 255)).save(
        args.out_dir / "preview_first_frame.jpg"
    )
    silent_video = args.out_dir / "pred_roi_silent.mp4"
    write_video(silent_video, frames, args.fps)
    result = {
        "stage": "pose_aware_roi_generator_v8_audio_film",
        "frames": len(frames),
        "checkpoint": str(args.checkpoint),
        **reference_summary,
        "audio_features": str(args.audio_features),
        "audio_contexts": list(contexts),
        "video_to_audio_scale": scale,
        "target_frame_start": args.target_frame_start,
        "mouth_raster_mode": (
            "frontal2d_projection63"
            if mouth_projection63 is not None
            else (
                "exact_mouth_alignment5"
                if mouth_alignment5 is not None
                else "legacy_pose_heuristic"
            )
        ),
        "silent_video": str(silent_video),
        **source_summary,
    }
    if args.detail_checkpoint is not None:
        result["detail_checkpoint"] = str(args.detail_checkpoint)
        result["detail_stage"] = "lip_confined_high_frequency_residual"
        result["detail_residual_scale"] = float(
            detail_cfg.get("detail_residual_scale", 0.12)
        )
    if args.mouth_alignment_sequence is not None:
        result["mouth_alignment_sequence"] = str(
            args.mouth_alignment_sequence
        )
    if args.mouth_projection_sequence is not None:
        result["mouth_projection_sequence"] = str(
            args.mouth_projection_sequence
        )
    if fusion_weight_groups:
        fusion_weights = np.concatenate(fusion_weight_groups, axis=0).astype(np.float32)
        np.save(args.out_dir / "audio_fusion_weights.npy", fusion_weights)
        result["mean_audio_fusion_weights"] = fusion_weights.mean(axis=0).tolist()
    if args.save_diagnostics:
        for name, groups in diagnostic_groups.items():
            values = np.concatenate(groups, axis=0).astype(np.float32)
            np.save(args.out_dir / f"{name}.npy", values)
            if name == "detail_residual":
                values = np.clip(
                    values
                    / max(
                        1e-6,
                        float(detail_cfg.get("detail_residual_scale", 0.12)),
                    )
                    * 0.5
                    + 0.5,
                    0.0,
                    1.0,
                )
            video_values = (
                np.repeat(values, 3, axis=-1)
                if values.shape[-1] == 1
                else values
            )
            write_video(
                args.out_dir / f"{name}_silent.mp4",
                video_values,
                args.fps,
            )
    if args.wav_path is not None:
        audio_video = args.out_dir / "pred_roi_with_audio.mp4"
        if mux_audio(silent_video, args.wav_path, audio_video):
            result["audio_video"] = str(audio_video)
    (args.out_dir / "summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
