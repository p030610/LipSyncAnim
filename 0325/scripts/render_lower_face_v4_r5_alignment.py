from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    COORDINATE_CONTRACT_VERSION,
    LowerFaceStructureV4,
    LowerFaceStructureV4Config,
    LowerFaceIdentityDetailV4E,
    LowerFaceIdentityDetailV4EConfig,
    LowerFaceJointDetailV4F,
    LowerFaceJointDetailV4FConfig,
    LowerFaceAuthorityV4H,
    LowerFaceAuthorityV4HConfig,
    LowerFaceAudioAuthorityV4I,
    LowerFaceAudioAuthorityV4IConfig,
    LowerFaceTemporalAuthorityV4K,
    LowerFaceTemporalAuthorityV4KConfig,
    LowerFaceTextureV4,
    LowerFaceTextureV4Config,
    Mixed50RendererDataset,
    build_source_space_union_masks,
    reproject_driving_geometry_to_source,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R5 source-space cross-driving placement review.")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth",
    )
    parser.add_argument("--detail-checkpoint", type=Path)
    parser.add_argument(
        "--index", type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
    )
    parser.add_argument(
        "--split", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_v4_r5_alignment",
    )
    parser.add_argument("--clip-id", action="append", default=[])
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--driver-offset", type=int, default=60)
    parser.add_argument("--fps", type=float, default=25.0)
    return parser.parse_args()


def load_model(path: Path, device: torch.device) -> LowerFaceTextureV4:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("coordinate_contract_version") != COORDINATE_CONTRACT_VERSION:
        raise ValueError(f"Checkpoint does not use {COORDINATE_CONTRACT_VERSION}: {path}")
    structure_path = Path(state["structure_checkpoint"])
    if not structure_path.is_absolute():
        structure_path = PROJECT_ROOT / structure_path
    structure_state = torch.load(structure_path, map_location="cpu", weights_only=False)
    structure = LowerFaceStructureV4(LowerFaceStructureV4Config(**structure_state["config"]))
    structure.load_state_dict(structure_state["model"])
    model = LowerFaceTextureV4(structure, LowerFaceTextureV4Config(**state["config"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def load_detail_model(
    path: Path, texture: LowerFaceTextureV4, device: torch.device
) -> LowerFaceIdentityDetailV4E:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("coordinate_contract_version") != COORDINATE_CONTRACT_VERSION:
        raise ValueError(f"Detail checkpoint has an incompatible coordinate contract: {path}")
    if state.get("architecture") == "lower_face_temporal_authority_v4k":
        base_path = Path(state["base_checkpoint"])
        if not base_path.is_absolute():
            base_path = PROJECT_ROOT / base_path
        base_model = load_detail_model(base_path, texture, device)
        model = LowerFaceTemporalAuthorityV4K(
            base_model, LowerFaceTemporalAuthorityV4KConfig(**state["temporal_config"])
        )
    elif state.get("architecture") == "lower_face_audio_authority_v4i":
        base_path = Path(state["base_checkpoint"])
        if not base_path.is_absolute():
            base_path = PROJECT_ROOT / base_path
        base_model = load_detail_model(base_path, texture, device)
        model = LowerFaceAudioAuthorityV4I(
            base_model, LowerFaceAudioAuthorityV4IConfig(**state["audio_config"])
        )
    elif state.get("architecture") == "lower_face_authority_v4h":
        base_path = Path(state["base_checkpoint"])
        if not base_path.is_absolute():
            base_path = PROJECT_ROOT / base_path
        base_model = load_detail_model(base_path, texture, device)
        model = LowerFaceAuthorityV4H(
            base_model, LowerFaceAuthorityV4HConfig(**state["authority_config"])
        )
    elif state.get("architecture") == "lower_face_adversarial_v4g":
        r6b_path = Path(state["r6b_checkpoint"])
        if not r6b_path.is_absolute():
            r6b_path = PROJECT_ROOT / r6b_path
        r6b_state = torch.load(r6b_path, map_location="cpu", weights_only=False)
        r6a_path = Path(r6b_state["detail_checkpoint"])
        if not r6a_path.is_absolute():
            r6a_path = PROJECT_ROOT / r6a_path
        r6a_state = torch.load(r6a_path, map_location="cpu", weights_only=False)
        detail = LowerFaceIdentityDetailV4E(
            texture, LowerFaceIdentityDetailV4EConfig(**r6a_state["config"])
        )
        model = LowerFaceJointDetailV4F(
            detail, LowerFaceJointDetailV4FConfig(**r6b_state["joint_config"])
        )
    else:
        model = LowerFaceIdentityDetailV4E(
            texture, LowerFaceIdentityDetailV4EConfig(**state["config"])
        )
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def bgr(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + 0.5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (8, 8, 8), -1)
    cv2.putText(result, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def points_panel(image: np.ndarray, points: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    result = image.copy()
    for x, y in points:
        cv2.circle(result, (int(round(x)), int(round(y))), 1, color, -1, cv2.LINE_AA)
    return result


def canonical_panel(geometry: np.ndarray, width: int, height: int) -> np.ndarray:
    panel = np.full((height, width, 3), 20, dtype=np.uint8)
    points = np.asarray(geometry[:, :2], dtype=np.float32)
    center = np.median(points, axis=0)
    points = points - center
    extent = np.quantile(np.abs(points), 0.98, axis=0).clip(1e-4, None)
    scale = min((width - 34) / (2 * extent[0]), (height - 54) / (2 * extent[1]))
    points = points * scale + np.asarray([width / 2, (height + 22) / 2], np.float32)
    return points_panel(panel, points, (60, 225, 60))


def mask_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = image.copy()
    active = mask > 0.01
    result[active] = np.uint8(0.42 * result[active] + 0.58 * np.asarray((30, 75, 235)))
    return result


def h264(source: Path, output: Path, fps: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
            "-an", "-r", f"{fps:.6f}", "-c:v", "libx264", "-preset", "slow",
            "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ],
        check=True,
    )


def local_clip(dataset: Mixed50RendererDataset, clip_id: str) -> int:
    for selected, base_clip in enumerate(dataset.local_clips):
        if dataset.base.clips[base_clip].row["clip_id"] == clip_id:
            return selected
    raise ValueError(f"Validation clip not found: {clip_id}")


def render_clip(
    dataset: Mixed50RendererDataset,
    model: LowerFaceTextureV4,
    clip_id: str,
    frames: int,
    driver_offset: int,
    fps: float,
    output_dir: Path,
    device: torch.device,
) -> dict:
    selected = local_clip(dataset, clip_id)
    count = min(int(dataset.frame_counts[selected]), int(frames))
    if count < 2:
        raise ValueError(f"Clip is too short for R5: {clip_id}")
    source_start = max(0, (int(dataset.frame_counts[selected]) - count - driver_offset) // 2)
    reference = dataset.base[dataset._base_index(selected, source_start + count // 2)]
    references_rgb = reference["references_rgb"][None].to(device)
    reference_points = reference["reference_points_px"][None].to(device)
    row = dataset.base.clips[dataset.local_clips[selected]].row
    metadata = dataset.base._load_metadata(dataset.local_clips[selected], row)

    output_dir.mkdir(parents=True, exist_ok=True)
    review_temp = output_dir / f"{clip_id}_r5_review_mp4v.mp4"
    clean_temp = output_dir / f"{clip_id}_r5_composite_mp4v.mp4"
    review_output = output_dir / f"{clip_id}_r5_alignment_review_h264.mp4"
    clean_output = output_dir / f"{clip_id}_r5_composite_h264.mp4"
    review_writer = cv2.VideoWriter(str(review_temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 512))
    clean_writer = cv2.VideoWriter(str(clean_temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 256))
    coverage, added_area, center_motion = [], [], []
    previous_center = None

    for local_frame in tqdm(range(count), desc=f"R5 {clip_id}"):
        source_frame = source_start + local_frame
        driver_frame = min(source_frame + driver_offset, int(row["frame_count"]) - 1)
        sample = dataset.base[dataset._base_index(selected, source_frame)]
        driving_xyz_np = np.asarray(metadata["geometry"][driver_frame], dtype=np.float32).copy()
        driving81_np = np.asarray(metadata["geometry81"][driver_frame], dtype=np.float32).copy()
        driving_xyz = torch.from_numpy(driving_xyz_np)[None].to(device)
        driving81 = torch.from_numpy(driving81_np)[None].to(device)
        with torch.inference_mode():
            projected = reproject_driving_geometry_to_source(
                driving_xyz, sample["projection19"][None].to(device),
                sample["face_to_crop_affine"][None].to(device),
            )[0].float().cpu()
        masks = build_source_space_union_masks(
            sample["edit_mask"][0].numpy(), sample["nose_exclusion_mask"][0].numpy(),
            sample["source_points_px"].numpy(), projected.numpy(),
        )
        source = sample["source_rgb"][None].to(device)
        union = torch.from_numpy(masks["edit"])[None, None].to(device)
        source_masked = source * (1.0 - union)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            prediction = model(
                source_rgb=source,
                source_masked=source_masked,
                references_rgb=references_rgb,
                target_points_px=projected[None].to(device),
                reference_points_px=reference_points,
                geometry81=driving81,
            )
        alpha = torch.from_numpy(masks["alpha_target"])[None, None].to(device)
        composite = source * (1.0 - alpha) + prediction["completion"] * alpha
        base_completion = prediction.get("base_completion", prediction["completion"])
        base_composite = source * (1.0 - alpha) + base_completion * alpha

        clipped = np.rint(projected.numpy()).astype(np.int32)
        valid = (clipped[:, 0] >= 0) & (clipped[:, 0] < 320) & (clipped[:, 1] >= 0) & (clipped[:, 1] < 256)
        expected = np.asarray(masks["support_point_valid"], dtype=bool) & valid
        covered = masks["edit"][clipped[expected, 1], clipped[expected, 0]] > 0
        coverage.append(float(covered.mean()) if len(covered) else 1.0)
        added_area.append(float(np.maximum(masks["edit"] - masks["source_native_edit"], 0).mean()))
        center = projected.numpy().mean(axis=0)
        if previous_center is not None:
            center_motion.append(float(np.linalg.norm(center - previous_center)))
        previous_center = center

        source_bgr = bgr(sample["source_rgb"])
        source_geometry = points_panel(source_bgr, sample["source_points_px"].numpy(), (60, 225, 60))
        projected_bgr = points_panel(source_bgr, projected.numpy(), (60, 225, 60))
        union_bgr = points_panel(mask_overlay(source_bgr, masks["edit"]), projected.numpy(), (60, 225, 60))
        panels = [
            label(source_geometry, f"source f{source_frame} + native geometry"),
            label(canonical_panel(driving_xyz_np, 320, 256), f"canonical driver f{driver_frame}"),
            label(projected_bgr, "driver geometry -> source pose"),
            label(union_bgr, "source-space union mask"),
            label(bgr(base_completion[0]), "R4 completion"),
            label(bgr(prediction["completion"][0]), "R6A completion"),
            label(bgr(base_composite[0]), "R4 composite"),
            label(bgr(composite[0]), "R6A composite"),
        ]
        review_writer.write(np.concatenate([np.concatenate(panels[:4], axis=1), np.concatenate(panels[4:8], axis=1)], axis=0))
        clean_writer.write(bgr(composite[0]))

    review_writer.release()
    clean_writer.release()
    h264(review_temp, review_output, fps)
    h264(clean_temp, clean_output, fps)
    review_temp.unlink(missing_ok=True)
    clean_temp.unlink(missing_ok=True)
    return {
        "clip_id": clip_id,
        "domain": str(row["domain"]),
        "frames": count,
        "source_start": source_start,
        "driver_offset": driver_offset,
        "mean_driven_control_coverage": float(np.mean(coverage)),
        "minimum_driven_control_coverage": float(np.min(coverage)),
        "mean_added_union_fraction": float(np.mean(added_area)),
        "projected_center_velocity_mean_px": float(np.mean(center_motion)) if center_motion else 0.0,
        "projected_center_velocity_p95_px": float(np.percentile(center_motion, 95)) if center_motion else 0.0,
        "review_video": str(review_output),
        "composite_video": str(clean_output),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texture = load_model(args.checkpoint, device)
    model = load_detail_model(args.detail_checkpoint, texture, device) if args.detail_checkpoint else texture
    dataset = Mixed50RendererDataset(
        args.index, args.split, "val", reference_count=5, seed=513,
        upper_boundary_mode="tracked_anchor_curved_v3", upper_overlap_px=14,
        boundary_tracking_correction=0.05, transition_safety_dilate_px=3,
    )
    clips = args.clip_id or ["AnnMarieBuerkle_0", "id00996_000000"]
    rows = [
        render_clip(dataset, model, clip, args.frames, args.driver_offset, args.fps, args.output_dir, device)
        for clip in clips
    ]
    gate = {
        "coverage_at_least_95pct": all(row["minimum_driven_control_coverage"] >= 0.95 for row in rows),
        "finite_temporal_placement": all(np.isfinite(row["projected_center_velocity_p95_px"]) for row in rows),
    }
    summary = {
        "stage": "lower_face_v4_r5_alignment",
        "checkpoint": str(args.checkpoint),
        "detail_checkpoint": str(args.detail_checkpoint) if args.detail_checkpoint else None,
        "coordinate_contract_version": COORDINATE_CONTRACT_VERSION,
        "clips": rows,
        "gate": {**gate, "passed": all(gate.values())},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
