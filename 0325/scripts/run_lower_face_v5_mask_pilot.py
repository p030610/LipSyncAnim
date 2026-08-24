from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.lib.format import open_memmap
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    Mixed50RendererDataset,
    build_mask_contract_v5,
    composite_owned_rgb_v5,
    reproject_driving_geometry_to_source,
    validate_mask_contract_v5,
)


CACHE_NAMES = (
    "source_lip_support",
    "target_lip_support",
    "aligned_reference_guard",
    "swept_mouth_union",
    "edit_union",
    "nose_exclusion",
    "direct_rgb_ownership",
    "safe_reference_skin",
    "mouth_skin_transition",
    "opaque_inpaint_core",
    "outer_feather",
    "alpha_target",
)
CLIPS = (
    ("AnnMarieBuerkle_0", "hdtf"),
    ("id00996_000000", "voxceleb2"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V5.1 real-data mask-contract pilot.")
    parser.add_argument(
        "--index",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_v5_mask_pilot",
    )
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--driver-offset", type=int, default=60)
    parser.add_argument("--fps", type=float, default=25.0)
    return parser.parse_args()


def tensor_bgr(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(
        value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + 0.5
    )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label(image: np.ndarray, title: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (7, 7, 7), -1)
    cv2.putText(
        result,
        title,
        (6, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return result


def gray(value: np.ndarray) -> np.ndarray:
    image = np.uint8(np.clip(value, 0, 1) * 255)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def overlay(
    image: np.ndarray,
    fields: tuple[tuple[np.ndarray, tuple[int, int, int]], ...],
) -> np.ndarray:
    result = image.astype(np.float32)
    for field, color in fields:
        alpha = np.clip(field.astype(np.float32), 0, 1)[..., None] * 0.52
        result = result * (1.0 - alpha) + np.asarray(color, np.float32) * alpha
    return np.uint8(np.clip(result, 0, 255))


def ownership_panel(masks: dict[str, np.ndarray]) -> np.ndarray:
    height, width = masks["edit_union"].shape
    result = np.full((height, width, 3), (190, 80, 35), dtype=np.uint8)
    result[masks["safe_reference_skin"] > 0] = (55, 175, 55)
    result[masks["mouth_skin_transition"] > 0] = (30, 210, 225)
    result[masks["direct_rgb_ownership"] > 0] = (45, 45, 225)
    result[masks["nose_exclusion"] > 0] = (200, 50, 180)
    return result


def masked_input(image: np.ndarray, masks: dict[str, np.ndarray]) -> np.ndarray:
    result = image.copy()
    result[masks["edit_union"] > 0] = 0
    return result


def points_overlay(
    image: np.ndarray, source_points: np.ndarray, target_points: np.ndarray
) -> np.ndarray:
    result = image.copy()
    for points, color in ((source_points, (255, 110, 35)), (target_points, (35, 45, 255))):
        for x, y in points:
            cv2.circle(result, (int(round(x)), int(round(y))), 1, color, -1, cv2.LINE_AA)
    return result


def sheet(
    domain: str,
    mode: str,
    source_frame: int,
    driver_frame: int,
    source: np.ndarray,
    driver: np.ndarray,
    source_points: np.ndarray,
    target_points: np.ndarray,
    masks: dict[str, np.ndarray],
) -> np.ndarray:
    contour = points_overlay(source, source_points, target_points)
    ownership = ownership_panel(masks)
    panels = (
        (source, f"SOURCE RGB f{source_frame}"),
        (driver, f"DRIVING RGB f{driver_frame}" if mode == "cross" else "SAME-FRAME GT RGB"),
        (contour, "BLUE/RED: SOURCE/TARGET POINTS"),
        (overlay(source, ((masks["source_lip_support"], (255, 110, 35)), (masks["target_lip_support"], (35, 45, 255)))), "SOURCE/TARGET LIP SUPPORT"),
        (masked_input(source, masks), "MASKED NETWORK INPUT"),
        (gray(masks["source_lip_support"]), "SOURCE LIP SUPPORT"),
        (gray(masks["target_lip_support"]), "TARGET LIP SUPPORT"),
        (gray(masks["aligned_reference_guard"]), "ALIGNED REFERENCE GUARD"),
        (gray(masks["swept_mouth_union"]), "SWEPT MOUTH UNION"),
        (gray(masks["edit_union"]), "CONNECTED EDIT UNION"),
        (gray(masks["direct_rgb_ownership"]), "DIRECT MOUTH OWNERSHIP"),
        (gray(masks["safe_reference_skin"]), "SAFE REFERENCE SKIN"),
        (gray(masks["mouth_skin_transition"]), "MOUTH/SKIN TRANSITION"),
        (gray(masks["opaque_inpaint_core"]), "OPAQUE INPAINT CORE"),
        (gray(masks["outer_feather"]), "OUTER FEATHER"),
        (gray(masks["alpha_target"]), "DISTANCE ALPHA"),
        (gray(masks["nose_exclusion"]), "NOSE EXCLUSION"),
        (ownership, "EXCLUSIVE PIXEL OWNERSHIP"),
        (overlay(source, ((masks["edit_union"], (30, 40, 230)), (masks["nose_exclusion"], (200, 50, 180)))), "EDIT + NOSE ON SOURCE"),
        (overlay(source, ((masks["direct_rgb_ownership"], (45, 45, 225)), (masks["safe_reference_skin"], (55, 175, 55)), (masks["mouth_skin_transition"], (30, 210, 225)))), "OWNERSHIP ON SOURCE"),
    )
    rows = [
        np.hstack([label(image, title) for image, title in panels[start : start + 5]])
        for start in range(0, len(panels), 5)
    ]
    header = np.full((72, source.shape[1] * 5, 3), 8, dtype=np.uint8)
    subtitle = (
        "All RGB, geometry and masks share one timestamp"
        if mode == "same"
        else "Driving articulation is reprojected into source coordinates; driving RGB is not source-pixel GT"
    )
    cv2.putText(header, f"{domain.upper()} V5.1 {mode.upper()}-FRAME MASK QA", (15, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (250, 250, 250), 2, cv2.LINE_AA)
    cv2.putText(header, subtitle, (15, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 210, 225), 1, cv2.LINE_AA)
    return np.vstack([header, *rows])


def h264(source: Path, output: Path, fps: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(source), "-an",
            "-r", f"{fps:.6f}", "-c:v", "libx264", "-preset", "slow",
            "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ],
        check=True,
    )


def find_selected_clip(dataset: Mixed50RendererDataset, clip_id: str) -> int:
    for selected, base_clip in enumerate(dataset.local_clips):
        if dataset.base.clips[base_clip].row["clip_id"] == clip_id:
            return selected
    raise ValueError(f"V5.1 clip is not in the validation split: {clip_id}")


def exterior_modification_count(source_bgr: np.ndarray, masks: dict[str, np.ndarray]) -> int:
    direct = np.full_like(source_bgr, 17)
    reference = np.full_like(source_bgr, 127)
    transition = np.full_like(source_bgr, 241)
    output = composite_owned_rgb_v5(source_bgr, direct, reference, transition, masks)
    exterior = masks["alpha_target"] == 0
    return int(np.count_nonzero(output[exterior] != source_bgr[exterior]))


def summarize_metrics(rows: list[dict[str, int | float]]) -> dict[str, dict[str, float]]:
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            values[key].append(float(value))
    return {
        key: {
            "min": float(np.min(items)),
            "mean": float(np.mean(items)),
            "max": float(np.max(items)),
        }
        for key, items in values.items()
    }


def process_clip(
    dataset: Mixed50RendererDataset,
    clip_id: str,
    expected_domain: str,
    frames: int,
    driver_offset: int,
    fps: float,
    output_dir: Path,
) -> dict:
    selected = find_selected_clip(dataset, clip_id)
    base_clip = dataset.local_clips[selected]
    row = dataset.base.clips[base_clip].row
    domain = str(row["domain"])
    if domain.lower() != expected_domain:
        raise ValueError(f"Unexpected domain for {clip_id}: {domain}")
    frame_count = int(row["frame_count"])
    count = min(int(frames), frame_count - int(driver_offset))
    if count < 2:
        raise ValueError(f"Clip is too short for V5.1: {clip_id}")
    source_start = max(0, (frame_count - count - driver_offset) // 2)
    metadata = dataset.base._load_metadata(base_clip, row)
    clip_dir = output_dir / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)

    first_sample = dataset.base[dataset._base_index(selected, source_start)]
    height, width = first_sample["edit_mask"].shape[-2:]
    cache = {
        name: open_memmap(
            clip_dir / f"{name}.npy",
            mode="w+",
            dtype=np.float16 if name == "alpha_target" else np.uint8,
            shape=(count, height, width),
        )
        for name in CACHE_NAMES
    }
    temp_video = clip_dir / f"{domain}_temporal_masks_mp4v.mp4"
    final_video = output_dir / f"{domain}_temporal_masks_h264.mp4"
    writer = cv2.VideoWriter(
        str(temp_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width * 4, height * 2)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {temp_video}")

    same_metrics: list[dict[str, int | float]] = []
    cross_metrics: list[dict[str, int | float]] = []
    same_sheet_args = None
    cross_sheet_args = None
    for local_frame in tqdm(range(count), desc=f"V5.1 {clip_id}", unit="frame"):
        source_frame = source_start + local_frame
        driver_frame = source_frame + driver_offset
        sample = dataset.base[dataset._base_index(selected, source_frame)]
        driver = dataset.base[dataset._base_index(selected, driver_frame)]
        source_points = sample["source_points_px"].numpy()
        driving_xyz = torch.from_numpy(
            np.asarray(metadata["geometry"][driver_frame], dtype=np.float32).copy()
        )[None]
        with torch.inference_mode():
            target_points = reproject_driving_geometry_to_source(
                driving_xyz,
                sample["projection19"][None],
                sample["face_to_crop_affine"][None],
            )[0].float().cpu().numpy()
        source_edit = sample["edit_mask"][0].numpy()
        source_nose = sample["nose_exclusion_mask"][0].numpy()
        same_masks = build_mask_contract_v5(source_edit, source_nose, source_points, source_points)
        cross_masks = build_mask_contract_v5(source_edit, source_nose, source_points, target_points)
        same_row = validate_mask_contract_v5(same_masks)
        cross_row = validate_mask_contract_v5(cross_masks)
        source_bgr = tensor_bgr(sample["source_rgb"])
        driver_bgr = tensor_bgr(driver["source_rgb"])
        same_row["exterior_modified_pixels"] = exterior_modification_count(source_bgr, same_masks)
        cross_row["exterior_modified_pixels"] = exterior_modification_count(source_bgr, cross_masks)
        same_metrics.append(same_row)
        cross_metrics.append(cross_row)

        for name, target in cache.items():
            value = cross_masks[name]
            target[local_frame] = value.astype(np.float16 if name == "alpha_target" else np.uint8)

        panels = (
            label(points_overlay(source_bgr, source_points, target_points), f"source f{source_frame}: source/target geometry"),
            label(overlay(source_bgr, ((cross_masks["edit_union"], (30, 40, 230)), (cross_masks["nose_exclusion"], (200, 50, 180)))), "connected edit + nose exclusion"),
            label(ownership_panel(cross_masks), "blue source | red direct | green reference | yellow transition"),
            label(gray(cross_masks["alpha_target"]), "distance alpha target"),
            label(driver_bgr, f"driving RGB f{driver_frame} (context only)"),
            label(gray(cross_masks["swept_mouth_union"]), "swept source-to-target mouth"),
            label(masked_input(source_bgr, cross_masks), "masked network input"),
            label(overlay(source_bgr, ((cross_masks["direct_rgb_ownership"], (45, 45, 225)), (cross_masks["safe_reference_skin"], (55, 175, 55)), (cross_masks["mouth_skin_transition"], (30, 210, 225)))), "exclusive ownership on source"),
        )
        writer.write(np.vstack((np.hstack(panels[:4]), np.hstack(panels[4:]))))

        if local_frame == count // 2:
            same_sheet_args = (
                domain, "same", source_frame, source_frame, source_bgr, source_bgr,
                source_points, source_points, same_masks,
            )
            cross_sheet_args = (
                domain, "cross", source_frame, driver_frame, source_bgr, driver_bgr,
                source_points, target_points, cross_masks,
            )

    writer.release()
    for target in cache.values():
        target.flush()
    h264(temp_video, final_video, fps)
    temp_video.unlink(missing_ok=True)
    if same_sheet_args is None or cross_sheet_args is None:
        raise RuntimeError(f"No QA frame selected for {clip_id}")
    same_path = output_dir / f"{domain}_same_frame_qa.jpg"
    cross_path = output_dir / f"{domain}_cross_articulation_qa.jpg"
    cv2.imwrite(str(same_path), sheet(*same_sheet_args), [cv2.IMWRITE_JPEG_QUALITY, 96])
    cv2.imwrite(str(cross_path), sheet(*cross_sheet_args), [cv2.IMWRITE_JPEG_QUALITY, 96])
    return {
        "clip_id": clip_id,
        "domain": domain,
        "frame_count": frame_count,
        "processed_frames": count,
        "source_start": source_start,
        "driver_offset": driver_offset,
        "same_frame": summarize_metrics(same_metrics),
        "cross_articulation": summarize_metrics(cross_metrics),
        "same_frame_sheet": str(same_path),
        "cross_articulation_sheet": str(cross_path),
        "temporal_video": str(final_video),
        "cache_dir": str(clip_dir),
    }


def zero_metric(rows: list[dict], mode: str, metric: str) -> bool:
    return all(float(row[mode][metric]["max"]) == 0.0 for row in rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = Mixed50RendererDataset(
        args.index,
        args.split,
        "val",
        reference_count=5,
        seed=513,
        upper_boundary_mode="tracked_anchor_curved_v3",
        upper_overlap_px=14,
        boundary_tracking_correction=0.05,
        transition_safety_dilate_px=3,
    )
    rows = [
        process_clip(
            dataset, clip_id, domain, args.frames, args.driver_offset, args.fps, args.output_dir
        )
        for clip_id, domain in CLIPS
    ]
    modes = ("same_frame", "cross_articulation")
    invariant_metrics = (
        "direct_reference_overlap_pixels",
        "direct_transition_overlap_pixels",
        "reference_transition_overlap_pixels",
        "ownership_unassigned_edit_pixels",
        "ownership_multiply_assigned_pixels",
        "edit_nose_overlap_pixels",
        "source_lip_uncovered_pixels",
        "target_lip_uncovered_pixels",
        "opaque_core_nonopaque_pixels",
        "nose_alpha_pixels",
        "exterior_modified_pixels",
    )
    gate: dict[str, bool | str] = {
        f"{mode}_{metric}_zero": zero_metric(rows, mode, metric)
        for mode in modes
        for metric in invariant_metrics
    }
    gate["same_frame_edit_is_connected"] = all(
        row["same_frame"]["edit_components"]["min"] == 1.0
        and row["same_frame"]["edit_components"]["max"] == 1.0
        for row in rows
    )
    gate["cross_articulation_edit_is_connected"] = all(
        row["cross_articulation"]["edit_components"]["min"] == 1.0
        and row["cross_articulation"]["edit_components"]["max"] == 1.0
        for row in rows
    )
    gate["same_frame_visual_alignment"] = "pending_visual_review"
    gate["cross_articulation_visual_placement"] = "pending_visual_review"
    gate["automatic_pass"] = all(value is True for value in gate.values() if isinstance(value, bool))
    statistics = {
        "stage": "lower_face_mask_contract_v5_1_real_data_pilot",
        "mask_contract": "lower_face_exclusive_ownership_v5",
        "clips": rows,
    }
    gate_report = {"stage": statistics["stage"], "gate": gate}
    (args.output_dir / "mask_statistics.json").write_text(
        json.dumps(statistics, indent=2), encoding="utf-8"
    )
    (args.output_dir / "gate_report.json").write_text(
        json.dumps(gate_report, indent=2), encoding="utf-8"
    )
    print(json.dumps(gate_report, indent=2))
    if not gate["automatic_pass"]:
        raise SystemExit("V5.1 automatic mask gate failed")


if __name__ == "__main__":
    main()
