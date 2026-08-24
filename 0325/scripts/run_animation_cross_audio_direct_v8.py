from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "0325" / "scripts"
for module_root in (SRC_ROOT, SCRIPTS_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from face_ai_blender.dataset import (  # noqa: E402
    bbox_from_mask,
    expand_bbox,
    extract_dark_hole_mask,
    fit_roi_to_box,
)
from face_ai_blender.infer import mux_audio, write_video  # noqa: E402
from lipsync_postprocess.restoration import (  # noqa: E402
    build_gfpgan,
    restore_frame_gfpgan,
)
from pose_aware_roi_generator.audio_conditioning import (  # noqa: E402
    load_wav2vec_features,
)
from run_hdtf_cross_audio_full_pipeline import (  # noqa: E402
    bidirectional_smooth,
    predict_audio_geometry,
)


FRAME_RE = re.compile(
    r"crop_f(?P<frame>\d+)_p\d+_mask\.(?:jpg|npy)$",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a self-contained HDTF audio-regressor and V8 RGB-generator "
            "cross-audio test on an existing animation face."
        )
    )
    parser.add_argument("--source-clip", default="P1_1")
    parser.add_argument(
        "--animation-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim\data\processed"),
    )
    parser.add_argument(
        "--native-animation-root",
        type=Path,
        default=Path(
            r"C:\LipSyncAnim\data\processed\animation_frontal2d_v2"
        ),
        help=(
            "MediaPipe-3D animation preprocessing root containing native "
            "ROI, pose6, and projection63 sequences."
        ),
    )
    parser.add_argument(
        "--original-mouth-mask-dir",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "perioral_completion_dataset"
        / "P1_1"
        / "original_mask",
    )
    parser.add_argument(
        "--driver-video",
        type=Path,
        default=Path(r"D:\LipSyncAnim_HDTF\clips_cfr25\DebbieDingell0_0.mp4"),
    )
    parser.add_argument("--driver-clip", default="DebbieDingell0_0")
    parser.add_argument("--driver-frame-start", type=int, default=3900)
    parser.add_argument(
        "--driver-audio-features",
        type=Path,
        default=Path(
            r"C:\LipSyncAnim_HDTF_ProbeData\processed\features_layer6"
            r"\DebbieDingell0_16khz\DebbieDingell0_0_c.npy"
        ),
    )
    parser.add_argument(
        "--audio-geometry-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "hdtf_audio_geometry_frontal2d_v2"
        / "checkpoint_best.pth",
    )
    parser.add_argument(
        "--rgb-generator-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "pose_aware_roi_generator_v8_hdtf_frontal2d_v2"
        / "checkpoint_best.pth",
    )
    parser.add_argument(
        "--gfpgan-checkpoint-root",
        type=Path,
        default=Path(r"C:\VideoRetalking\checkpoints"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "animation_cross_audio_direct_hdtf_v8_p1_1",
    )
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--geometry-batch-size", type=int, default=512)
    parser.add_argument("--rgb-batch-size", type=int, default=8)
    parser.add_argument("--geometry-smoothing", type=float, default=0.72)
    parser.add_argument("--reference-seed", type=int, default=325)
    parser.add_argument("--alignment-cx", type=float, default=96.0)
    parser.add_argument("--alignment-cy", type=float, default=82.0)
    parser.add_argument("--alignment-scale", type=float, default=129.0)
    parser.add_argument("--alignment-angle-deg", type=float, default=0.0)
    parser.add_argument(
        "--use-legacy-alignment-adapter",
        action="store_true",
        help=(
            "Use the old fixed alignment5 adapter. Native projection63 is "
            "required by default."
        ),
    )
    parser.add_argument("--generated-mask-dilate", type=int, default=2)
    parser.add_argument("--original-mask-dilate", type=int, default=2)
    parser.add_argument("--outer-feather", type=int, default=2)
    parser.add_argument(
        "--composite-mode",
        choices=("binary_union", "learned_alpha_native"),
        default="binary_union",
        help=(
            "Use the legacy binary union or the HDTF-style learned alpha "
            "at the native mouth box."
        ),
    )
    parser.add_argument("--skip-gfpgan", action="store_true")
    return parser.parse_args()


def run(command: list[str], env: dict[str, str] | None = None) -> None:
    print("$ " + " ".join(command), flush=True)
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"Command failed with exit code {completed.returncode}: "
            + " ".join(command)
        )


def frame_index(path: Path) -> int:
    match = FRAME_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unsupported animation frame name: {path.name}")
    return int(match.group("frame"))


def indexed_files(directory: Path, suffix: str) -> list[Path]:
    return sorted(
        [
            path
            for path in directory.glob(f"*{suffix}")
            if FRAME_RE.match(path.name)
        ],
        key=lambda path: (frame_index(path), path.name),
    )


def checkpoint_metadata(path: Path) -> dict[str, object]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = dict(payload.get("config", {}))
    return {
        "path": str(path.resolve()),
        "epoch": int(payload.get("epoch", -1)),
        "metrics": payload.get("metrics", payload.get("val_metrics", {})),
        "data_contract": {
            key: config.get(key)
            for key in (
                "audio_feature_root",
                "geometry_metadata_root",
                "geometry_root",
                "mouth_projection_root",
                "reference_count",
                "image_size",
            )
            if key in config
        },
    }


def load_source_pose(pose_dir: Path, frame_ids: list[int]) -> np.ndarray:
    pose_map = {
        frame_index(path): path
        for path in indexed_files(pose_dir, ".npy")
    }
    missing = [value for value in frame_ids if value not in pose_map]
    if missing:
        raise FileNotFoundError(
            f"Missing source pose frames: {missing[:10]} "
            f"(total={len(missing)})"
        )
    return np.stack(
        [np.load(pose_map[value]).astype(np.float32)[:6] for value in frame_ids]
    )


def load_native_animation_conditioning(
    native_root: Path,
    source_clip: str,
    frame_ids: list[int],
) -> tuple[np.ndarray, np.ndarray, Path]:
    identity = source_clip.rsplit("_", 1)[0]
    metadata_root = (
        native_root
        / "roi_metadata_frontal2d_v2"
        / f"{identity}_roi"
        / source_clip
    )
    frame_indices_path = metadata_root / "frame_indices.npy"
    pose_path = metadata_root / "pose6.npy"
    projection_path = metadata_root / "mouth_projection63.npy"
    for path in (frame_indices_path, pose_path, projection_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing native animation preprocessing output: {path}"
            )
    native_frames = np.load(frame_indices_path).astype(np.int64).reshape(-1)
    native_pose = np.load(pose_path).astype(np.float32)
    native_projection = np.load(projection_path).astype(np.float32)
    if native_pose.shape != (len(native_frames), 6):
        raise ValueError(
            f"Expected native pose6 [{len(native_frames)}, 6], "
            f"got {native_pose.shape}"
        )
    if native_projection.shape != (len(native_frames), 63):
        raise ValueError(
            f"Expected native projection63 [{len(native_frames)}, 63], "
            f"got {native_projection.shape}"
        )
    positions = {
        int(frame): index for index, frame in enumerate(native_frames)
    }
    missing = [frame for frame in frame_ids if frame not in positions]
    if missing:
        raise FileNotFoundError(
            "Animation frames are missing native projection63: "
            f"{missing[:20]} (total={len(missing)})"
        )
    selected = np.asarray(
        [positions[frame] for frame in frame_ids],
        dtype=np.int64,
    )
    return (
        native_pose[selected],
        native_projection[selected],
        metadata_root,
    )


def build_animation_projection63(
    frame_count: int,
    cx: float,
    cy: float,
    scale: float,
    angle_degrees: float,
) -> tuple[np.ndarray, np.ndarray]:
    angle = math.radians(float(angle_degrees))
    sine = float(math.sin(angle))
    cosine = float(math.cos(angle))
    alignment5 = np.asarray(
        [cx, cy, scale, sine, cosine],
        dtype=np.float32,
    )
    affine = np.asarray(
        [
            [scale * cosine, -scale * sine, cx],
            [scale * sine, scale * cosine, cy],
        ],
        dtype=np.float32,
    )
    projection = np.concatenate(
        [
            np.eye(3, dtype=np.float32).reshape(-1),
            np.zeros(3, dtype=np.float32),
            np.asarray([0.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32),
            np.zeros(40, dtype=np.float32),
            affine.reshape(-1),
        ]
    ).astype(np.float32)
    if projection.shape != (63,):
        raise RuntimeError(f"Invalid projection63 shape: {projection.shape}")
    return (
        np.repeat(projection[None], frame_count, axis=0),
        np.repeat(alignment5[None], frame_count, axis=0),
    )


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    binary = np.uint8(mask > 0.25)
    if radius <= 0:
        return binary
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (radius * 2 + 1, radius * 2 + 1),
    )
    return cv2.dilate(binary, kernel)


def outer_feather_alpha(mask: np.ndarray, radius: int) -> np.ndarray:
    binary = np.uint8(mask > 0)
    if radius <= 0:
        return binary.astype(np.float32)
    kernel = radius * 2 + 1
    blurred = cv2.GaussianBlur(
        binary.astype(np.float32),
        (kernel, kernel),
        sigmaX=max(0.5, radius / 2.0),
    )
    blurred[binary > 0] = 1.0
    return np.clip(blurred, 0.0, 1.0)


def match_patch_lab(
    patch_canvas_bgr: np.ndarray,
    source_bgr: np.ndarray,
    union_mask: np.ndarray,
    previous_delta: np.ndarray | None,
    ema: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dilated = cv2.dilate(np.uint8(union_mask > 0), kernel)
    ring = (dilated > 0) & (union_mask == 0)
    if int(ring.sum()) < 24:
        delta = (
            np.zeros(3, dtype=np.float32)
            if previous_delta is None
            else previous_delta
        )
        return patch_canvas_bgr, delta
    patch_lab = cv2.cvtColor(patch_canvas_bgr, cv2.COLOR_BGR2LAB).astype(
        np.float32
    )
    source_lab = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    delta = np.median(source_lab[ring] - patch_lab[ring], axis=0)
    delta = np.clip(
        delta.astype(np.float32),
        [-16.0, -10.0, -10.0],
        [16.0, 10.0, 10.0],
    )
    if previous_delta is not None:
        delta = ema * previous_delta + (1.0 - ema) * delta
    corrected_lab = patch_lab.copy()
    corrected_lab[union_mask > 0] += delta
    corrected_lab = np.clip(corrected_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(corrected_lab, cv2.COLOR_LAB2BGR), delta


def match_patch_lab_alpha(
    generated_bgr: np.ndarray,
    original_bgr: np.ndarray,
    alpha: np.ndarray,
    previous_delta: np.ndarray | None,
    ema: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    ring = (alpha > 0.05) & (alpha < 0.55)
    if int(ring.sum()) < 32:
        return generated_bgr, (
            np.zeros((3,), dtype=np.float32)
            if previous_delta is None
            else previous_delta
        )
    generated_lab = cv2.cvtColor(
        generated_bgr,
        cv2.COLOR_BGR2LAB,
    ).astype(np.float32)
    original_lab = cv2.cvtColor(
        original_bgr,
        cv2.COLOR_BGR2LAB,
    ).astype(np.float32)
    delta = np.median(
        original_lab[ring] - generated_lab[ring],
        axis=0,
    ).astype(np.float32)
    delta = np.clip(delta, [-12.0, -8.0, -8.0], [12.0, 8.0, 8.0])
    if previous_delta is not None:
        delta = ema * previous_delta + (1.0 - ema) * delta
    corrected = np.clip(
        generated_lab + delta[None, None],
        0,
        255,
    ).astype(np.uint8)
    return cv2.cvtColor(corrected, cv2.COLOR_LAB2BGR), delta


def label_panel(rgb: np.ndarray, text: str, size: int) -> np.ndarray:
    panel = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LANCZOS4)
    cv2.rectangle(panel, (0, 0), (size, 30), (0, 0, 0), -1)
    cv2.putText(
        panel,
        text,
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return panel


def read_driver_frames(
    video_path: Path,
    start: int,
    count: int,
) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open driver video: {video_path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames: list[np.ndarray] = []
    try:
        for _ in range(count):
            ok, bgr = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if len(frames) != count:
        raise RuntimeError(
            f"Driver decoded {len(frames)} frames, expected {count}"
        )
    return frames


def direct_composite(
    args: argparse.Namespace,
    original_paths: list[Path],
    masked_paths: list[Path],
    original_mask_paths: list[Path],
    render_dir: Path,
    frame_ids: list[int],
    native_metadata_root: Path | None,
) -> dict[str, list[np.ndarray]]:
    generated_rgb = np.load(render_dir / "pred_roi_rgb.npy", mmap_mode="r")
    geometry_masks = np.load(
        render_dir / "geometry_lip_mask.npy",
        mmap_mode="r",
    )
    frame_count = len(original_paths)
    if len(generated_rgb) != frame_count or len(geometry_masks) != frame_count:
        raise ValueError(
            "RGB/mask/source frame counts differ: "
            f"rgb={len(generated_rgb)} geometry_mask={len(geometry_masks)} "
            f"source={frame_count}"
        )

    replace_alpha = None
    native_boxes = None
    if args.composite_mode == "learned_alpha_native":
        if native_metadata_root is None:
            raise ValueError(
                "learned_alpha_native requires native projection metadata"
            )
        replace_alpha = np.load(
            render_dir / "replace_alpha.npy",
            mmap_mode="r",
        )
        metadata_frames = np.load(
            native_metadata_root / "frame_indices.npy"
        ).astype(np.int64)
        all_boxes = np.load(
            native_metadata_root / "mouth_boxes_xywh.npy"
        ).astype(np.int32)
        frame_to_position = {
            int(frame): index
            for index, frame in enumerate(metadata_frames)
        }
        missing = [
            frame for frame in frame_ids if frame not in frame_to_position
        ]
        if missing:
            raise FileNotFoundError(
                f"Native mouth boxes are missing frames: {missing[:20]}"
            )
        native_boxes = np.stack(
            [all_boxes[frame_to_position[frame]] for frame in frame_ids]
        )
        if len(replace_alpha) != frame_count:
            raise ValueError(
                f"replace_alpha has {len(replace_alpha)} frames, "
                f"expected {frame_count}"
            )

    gfpgan = (
        None
        if args.skip_gfpgan
        else build_gfpgan(args.gfpgan_checkpoint_root)
    )
    roi_frames: list[np.ndarray] = []
    source_frames: list[np.ndarray] = []
    direct_frames: list[np.ndarray] = []
    final_frames: list[np.ndarray] = []
    union_visuals: list[np.ndarray] = []
    generated_mask_visuals: list[np.ndarray] = []
    original_mask_visuals: list[np.ndarray] = []
    union_core_visuals: list[np.ndarray] = []
    feather_alpha_visuals: list[np.ndarray] = []
    color_delta: np.ndarray | None = None

    for index in tqdm(range(frame_count), desc="direct_animation_composite"):
        source_rgb = read_rgb(original_paths[index])
        source_bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
        height, width = source_rgb.shape[:2]
        roi_rgb = np.uint8(
            np.clip(generated_rgb[index], 0.0, 1.0) * 255.0 + 0.5
        )
        geometry_mask = np.asarray(
            geometry_masks[index, ..., 0],
            dtype=np.float32,
        )
        if args.composite_mode == "learned_alpha_native":
            assert replace_alpha is not None
            assert native_boxes is not None
            x, y, box_w, box_h = (
                int(value) for value in native_boxes[index]
            )
            x = int(np.clip(x, 0, width - 1))
            y = int(np.clip(y, 0, height - 1))
            box_w = int(np.clip(box_w, 1, width - x))
            box_h = int(np.clip(box_h, 1, height - y))
            alpha_roi = np.asarray(
                replace_alpha[index, ..., 0],
                dtype=np.float32,
            )
            generated_bgr = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR)
            original_roi = cv2.resize(
                source_bgr[y : y + box_h, x : x + box_w],
                (generated_bgr.shape[1], generated_bgr.shape[0]),
                interpolation=cv2.INTER_LANCZOS4,
            )
            generated_bgr, color_delta = match_patch_lab_alpha(
                generated_bgr,
                original_roi,
                alpha_roi,
                color_delta,
            )
            generated_fit = cv2.resize(
                generated_bgr,
                (box_w, box_h),
                interpolation=cv2.INTER_LANCZOS4,
            )
            alpha_fit = cv2.resize(
                alpha_roi,
                (box_w, box_h),
                interpolation=cv2.INTER_LINEAR,
            )
            alpha_fit = np.clip(alpha_fit, 0.0, 1.0)
            alpha = np.zeros((height, width, 1), dtype=np.float32)
            alpha[y : y + box_h, x : x + box_w, 0] = alpha_fit
            raw_region = (
                generated_fit.astype(np.float32) * alpha_fit[..., None]
                + source_bgr[y : y + box_h, x : x + box_w].astype(
                    np.float32
                )
                * (1.0 - alpha_fit[..., None])
            )
            direct_bgr = source_bgr.copy()
            direct_bgr[y : y + box_h, x : x + box_w] = np.uint8(
                np.clip(raw_region, 0, 255) + 0.5
            )

            generated_local = cv2.resize(
                geometry_mask,
                (box_w, box_h),
                interpolation=cv2.INTER_LINEAR,
            )
            generated_mask = np.zeros((height, width), dtype=np.uint8)
            generated_mask[y : y + box_h, x : x + box_w] = np.uint8(
                generated_local > 0.5
            )
            original_mask = np.uint8(alpha[..., 0] > 0.05)
            union_mask = np.uint8(alpha[..., 0] > 0.35)
            if gfpgan is None:
                final_bgr = direct_bgr
            else:
                restored_bgr = restore_frame_gfpgan(direct_bgr, gfpgan)
                core = cv2.dilate(
                    np.uint8(alpha_fit > 0.35),
                    cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE,
                        (3, 3),
                    ),
                )
                core = cv2.GaussianBlur(
                    core.astype(np.float32),
                    (5, 5),
                    0,
                )
                restore_alpha = np.zeros(
                    (height, width, 1),
                    dtype=np.float32,
                )
                restore_alpha[
                    y : y + box_h,
                    x : x + box_w,
                    0,
                ] = core
                final_bgr = np.uint8(
                    np.clip(
                        restored_bgr.astype(np.float32) * restore_alpha
                        + direct_bgr.astype(np.float32)
                        * (1.0 - restore_alpha),
                        0,
                        255,
                    )
                    + 0.5
                )
        else:
            masked_rgb = read_rgb(masked_paths[index])
            hole = extract_dark_hole_mask(
                masked_rgb,
                threshold=8,
                min_area=max(64, height * width // 2048),
            )
            x, y, box_w, box_h = expand_bbox(
                bbox_from_mask(hole),
                1.08,
                source_rgb.shape[:2],
            )
            patch_rgb = fit_roi_to_box(
                roi_rgb,
                box_w,
                box_h,
                mode="keep_aspect_crop",
            )
            patch_canvas_rgb = source_rgb.copy()
            patch_canvas_rgb[y : y + box_h, x : x + box_w] = patch_rgb
            generated_local = fit_roi_to_box(
                geometry_mask,
                box_w,
                box_h,
                mode="keep_aspect_crop",
            )
            generated_mask = np.zeros((height, width), dtype=np.uint8)
            generated_mask[y : y + box_h, x : x + box_w] = binary_dilate(
                generated_local,
                args.generated_mask_dilate,
            )
            original_mask = cv2.imread(
                str(original_mask_paths[index]),
                cv2.IMREAD_GRAYSCALE,
            )
            if original_mask is None:
                raise FileNotFoundError(original_mask_paths[index])
            original_mask = cv2.resize(
                original_mask,
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
            original_mask = binary_dilate(
                original_mask.astype(np.float32) / 255.0,
                args.original_mask_dilate,
            )
            bbox_gate = np.zeros_like(generated_mask)
            bbox_gate[y : y + box_h, x : x + box_w] = 1
            union_mask = (
                np.maximum(generated_mask, original_mask) * bbox_gate
            )
            patch_canvas_bgr = cv2.cvtColor(
                patch_canvas_rgb,
                cv2.COLOR_RGB2BGR,
            )
            patch_canvas_bgr, color_delta = match_patch_lab(
                patch_canvas_bgr,
                source_bgr,
                union_mask,
                color_delta,
            )
            alpha = outer_feather_alpha(
                union_mask,
                args.outer_feather,
            )[..., None]
            direct_bgr = np.uint8(
                np.clip(
                    patch_canvas_bgr.astype(np.float32) * alpha
                    + source_bgr.astype(np.float32) * (1.0 - alpha),
                    0,
                    255,
                )
                + 0.5
            )
            if gfpgan is None:
                final_bgr = direct_bgr
            else:
                restored_bgr = restore_frame_gfpgan(direct_bgr, gfpgan)
                restore_alpha = outer_feather_alpha(
                    generated_mask,
                    max(1, args.outer_feather),
                )[..., None]
                final_bgr = np.uint8(
                    np.clip(
                        restored_bgr.astype(np.float32) * restore_alpha
                        + direct_bgr.astype(np.float32)
                        * (1.0 - restore_alpha),
                        0,
                        255,
                    )
                    + 0.5
                )

        overlay = source_rgb.copy()
        overlay_gate = alpha[..., 0] > 0.05
        overlay[overlay_gate] = (
            0.45 * overlay[overlay_gate]
            + 0.55 * np.asarray([255, 70, 40], dtype=np.float32)
        ).astype(np.uint8)
        roi_frames.append(roi_rgb)
        source_frames.append(source_rgb)
        direct_frames.append(cv2.cvtColor(direct_bgr, cv2.COLOR_BGR2RGB))
        final_frames.append(cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB))
        union_visuals.append(overlay)
        generated_mask_visuals.append(
            np.repeat((generated_mask * 255)[..., None], 3, axis=2)
        )
        original_mask_visuals.append(
            np.repeat(
                np.uint8(np.clip(alpha[..., 0], 0.0, 1.0) * 255.0 + 0.5)[
                    ..., None
                ],
                3,
                axis=2,
            )
        )
        union_core_visuals.append(
            np.repeat((union_mask * 255)[..., None], 3, axis=2)
        )
        feather_alpha_visuals.append(
            np.repeat(
                np.uint8(np.clip(alpha[..., 0], 0.0, 1.0) * 255.0 + 0.5)[
                    ..., None
                ],
                3,
                axis=2,
            )
        )

    return {
        "roi": roi_frames,
        "source": source_frames,
        "direct": direct_frames,
        "final": final_frames,
        "union_mask": union_visuals,
        "generated_mask": generated_mask_visuals,
        "original_mask": original_mask_visuals,
        "union_core": union_core_visuals,
        "feather_alpha": feather_alpha_visuals,
    }


def probe_video(path: Path) -> dict[str, object]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            (
                "stream=codec_name,codec_type,width,height,pix_fmt,"
                "sample_rate,channels,nb_read_frames"
            ),
            "-show_entries",
            "format=duration,size",
            "-of",
            "json",
            str(path),
        ],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(completed.stdout)


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    inputs_dir = out_dir / "inputs"
    render_dir = out_dir / "rgb_generator"
    outputs_dir = out_dir / "outputs"
    for directory in (inputs_dir, render_dir, outputs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    required = [
        args.driver_video,
        args.driver_audio_features,
        args.audio_geometry_checkpoint,
        args.rgb_generator_checkpoint,
        args.original_mouth_mask_dir,
    ]
    if not args.skip_gfpgan:
        required.append(args.gfpgan_checkpoint_root / "GFPGANv1.3.pth")
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    face_root = args.animation_root.resolve() / "masked_landmark_out"
    original_paths = indexed_files(
        face_root / args.source_clip / "original",
        ".jpg",
    )
    masked_paths = indexed_files(
        face_root / args.source_clip / "masked",
        ".jpg",
    )
    original_mask_paths = sorted(args.original_mouth_mask_dir.glob("*.png"))
    frame_count = min(
        len(original_paths),
        len(masked_paths),
        len(original_mask_paths),
    )
    if args.max_frames > 0:
        frame_count = min(frame_count, int(args.max_frames))
    original_paths = original_paths[:frame_count]
    masked_paths = masked_paths[:frame_count]
    original_mask_paths = original_mask_paths[:frame_count]
    frame_ids = [frame_index(path) for path in original_paths]
    if frame_count <= 0:
        raise RuntimeError("No animation source frames are available")

    features = load_wav2vec_features(args.driver_audio_features)
    driver_frame_count = int((len(features) - 1) / 2.0) + 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predicted_full_raw, audio_summary = predict_audio_geometry(
        args.audio_geometry_checkpoint,
        features,
        driver_frame_count,
        args.geometry_batch_size,
        device,
    )
    predicted_full = bidirectional_smooth(
        predicted_full_raw,
        args.geometry_smoothing,
    )
    driver_stop = args.driver_frame_start + frame_count
    if driver_stop > len(predicted_full):
        raise ValueError(
            f"Driver window ends at {driver_stop}, but prediction has "
            f"{len(predicted_full)} frames"
        )
    geometry = predicted_full[args.driver_frame_start : driver_stop].copy()
    geometry_raw = predicted_full_raw[
        args.driver_frame_start : driver_stop
    ].copy()
    native_metadata_root: Path | None = None
    alignment5: np.ndarray | None = None
    if args.use_legacy_alignment_adapter:
        pose = load_source_pose(
            args.animation_root.resolve() / "pose" / args.source_clip,
            frame_ids,
        )
        projection63, alignment5 = build_animation_projection63(
            frame_count,
            args.alignment_cx,
            args.alignment_cy,
            args.alignment_scale,
            args.alignment_angle_deg,
        )
        roi_sequence_root = args.animation_root.resolve() / "Image"
        projection_summary: dict[str, object] = {
            "type": "legacy_alignment5_equivalent_projection63",
            "alignment5": alignment5[0].tolist(),
        }
    else:
        pose, projection63, native_metadata_root = (
            load_native_animation_conditioning(
                args.native_animation_root.resolve(),
                args.source_clip,
                frame_ids,
            )
        )
        roi_sequence_root = (
            args.native_animation_root.resolve() / "Image"
        )
        projection_summary = {
            "type": "native_mediapipe3d_projection63",
            "metadata_root": str(native_metadata_root),
            "frame_conditioning": (
                "predicted frontalized geometry81 is reprojected with "
                "the source animation frame's native head rotation, "
                "depth40, and ROI affine"
            ),
        }

    geometry_path = inputs_dir / "audio_predicted_geometry81.npy"
    geometry_raw_path = inputs_dir / "audio_predicted_geometry81_raw.npy"
    pose_path = inputs_dir / "source_pose6.npy"
    projection_path = inputs_dir / "animation_projection63.npy"
    np.save(geometry_path, geometry.astype(np.float32))
    np.save(geometry_raw_path, geometry_raw.astype(np.float32))
    np.save(pose_path, pose.astype(np.float32))
    np.save(projection_path, projection63.astype(np.float32))
    if alignment5 is not None:
        np.save(inputs_dir / "animation_alignment5.npy", alignment5)

    duration = frame_count / float(args.fps)
    audio_path = inputs_dir / "driver_audio.wav"
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{args.driver_frame_start / args.fps:.8f}",
            "-t",
            f"{duration:.8f}",
            "-i",
            str(args.driver_video.resolve()),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(audio_path),
        ]
    )

    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(SRC_ROOT)
    environment["PYTHONUNBUFFERED"] = "1"
    run(
        [
            sys.executable,
            "-m",
            "pose_aware_roi_generator.infer_v8_audio_film",
            "--checkpoint",
            str(args.rgb_generator_checkpoint.resolve()),
            "--source-sequence-root",
            str(roi_sequence_root),
            "--source-video-id",
            args.source_clip,
            "--source-frame-start",
            str(frame_ids[0]),
            "--source-frame-end",
            str(frame_ids[-1]),
            "--reference-sequence-root",
            str(roi_sequence_root),
            "--reference-video-id",
            args.source_clip,
            "--reference-seed",
            str(args.reference_seed),
            "--reference-count",
            "5",
            "--geometry-sequence",
            str(geometry_path),
            "--pose-sequence",
            str(pose_path),
            "--mouth-projection-sequence",
            str(projection_path),
            "--mouth-projection-frame-start",
            "0",
            "--audio-features",
            str(args.driver_audio_features.resolve()),
            "--target-frame-start",
            str(args.driver_frame_start),
            "--wav-path",
            str(audio_path),
            "--out-dir",
            str(render_dir),
            "--fps",
            str(args.fps),
            "--batch-size",
            str(args.rgb_batch_size),
            "--save-diagnostics",
        ],
        env=environment,
    )

    frames = direct_composite(
        args,
        original_paths,
        masked_paths,
        original_mask_paths,
        render_dir,
        frame_ids,
        native_metadata_root,
    )
    video_paths: dict[str, str] = {}
    for key in ("roi", "source", "direct", "final", "union_mask"):
        silent = outputs_dir / f"{key}_silent_h264.mp4"
        audio_video = outputs_dir / f"{key}_with_audio_h264.mp4"
        write_video(silent, frames[key], args.fps)
        mux_audio(silent, audio_path, audio_video)
        video_paths[key] = str(audio_video)

    panel_size = 320
    review_frames = [
        np.concatenate(
            [
                label_panel(frames["source"][index], "ORIGINAL ANIMATION", panel_size),
                label_panel(frames["roi"][index], "NEW HDTF V8 RGB ROI", panel_size),
                label_panel(frames["direct"][index], "DIRECT SEMANTIC COMPOSITE", panel_size),
                label_panel(frames["final"][index], "GFPGAN MOUTH-ONLY FINAL", panel_size),
            ],
            axis=1,
        )
        for index in range(frame_count)
    ]
    review_silent = outputs_dir / "original_roi_direct_final_4view_silent_h264.mp4"
    review_audio = outputs_dir / "original_roi_direct_final_4view_h264.mp4"
    write_video(review_silent, review_frames, args.fps)
    mux_audio(review_silent, audio_path, review_audio)

    mask_titles = (
        (
            "GENERATED GEOMETRY MASK",
            "LEARNED REPLACE ALPHA",
            "ALPHA > 0.35 CORE",
            "NATIVE SOFT ALPHA",
        )
        if args.composite_mode == "learned_alpha_native"
        else (
            "GENERATED GEOMETRY MASK",
            "BINARY-UNION ALPHA",
            "OPAQUE UNION CORE",
            "2PX OUTER FEATHER ALPHA",
        )
    )
    mask_review_frames = [
        np.concatenate(
            [
                np.concatenate(
                    [
                        label_panel(
                            frames["generated_mask"][index],
                            mask_titles[0],
                            panel_size,
                        ),
                        label_panel(
                            frames["original_mask"][index],
                            mask_titles[1],
                            panel_size,
                        ),
                        label_panel(
                            frames["union_core"][index],
                            mask_titles[2],
                            panel_size,
                        ),
                    ],
                    axis=1,
                ),
                np.concatenate(
                    [
                        label_panel(
                            frames["feather_alpha"][index],
                            mask_titles[3],
                            panel_size,
                        ),
                        label_panel(
                            frames["direct"][index],
                            "DIRECT BLEND",
                            panel_size,
                        ),
                        label_panel(
                            frames["final"][index],
                            "GFPGAN MOUTH FINAL",
                            panel_size,
                        ),
                    ],
                    axis=1,
                ),
            ],
            axis=0,
        )
        for index in range(frame_count)
    ]
    mask_review_silent = (
        outputs_dir / "blending_mask_pipeline_3x2_silent_h264.mp4"
    )
    mask_review_audio = (
        outputs_dir / "blending_mask_pipeline_3x2_h264.mp4"
    )
    write_video(mask_review_silent, mask_review_frames, args.fps)
    mux_audio(mask_review_silent, audio_path, mask_review_audio)

    driver_frames = read_driver_frames(
        args.driver_video,
        args.driver_frame_start,
        frame_count,
    )
    qa_size = 384
    qa_frames = [
        np.concatenate(
            [
                np.concatenate(
                    [
                        label_panel(frames["source"][index], "ANIMATION SOURCE", qa_size),
                        label_panel(driver_frames[index], "HUMAN AUDIO DRIVER", qa_size),
                    ],
                    axis=1,
                ),
                np.concatenate(
                    [
                        label_panel(frames["direct"][index], "DIRECT HDTF V8 COMPOSITE", qa_size),
                        label_panel(frames["final"][index], "MOUTH-RESTORED FINAL", qa_size),
                    ],
                    axis=1,
                ),
            ],
            axis=0,
        )
        for index in range(frame_count)
    ]
    qa_silent = outputs_dir / "source_driver_direct_final_2x2_silent_h264.mp4"
    qa_audio = outputs_dir / "source_driver_direct_final_2x2_h264.mp4"
    write_video(qa_silent, qa_frames, args.fps)
    mux_audio(qa_silent, audio_path, qa_audio)

    preview_indices = {0, frame_count // 2, frame_count - 1}
    for index in preview_indices:
        cv2.imwrite(
            str(outputs_dir / f"preview_4view_f{index:04d}.jpg"),
            cv2.cvtColor(review_frames[index], cv2.COLOR_RGB2BGR),
        )

    rgb_meta = checkpoint_metadata(args.rgb_generator_checkpoint)
    audio_meta = checkpoint_metadata(args.audio_geometry_checkpoint)
    summary = {
        "stage": "animation_cross_audio_direct_hdtf_v8",
        "source_clip": args.source_clip,
        "driver_clip": args.driver_clip,
        "driver_frame_start": args.driver_frame_start,
        "frames": frame_count,
        "fps": args.fps,
        "duration_seconds": duration,
        "audio_geometry": {
            **audio_meta,
            "runtime": audio_summary,
            "predicted_in_current_run": True,
            "cached_geometry_reused": False,
        },
        "rgb_generator": {
            **rgb_meta,
            "face_ai_blender_used": False,
            "reference_count": 5,
        },
        "driver_gt_used_for_generation": False,
        "projection_adapter": projection_summary,
        "composite": {
            "mode": args.composite_mode,
            "method": (
                "native mouth box with V8 learned replace_alpha, "
                "HDTF boundary Lab matching, and soft-alpha composite"
                if args.composite_mode == "learned_alpha_native"
                else "opaque original/generated mouth union with outer feather"
            ),
            "generated_mask": "V8 geometry_lip_mask",
            "original_mask": (
                None
                if args.composite_mode == "learned_alpha_native"
                else str(args.original_mouth_mask_dir.resolve())
            ),
            "outer_feather_px": (
                None
                if args.composite_mode == "learned_alpha_native"
                else args.outer_feather
            ),
            "gfpgan_scope": (
                "replace_alpha > 0.35, 3x3 dilation, 5x5 Gaussian"
                if args.composite_mode == "learned_alpha_native"
                else "generated mouth mask only"
            ),
        },
        "outputs": {
            **video_paths,
            "review_4view": str(review_audio),
            "review_2x2": str(qa_audio),
            "blending_mask_3x2": str(mask_review_audio),
        },
        "video_probes": {
            "final": probe_video(Path(video_paths["final"])),
            "review_4view": probe_video(review_audio),
            "review_2x2": probe_video(qa_audio),
            "blending_mask_3x2": probe_video(mask_review_audio),
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
