from __future__ import annotations

import argparse
import json
import math
import os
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

from hdtf_pipeline.frontal2d import (  # noqa: E402
    CanonicalFacePoseEstimator,
    compose_original_to_roi_affine,
    frontalize_lips_to_2d,
    project_frontal2d_to_roi_numpy,
)
from hdtf_pipeline.prepare import (  # noqa: E402
    FaceMeshDetector,
    LEGACY_LEFT_CORNER,
    LEGACY_RIGHT_CORNER,
    MEDIAPIPE_LIP_IDXS_40,
    _estimate_pose6,
)
from lipsync_postprocess.restoration import (  # noqa: E402
    build_gfpgan,
    restore_frame_gfpgan,
)
from pose_aware_roi_generator.audio_conditioning import (  # noqa: E402
    load_wav2vec_features,
)
from run_animation_cross_audio_direct_v8 import (  # noqa: E402
    checkpoint_metadata,
    match_patch_lab_alpha,
    probe_video,
)
from run_hdtf_cross_audio_full_pipeline import (  # noqa: E402
    RawVideoWriter,
    bidirectional_smooth,
    geometry_panel,
    predict_audio_geometry,
)


IDENTITY_AFFINE = np.asarray(
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    dtype=np.float32,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Animate one static portrait with real-human wav2vec audio, "
            "frontalized geometry81, native projection63, and the HDTF V8 "
            "ROI generator."
        )
    )
    parser.add_argument("--source-image", type=Path, required=True)
    parser.add_argument(
        "--driver-video",
        type=Path,
        default=Path(
            r"D:\LipSyncAnim_HDTF\clips_cfr25\DebbieDingell0_0.mp4"
        ),
    )
    parser.add_argument(
        "--driver-audio-features",
        type=Path,
        default=Path(
            r"C:\LipSyncAnim_HDTF_ProbeData\processed\features_layer6"
            r"\DebbieDingell0_16khz\DebbieDingell0_0_c.npy"
        ),
    )
    parser.add_argument("--driver-frame-start", type=int, default=3900)
    parser.add_argument("--duration-seconds", type=float, default=30.0)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument(
        "--face-landmarker-model",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "checkpoints"
        / "mediapipe"
        / "face_landmarker.task",
    )
    parser.add_argument(
        "--permutation",
        type=Path,
        default=Path(
            r"D:\LipSyncAnim_HDTF\metadata"
            r"\mediapipe_to_legacy40_permutation.npy"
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
        / "static_portrait_real_human_long",
    )
    parser.add_argument("--roi-size", type=int, default=192)
    parser.add_argument("--mouth-width-scale", type=float, default=1.5)
    parser.add_argument("--mouth-height-scale", type=float, default=1.5)
    parser.add_argument("--minimum-mouth-ratio", type=float, default=64 / 512)
    parser.add_argument("--geometry-smoothing", type=float, default=0.72)
    parser.add_argument("--geometry-batch-size", type=int, default=512)
    parser.add_argument("--rgb-batch-size", type=int, default=8)
    parser.add_argument("--crf", type=int, default=18)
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
            f"Command failed ({completed.returncode}): "
            + " ".join(command)
        )


def mouth_rectangle(
    lip_points: np.ndarray,
    image_width: int,
    image_height: int,
    width_scale: float,
    height_scale: float,
    minimum_ratio: float,
) -> tuple[int, int, int, int]:
    minimum = lip_points.min(axis=0)
    maximum = lip_points.max(axis=0)
    center = 0.5 * (minimum + maximum)
    lip_width = float(maximum[0] - minimum[0])
    lip_height = float(maximum[1] - minimum[1])
    minimum_size = max(
        8,
        int(round(min(image_width, image_height) * minimum_ratio)),
    )
    crop_width = min(
        int(math.ceil(max(lip_width * width_scale, minimum_size))),
        image_width,
    )
    crop_height = min(
        int(math.ceil(max(lip_height * height_scale, minimum_size))),
        image_height,
    )
    x = int(round(float(center[0]) - crop_width / 2))
    y = int(round(float(center[1]) - crop_height / 2))
    x = min(max(x, 0), image_width - crop_width)
    y = min(max(y, 0), image_height - crop_height)
    return x, y, crop_width, crop_height


def static_conditioning(
    args: argparse.Namespace,
    source_bgr: np.ndarray,
    inputs_dir: Path,
    frame_count: int,
) -> dict[str, object]:
    permutation = np.load(args.permutation).astype(np.int32)
    if permutation.shape != (40,):
        raise ValueError(
            f"Expected a 40-point permutation, got {permutation.shape}"
        )
    with FaceMeshDetector(args.face_landmarker_model) as detector:
        points = detector.detect(source_bgr)
    if points is None:
        raise RuntimeError(
            "MediaPipe could not detect the static portrait. "
            "Use a less cropped or more frontal source image."
        )

    height, width = source_bgr.shape[:2]
    rotation = CanonicalFacePoseEstimator(
        args.face_landmarker_model
    ).estimate(points)
    media_lips = points[list(MEDIAPIPE_LIP_IDXS_40), :3]
    lips = media_lips[permutation]
    box = mouth_rectangle(
        lips[:, :2],
        width,
        height,
        args.mouth_width_scale,
        args.mouth_height_scale,
        args.minimum_mouth_ratio,
    )
    x, y, box_width, box_height = box
    source_roi = cv2.resize(
        source_bgr[y : y + box_height, x : x + box_width],
        (args.roi_size, args.roi_size),
        interpolation=cv2.INTER_LANCZOS4,
    )
    source_roi_path = inputs_dir / "source_mouth_roi.jpg"
    if not cv2.imwrite(
        str(source_roi_path),
        source_roi,
        [cv2.IMWRITE_JPEG_QUALITY, 98],
    ):
        raise RuntimeError(f"Could not write {source_roi_path}")

    original_to_roi = compose_original_to_roi_affine(
        IDENTITY_AFFINE,
        box,
        args.roi_size,
    )
    canonical, projection = frontalize_lips_to_2d(
        lips,
        rotation,
        original_to_roi,
        LEGACY_LEFT_CORNER,
        LEGACY_RIGHT_CORNER,
    )
    direct = lips[:, :2].copy()
    direct[:, 0] = (direct[:, 0] - x) * args.roi_size / box_width
    direct[:, 1] = (direct[:, 1] - y) * args.roi_size / box_height
    replay = project_frontal2d_to_roi_numpy(canonical, projection)
    reprojection_rmse = float(
        np.sqrt(np.mean((replay - direct) ** 2))
    )
    pose = _estimate_pose6(points, (height, width))

    pose_sequence = np.repeat(pose[None], frame_count, axis=0)
    projection_sequence = np.repeat(
        projection[None],
        frame_count,
        axis=0,
    )
    pose_path = inputs_dir / "static_pose6.npy"
    projection_path = inputs_dir / "static_projection63.npy"
    np.save(pose_path, pose_sequence.astype(np.float32))
    np.save(projection_path, projection_sequence.astype(np.float32))

    detection = source_bgr.copy()
    cv2.rectangle(
        detection,
        (x, y),
        (x + box_width - 1, y + box_height - 1),
        (0, 255, 255),
        2,
    )
    for point in lips[:, :2]:
        cv2.circle(
            detection,
            tuple(np.rint(point).astype(int)),
            2,
            (0, 255, 0),
            -1,
            cv2.LINE_AA,
        )
    detection_path = inputs_dir / "source_detection.jpg"
    cv2.imwrite(str(detection_path), detection)
    return {
        "box": box,
        "source_roi": source_roi,
        "source_roi_path": source_roi_path,
        "pose_path": pose_path,
        "projection_path": projection_path,
        "projection": projection,
        "pose": pose,
        "canonical": canonical,
        "direct": direct,
        "replay": replay,
        "reprojection_rmse_px": reprojection_rmse,
        "detection_path": detection_path,
    }


def contain_panel(
    frame: np.ndarray,
    width: int,
    height: int,
    label: str | None = None,
) -> np.ndarray:
    source_height, source_width = frame.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LANCZOS4,
    )
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - resized_width) // 2
    y = (height - resized_height) // 2
    panel[y : y + resized_height, x : x + resized_width] = resized
    if label:
        cv2.rectangle(panel, (0, 0), (width, 34), (12, 12, 12), -1)
        cv2.putText(
            panel,
            label,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    return panel


def mask_panel(mask: np.ndarray, size: int, label: str) -> np.ndarray:
    gray = np.uint8(np.clip(mask, 0.0, 1.0) * 255.0 + 0.5)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return contain_panel(rgb, size, size, label)


def projected_contour_panel(
    source_roi: np.ndarray,
    geometry81: np.ndarray,
    projection63: np.ndarray,
    size: int,
) -> np.ndarray:
    panel = source_roi.copy()
    projected = project_frontal2d_to_roi_numpy(
        geometry81[:80].reshape(40, 2),
        projection63,
    )
    for x, y in projected:
        cv2.circle(
            panel,
            (int(round(float(x))), int(round(float(y)))),
            2,
            (0, 255, 255),
            -1,
            cv2.LINE_AA,
        )
    return contain_panel(panel, size, size, "PROJECTED GEOMETRY")


def main() -> None:
    args = parse_args()
    args.out_dir = args.out_dir.resolve()
    inputs_dir = args.out_dir / "inputs"
    render_dir = args.out_dir / "rgb_generator"
    outputs_dir = args.out_dir / "outputs"
    for directory in (inputs_dir, render_dir, outputs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    required = [
        args.source_image,
        args.driver_video,
        args.driver_audio_features,
        args.face_landmarker_model,
        args.permutation,
        args.audio_geometry_checkpoint,
        args.rgb_generator_checkpoint,
    ]
    if not args.skip_gfpgan:
        required.append(args.gfpgan_checkpoint_root / "GFPGANv1.3.pth")
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    source_bgr = cv2.imread(str(args.source_image), cv2.IMREAD_COLOR)
    if source_bgr is None:
        raise FileNotFoundError(args.source_image)
    height, width = source_bgr.shape[:2]
    frame_count = int(round(args.duration_seconds * args.fps))
    if frame_count <= 0:
        raise ValueError("duration-seconds must produce at least one frame")

    conditioning = static_conditioning(
        args,
        source_bgr,
        inputs_dir,
        frame_count,
    )
    features = load_wav2vec_features(args.driver_audio_features)
    driver_frame_count = int((len(features) - 1) / 2.0) + 1
    driver_stop = args.driver_frame_start + frame_count
    if driver_stop > driver_frame_count:
        raise ValueError(
            f"Driver window {args.driver_frame_start}:{driver_stop} exceeds "
            f"{driver_frame_count} available frames"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predicted_raw, audio_runtime = predict_audio_geometry(
        args.audio_geometry_checkpoint,
        features,
        driver_frame_count,
        args.geometry_batch_size,
        device,
    )
    predicted = bidirectional_smooth(
        predicted_raw,
        args.geometry_smoothing,
    )[args.driver_frame_start : driver_stop]
    geometry_path = inputs_dir / "audio_predicted_geometry81.npy"
    np.save(geometry_path, predicted.astype(np.float32))

    audio_path = inputs_dir / "real_human_driver_audio.wav"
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
            f"{frame_count / args.fps:.8f}",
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
    inference_command = [
        sys.executable,
        "-m",
        "pose_aware_roi_generator.infer_v8_audio_film",
        "--checkpoint",
        str(args.rgb_generator_checkpoint.resolve()),
        "--source-roi",
        str(conditioning["source_roi_path"]),
    ]
    for _ in range(5):
        inference_command.extend(
            ["--reference-roi", str(conditioning["source_roi_path"])]
        )
    inference_command.extend(
        [
            "--reference-count",
            "5",
            "--geometry-sequence",
            str(geometry_path),
            "--pose-sequence",
            str(conditioning["pose_path"]),
            "--mouth-projection-sequence",
            str(conditioning["projection_path"]),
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
        ]
    )
    run(inference_command, env=environment)

    generated = np.load(render_dir / "pred_roi_rgb.npy", mmap_mode="r")
    replace_alpha = np.load(
        render_dir / "replace_alpha.npy",
        mmap_mode="r",
    )
    geometry_masks = np.load(
        render_dir / "geometry_lip_mask.npy",
        mmap_mode="r",
    )
    if len(generated) != frame_count:
        raise RuntimeError(
            f"V8 produced {len(generated)} frames, expected {frame_count}"
        )

    final_path = outputs_dir / "static_portrait_final_h264_aac.mp4"
    review_path = (
        outputs_dir
        / "static_source_generated_human_driver_3view_h264_aac.mp4"
    )
    detail_path = (
        outputs_dir
        / "geometry_projection_alpha_pipeline_3x2_h264_aac.mp4"
    )
    final_writer = RawVideoWriter(
        final_path,
        width,
        height,
        args.fps,
        args.crf,
        audio_path,
    )
    review_writer = RawVideoWriter(
        review_path,
        width * 3,
        height,
        args.fps,
        args.crf,
        audio_path,
    )
    detail_size = 320
    detail_writer = RawVideoWriter(
        detail_path,
        detail_size * 3,
        detail_size * 2,
        args.fps,
        args.crf,
        audio_path,
    )

    driver_capture = cv2.VideoCapture(str(args.driver_video))
    if not driver_capture.isOpened():
        raise RuntimeError(f"Could not open {args.driver_video}")
    driver_capture.set(cv2.CAP_PROP_POS_FRAMES, args.driver_frame_start)
    gfpgan = (
        None
        if args.skip_gfpgan
        else build_gfpgan(args.gfpgan_checkpoint_root)
    )
    x, y, box_width, box_height = conditioning["box"]
    color_delta: np.ndarray | None = None
    preview_indices = {0, frame_count // 2, frame_count - 1}
    try:
        for index in tqdm(range(frame_count), desc="static_composite"):
            ok, driver_bgr = driver_capture.read()
            if not ok:
                raise RuntimeError(
                    f"Driver decode stopped at frame {index}"
                )
            generated_bgr = cv2.cvtColor(
                np.uint8(
                    np.clip(generated[index], 0.0, 1.0) * 255.0 + 0.5
                ),
                cv2.COLOR_RGB2BGR,
            )
            alpha_roi = np.asarray(
                replace_alpha[index, ..., 0],
                dtype=np.float32,
            )
            original_roi = cv2.resize(
                source_bgr[y : y + box_height, x : x + box_width],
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
                (box_width, box_height),
                interpolation=cv2.INTER_LANCZOS4,
            )
            alpha_fit = cv2.resize(
                alpha_roi,
                (box_width, box_height),
                interpolation=cv2.INTER_LINEAR,
            )
            alpha_fit = np.clip(alpha_fit, 0.0, 1.0)
            direct_bgr = source_bgr.copy()
            direct_region = (
                generated_fit.astype(np.float32) * alpha_fit[..., None]
                + source_bgr[
                    y : y + box_height,
                    x : x + box_width,
                ].astype(np.float32)
                * (1.0 - alpha_fit[..., None])
            )
            direct_bgr[
                y : y + box_height,
                x : x + box_width,
            ] = np.uint8(np.clip(direct_region, 0, 255) + 0.5)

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
                    y : y + box_height,
                    x : x + box_width,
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

            final_writer.write(final_bgr)
            review = np.concatenate(
                [
                    contain_panel(
                        source_bgr,
                        width,
                        height,
                        "STATIC ANIMATION SOURCE",
                    ),
                    contain_panel(
                        final_bgr,
                        width,
                        height,
                        "GENERATED",
                    ),
                    contain_panel(
                        driver_bgr,
                        width,
                        height,
                        "REAL-HUMAN AUDIO DRIVER",
                    ),
                ],
                axis=1,
            )
            review_writer.write(review)

            geometry_view = geometry_panel(
                predicted[index],
                None,
                detail_size,
                index,
            )
            projection_view = projected_contour_panel(
                conditioning["source_roi"],
                predicted[index],
                conditioning["projection"],
                detail_size,
            )
            alpha_view = mask_panel(
                alpha_roi,
                detail_size,
                "LEARNED REPLACE ALPHA",
            )
            raw_roi_view = contain_panel(
                generated_bgr,
                detail_size,
                detail_size,
                "V8 GENERATED ROI",
            )
            direct_view = contain_panel(
                direct_bgr,
                detail_size,
                detail_size,
                "DIRECT SOFT COMPOSITE",
            )
            final_view = contain_panel(
                final_bgr,
                detail_size,
                detail_size,
                "GFPGAN CORE FINAL",
            )
            detail = np.concatenate(
                [
                    np.concatenate(
                        [geometry_view, projection_view, alpha_view],
                        axis=1,
                    ),
                    np.concatenate(
                        [raw_roi_view, direct_view, final_view],
                        axis=1,
                    ),
                ],
                axis=0,
            )
            detail_writer.write(detail)

            if index in preview_indices:
                cv2.imwrite(
                    str(outputs_dir / f"preview_3view_f{index:04d}.jpg"),
                    review,
                )
                cv2.imwrite(
                    str(
                        outputs_dir
                        / f"preview_pipeline_f{index:04d}.jpg"
                    ),
                    detail,
                )
    finally:
        driver_capture.release()
        final_writer.close()
        review_writer.close()
        detail_writer.close()

    summary = {
        "stage": "static_portrait_cross_audio_hdtf_v8",
        "source_image": str(args.source_image.resolve()),
        "driver_video": str(args.driver_video.resolve()),
        "driver_frame_start": args.driver_frame_start,
        "frames": frame_count,
        "fps": args.fps,
        "duration_seconds": frame_count / args.fps,
        "static_native_conditioning": {
            "mouth_box_xywh": list(conditioning["box"]),
            "pose6": conditioning["pose"].tolist(),
            "projection63_reprojection_rmse_px": conditioning[
                "reprojection_rmse_px"
            ],
            "reference_count": 5,
            "references_are_repeated_static_roi": True,
        },
        "audio_geometry": {
            **checkpoint_metadata(args.audio_geometry_checkpoint),
            "runtime": audio_runtime,
        },
        "rgb_generator": checkpoint_metadata(
            args.rgb_generator_checkpoint
        ),
        "composite": {
            "method": (
                "native mouth box + learned replace_alpha + boundary Lab "
                "matching + GFPGAN alpha-core restoration"
            ),
            "gfpgan_enabled": not args.skip_gfpgan,
        },
        "outputs": {
            "final": str(final_path),
            "source_generated_driver_3view": str(review_path),
            "geometry_projection_alpha_3x2": str(detail_path),
            "source_detection": str(conditioning["detection_path"]),
        },
        "video_probes": {
            "final": probe_video(final_path),
            "review": probe_video(review_path),
            "detail": probe_video(detail_path),
        },
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
