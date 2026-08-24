from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "0325" / "scripts"
for root in (SRC_ROOT, SCRIPTS_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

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
    _face_affine,
    _stable_face_square,
    _transform_points,
    _warp_face,
)
from lower_face_generator.geometry import (  # noqa: E402
    FLESH_INDICES,
    JAW_INDICES,
    LIP_INDICES,
    LOWER_FACE_INDICES,
    anchor_upper_boundary_curve,
    upper_boundary_anchor_parameters,
)
from lower_face_generator.preprocess import (  # noqa: E402
    build_crop_masks,
    fit_stable_lower_face_crop,
    transform_points,
    warp_lower_face,
)
from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceTextureV5,
    LowerFaceTextureV5Config,
    build_mask_contract_v5,
    validate_mask_contract_v5,
)
from lower_face_generator_v2.articulation_rig import (  # noqa: E402
    SourceRelativeJawRigConfig,
    drive_lower_face_from_lips,
    source_guided_detail_transfer,
)
from pose_aware_roi_generator.audio_conditioning import load_wav2vec_features  # noqa: E402
from run_hdtf_cross_audio_full_pipeline import (  # noqa: E402
    bidirectional_smooth,
    predict_audio_geometry,
)


MODEL_KEYS = (
    "source_rgb",
    "source_masked",
    "references_skin_rgb",
    "target_points_px",
    "reference_points_px",
    "geometry81",
    "source_lip_support_mask",
    "target_lip_support_mask",
    "direct_rgb_ownership_mask",
    "safe_reference_skin_mask",
    "mouth_skin_transition_mask",
    "edit_union_mask",
    "alpha_target_mask",
    "nose_exclusion_mask",
)
LOWER_LOOKUP = {landmark: index for index, landmark in enumerate(LOWER_FACE_INDICES)}
JAW_POSITIONS = np.asarray([LOWER_LOOKUP[index] for index in JAW_INDICES], dtype=np.int32)
FLESH_POSITIONS = np.asarray(
    [LOWER_LOOKUP[index] for index in FLESH_INDICES], dtype=np.int32
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-drive a static portrait through the V5 lower-face renderer."
    )
    parser.add_argument("--source-image", type=Path, required=True)
    parser.add_argument("--audio-features", type=Path, required=True)
    parser.add_argument("--audio-wav", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--audio-geometry-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "0325/runs/hdtf_audio_geometry_frontal2d_v2/checkpoint_best.pth",
    )
    parser.add_argument(
        "--face-landmarker-model",
        type=Path,
        default=PROJECT_ROOT / "0325/checkpoints/mediapipe/face_landmarker.task",
    )
    parser.add_argument(
        "--permutation",
        type=Path,
        default=Path(
            r"D:\LipSyncAnim_HDTF\metadata\mediapipe_to_legacy40_permutation.npy"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--face-crop-ratio", type=float, default=1.20)
    parser.add_argument("--mouth-roi-size", type=int, default=192)
    parser.add_argument("--mouth-width-scale", type=float, default=1.5)
    parser.add_argument("--mouth-height-scale", type=float, default=1.5)
    parser.add_argument("--geometry-smoothing", type=float, default=0.72)
    parser.add_argument("--geometry-batch-size", type=int, default=256)
    parser.add_argument("--render-batch-size", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--jaw-motion",
        choices=("static", "geometry-rig"),
        default="geometry-rig",
    )
    parser.add_argument("--jaw-scale", type=float, default=1.0)
    parser.add_argument("--flesh-scale", type=float, default=1.0)
    parser.add_argument("--jaw-smoothing", type=float, default=0.45)
    parser.add_argument(
        "--detail-mode", choices=("none", "source-guided"), default="source-guided"
    )
    parser.add_argument("--skin-detail-strength", type=float, default=0.65)
    parser.add_argument("--transition-detail-strength", type=float, default=0.30)
    parser.add_argument("--mouth-detail-strength", type=float, default=0.28)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--crf", type=int, default=18)
    return parser.parse_args()


def mouth_rectangle(
    lip_points: np.ndarray,
    width: int,
    height: int,
    width_scale: float,
    height_scale: float,
) -> tuple[int, int, int, int]:
    minimum = lip_points.min(axis=0)
    maximum = lip_points.max(axis=0)
    center = 0.5 * (minimum + maximum)
    lip_width = max(float(maximum[0] - minimum[0]), 8.0)
    lip_height = max(float(maximum[1] - minimum[1]), 8.0)
    box_width = min(width, max(32, int(np.ceil(lip_width * width_scale))))
    box_height = min(height, max(32, int(np.ceil(lip_height * height_scale))))
    x = int(round(float(center[0]) - box_width / 2))
    y = int(round(float(center[1]) - box_height / 2))
    x = min(max(x, 0), width - box_width)
    y = min(max(y, 0), height - box_height)
    return x, y, box_width, box_height


def compose_affines(second: np.ndarray, first: np.ndarray) -> np.ndarray:
    a = np.eye(3, dtype=np.float64)
    b = np.eye(3, dtype=np.float64)
    a[:2] = np.asarray(first, dtype=np.float64)
    b[:2] = np.asarray(second, dtype=np.float64)
    return (b @ a)[:2].astype(np.float32)


def tensor_rgb(image_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255.0)


def bgr(tensor: torch.Tensor) -> np.ndarray:
    value = tensor.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(value * 255.0 + 0.5), cv2.COLOR_RGB2BGR)


def composite_crop(
    generated_crop: np.ndarray,
    alpha_crop: np.ndarray,
    source_bgr: np.ndarray,
    original_to_crop: np.ndarray,
) -> np.ndarray:
    image_height, image_width = source_bgr.shape[:2]
    warped = cv2.warpAffine(
        generated_crop,
        original_to_crop,
        (image_width, image_height),
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    alpha = cv2.warpAffine(
        alpha_crop,
        original_to_crop,
        (image_width, image_height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    return np.uint8(
        np.clip(
            warped.astype(np.float32) * alpha
            + source_bgr.astype(np.float32) * (1.0 - alpha),
            0,
            255,
        )
        + 0.5
    )


def motion_distribution(
    sequence: np.ndarray, source: np.ndarray, positions: np.ndarray
) -> dict[str, float]:
    displacement = np.linalg.norm(
        sequence[:, positions] - source[None, positions], axis=2
    )
    return {
        "mean_px": float(displacement.mean()),
        "p95_px": float(np.quantile(displacement, 0.95)),
        "max_px": float(displacement.max()),
    }


def label(image: np.ndarray, text: str) -> np.ndarray:
    output = image.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 28), (8, 8, 8), -1)
    cv2.putText(
        output,
        text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return output


def mux(video: Path, audio: Path, output: Path, duration: float, crf: int) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-i",
            str(audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-t",
            f"{duration:.8f}",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    required = (
        args.source_image,
        args.audio_features,
        args.audio_wav,
        args.checkpoint,
        args.audio_geometry_checkpoint,
        args.face_landmarker_model,
        args.permutation,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = args.output_dir / "inputs"
    inputs_dir.mkdir(exist_ok=True)

    source_bgr = cv2.imread(str(args.source_image), cv2.IMREAD_COLOR)
    if source_bgr is None:
        raise FileNotFoundError(args.source_image)
    image_height, image_width = source_bgr.shape[:2]
    with FaceMeshDetector(args.face_landmarker_model) as detector:
        landmarks = detector.detect(source_bgr)
    if landmarks is None:
        raise RuntimeError("MediaPipe could not detect a face in the source portrait")
    rotation = CanonicalFacePoseEstimator(args.face_landmarker_model).estimate(landmarks)

    face_box = _stable_face_square(
        landmarks[None], np.asarray([True]), args.face_crop_ratio
    )
    face_bgr, original_to_face = _warp_face(source_bgr, face_box, 512)
    face_landmarks = _transform_points(landmarks, original_to_face)
    lower_crop = fit_stable_lower_face_crop(face_landmarks[None], np.asarray([True]))
    source_crop_bgr = warp_lower_face(face_bgr, lower_crop)
    original_to_crop = compose_affines(lower_crop.face_to_crop, original_to_face)
    source_points = transform_points(
        face_landmarks[np.asarray(LOWER_FACE_INDICES), :2], lower_crop.face_to_crop
    ).astype(np.float32)

    parameters = upper_boundary_anchor_parameters(face_landmarks[:, :2])
    curve = anchor_upper_boundary_curve(face_landmarks[:, :2], parameters)
    native = build_crop_masks(
        face_landmarks[:, :2],
        lower_crop,
        upper_boundary_mode="tracked_anchor_curved_v3",
        upper_overlap_px=14,
        upper_boundary_parameters=parameters,
        upper_boundary_curve_xy=curve,
    )
    source_edit = np.uint8(native["edit"] > 0)
    source_nose = np.uint8(native["nose_exclusion"] > 0)
    source_contract = build_mask_contract_v5(
        source_edit, source_nose, source_points, source_points
    )

    permutation = np.load(args.permutation).astype(np.int32)
    if permutation.shape != (40,):
        raise ValueError(f"Expected permutation [40], got {permutation.shape}")
    media_lips = landmarks[list(MEDIAPIPE_LIP_IDXS_40), :3]
    legacy_lips = media_lips[permutation]
    legacy_ids = tuple(np.asarray(MEDIAPIPE_LIP_IDXS_40)[permutation].tolist())
    legacy_lookup = {int(landmark): index for index, landmark in enumerate(legacy_ids)}
    lower_lip_order = np.asarray([legacy_lookup[int(index)] for index in LIP_INDICES])

    mouth_box = mouth_rectangle(
        legacy_lips[:, :2],
        image_width,
        image_height,
        args.mouth_width_scale,
        args.mouth_height_scale,
    )
    mouth_affine = compose_original_to_roi_affine(
        np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
        mouth_box,
        args.mouth_roi_size,
    )
    source_mouth_geometry, projection63 = frontalize_lips_to_2d(
        legacy_lips,
        rotation,
        mouth_affine,
        LEGACY_LEFT_CORNER,
        LEGACY_RIGHT_CORNER,
    )
    source_replay_roi = project_frontal2d_to_roi_numpy(
        source_mouth_geometry, projection63
    )
    x, y, box_width, box_height = mouth_box
    source_replay_original = source_replay_roi.copy()
    source_replay_original[:, 0] = x + source_replay_roi[:, 0] * box_width / args.mouth_roi_size
    source_replay_original[:, 1] = y + source_replay_roi[:, 1] * box_height / args.mouth_roi_size
    source_replay_crop = transform_points(source_replay_original, original_to_crop)
    source_lip_rmse = float(
        np.sqrt(
            np.mean(
                (
                    source_replay_crop[lower_lip_order]
                    - source_points[: len(LIP_INDICES)]
                )
                ** 2
            )
        )
    )

    features = load_wav2vec_features(args.audio_features)
    frame_count = int((len(features) - 1) / 2.0) + 1
    if args.max_frames is not None:
        frame_count = min(frame_count, max(int(args.max_frames), 1))
    predicted_raw, audio_runtime = predict_audio_geometry(
        args.audio_geometry_checkpoint,
        features,
        frame_count,
        args.geometry_batch_size,
        device,
    )
    predicted = bidirectional_smooth(predicted_raw, args.geometry_smoothing)
    np.save(inputs_dir / "audio_predicted_geometry81.npy", predicted.astype(np.float32))

    target_lips_sequence = np.empty(
        (frame_count, len(LIP_INDICES), 2), dtype=np.float32
    )
    for frame in range(frame_count):
        projected_roi = project_frontal2d_to_roi_numpy(
            predicted[frame, :80].reshape(40, 2), projection63
        )
        projected_original = projected_roi.copy()
        projected_original[:, 0] = x + projected_roi[:, 0] * box_width / args.mouth_roi_size
        projected_original[:, 1] = y + projected_roi[:, 1] * box_height / args.mouth_roi_size
        projected_crop = transform_points(projected_original, original_to_crop)
        target_lips_sequence[frame] = projected_crop[lower_lip_order]
    if args.jaw_motion == "geometry-rig":
        target_points_sequence = drive_lower_face_from_lips(
            source_points,
            target_lips_sequence,
            SourceRelativeJawRigConfig(
                jaw_scale=args.jaw_scale,
                flesh_scale=args.flesh_scale,
                temporal_smoothing=args.jaw_smoothing,
            ),
        )
    else:
        target_points_sequence = np.repeat(source_points[None], frame_count, axis=0)
        target_points_sequence[:, : len(LIP_INDICES)] = target_lips_sequence
    np.save(inputs_dir / "target_lower_face_points_px.npy", target_points_sequence)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = LowerFaceTextureV5Config(**state["config"])
    model = LowerFaceTextureV5(config)
    if state.get("architecture") != model.architecture_version:
        raise ValueError("Checkpoint is not a V5 exclusive-ownership renderer")
    model.load_state_dict(state["model"])
    model = model.to(device).eval()

    source_rgb = tensor_rgb(source_crop_bgr)
    source_lip = torch.from_numpy(source_contract["target_lip_support"])[None]
    reference_skin = source_rgb * (1.0 - source_lip)
    references = reference_skin[None].repeat(config.reference_count, 1, 1, 1)
    reference_points = torch.from_numpy(source_points).float()[None].repeat(
        config.reference_count, 1, 1
    )

    detection = source_bgr.copy()
    for point in landmarks[np.asarray(LOWER_FACE_INDICES), :2]:
        cv2.circle(detection, tuple(np.rint(point).astype(int)), 1, (40, 230, 40), -1)
    cv2.imwrite(str(inputs_dir / "source_detection.jpg"), detection)
    cv2.imwrite(str(inputs_dir / "source_lower_face_crop.jpg"), source_crop_bgr)
    mask_sheet = np.hstack(
        [
            source_crop_bgr,
            cv2.cvtColor(source_edit * 255, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(source_nose * 255, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(
                np.uint8(source_contract["alpha_target"] * 255 + 0.5),
                cv2.COLOR_GRAY2BGR,
            ),
        ]
    )
    cv2.imwrite(str(inputs_dir / "source_mask_contract.jpg"), mask_sheet)

    crop_temp = args.output_dir / "generated_crop_silent.mp4"
    raw_temp = args.output_dir / "jaw_raw_silent.mp4"
    final_temp = args.output_dir / "final_silent.mp4"
    review_temp = args.output_dir / "review_silent.mp4"
    crop_writer = cv2.VideoWriter(
        str(crop_temp), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (320, 256)
    )
    raw_writer = cv2.VideoWriter(
        str(raw_temp),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (image_width, image_height),
    )
    final_writer = cv2.VideoWriter(
        str(final_temp),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (image_width, image_height),
    )
    review_writer = cv2.VideoWriter(
        str(review_temp),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (image_width * 4, image_height),
    )
    if not all(
        writer.isOpened()
        for writer in (crop_writer, raw_writer, final_writer, review_writer)
    ):
        raise RuntimeError("Could not open one or more output video writers")

    mask_metrics = []
    try:
        for start in tqdm(range(0, frame_count, args.render_batch_size), desc="V5 static"):
            stop = min(frame_count, start + args.render_batch_size)
            records = []
            frame_masks = []
            for frame in range(start, stop):
                masks = build_mask_contract_v5(
                    source_edit,
                    source_nose,
                    source_points,
                    target_points_sequence[frame],
                )
                mask_metrics.append(validate_mask_contract_v5(masks))
                frame_masks.append(masks)
                edit = torch.from_numpy(masks["edit_union"])[None]
                records.append(
                    {
                        "source_rgb": source_rgb,
                        "source_masked": source_rgb * (1.0 - edit),
                        "references_skin_rgb": references,
                        "target_points_px": torch.from_numpy(
                            target_points_sequence[frame]
                        ).float(),
                        "reference_points_px": reference_points,
                        "geometry81": torch.from_numpy(predicted[frame]).float(),
                        **{
                            f"{name}_mask": torch.from_numpy(value).float()[None]
                            for name, value in masks.items()
                        },
                    }
                )
            batch = {
                key: torch.stack([record[key] for record in records]).to(device)
                for key in MODEL_KEYS
            }
            with torch.inference_mode(), torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                output = model(**batch)
            for local, frame in enumerate(range(start, stop)):
                raw_generated_crop = bgr(output["final_output"][local])
                masks = frame_masks[local]
                if args.detail_mode == "source-guided":
                    generated_crop = source_guided_detail_transfer(
                        raw_generated_crop,
                        source_crop_bgr,
                        source_points,
                        target_points_sequence[frame],
                        masks["safe_reference_skin"],
                        masks["mouth_skin_transition"],
                        masks["direct_rgb_ownership"],
                        skin_strength=args.skin_detail_strength,
                        transition_strength=args.transition_detail_strength,
                        mouth_strength=args.mouth_detail_strength,
                    )
                else:
                    generated_crop = raw_generated_crop
                alpha_crop = output["alpha"][local, 0].float().cpu().numpy()
                raw_final = composite_crop(
                    raw_generated_crop, alpha_crop, source_bgr, original_to_crop
                )
                final = composite_crop(
                    generated_crop, alpha_crop, source_bgr, original_to_crop
                )
                geometry_view = final.copy()
                target_original = cv2.transform(
                    target_points_sequence[frame][None],
                    cv2.invertAffineTransform(original_to_crop),
                )[0]
                for point in target_original[FLESH_POSITIONS]:
                    cv2.circle(
                        geometry_view,
                        tuple(np.rint(point).astype(int)),
                        1,
                        (255, 170, 40),
                        -1,
                        cv2.LINE_AA,
                    )
                for point in target_original[JAW_POSITIONS]:
                    cv2.circle(
                        geometry_view,
                        tuple(np.rint(point).astype(int)),
                        2,
                        (40, 150, 255),
                        -1,
                        cv2.LINE_AA,
                    )
                for point in target_original[: len(LIP_INDICES)]:
                    cv2.circle(
                        geometry_view,
                        tuple(np.rint(point).astype(int)),
                        1,
                        (50, 255, 50),
                        -1,
                        cv2.LINE_AA,
                    )
                crop_writer.write(generated_crop)
                raw_writer.write(raw_final)
                final_writer.write(final)
                review_writer.write(
                    np.hstack(
                        [
                            label(source_bgr, "STATIC TRACER SOURCE"),
                            label(raw_final, "JAW-DRIVEN V5 RAW"),
                            label(final, "SOURCE-GUIDED DETAIL"),
                            label(geometry_view, "LIP + JAW + FLESH GEOMETRY"),
                        ]
                    )
                )
    finally:
        crop_writer.release()
        raw_writer.release()
        final_writer.release()
        review_writer.release()

    duration = frame_count / args.fps
    crop_output = args.output_dir / "tracer_v5_jaw_detail_crop_with_audio_h264.mp4"
    raw_output = args.output_dir / "tracer_v5_jaw_raw_with_audio_h264.mp4"
    final_output = args.output_dir / "tracer_v5_jaw_detail_with_audio_h264.mp4"
    review_output = args.output_dir / "tracer_v5_jaw_detail_review_with_audio_h264.mp4"
    mux(crop_temp, args.audio_wav, crop_output, duration, args.crf)
    mux(raw_temp, args.audio_wav, raw_output, duration, args.crf)
    mux(final_temp, args.audio_wav, final_output, duration, args.crf)
    mux(review_temp, args.audio_wav, review_output, duration, args.crf)
    crop_temp.unlink(missing_ok=True)
    raw_temp.unlink(missing_ok=True)
    final_temp.unlink(missing_ok=True)
    review_temp.unlink(missing_ok=True)

    report = {
        "stage": "static_portrait_lower_face_v5_cross_audio",
        "source_image": str(args.source_image.resolve()),
        "audio_features": str(args.audio_features.resolve()),
        "audio_wav": str(args.audio_wav.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(state["epoch"]),
        "model_config": asdict(config),
        "device": str(device),
        "frames": frame_count,
        "fps": args.fps,
        "duration_seconds": duration,
        "source_mouth_reprojection_rmse_px": source_lip_rmse,
        "references": "one static source repeated five times",
        "motion_contract": {
            "lip": "audio -> frontalized geometry81 -> native portrait reprojection",
            "jaw_flesh": (
                "source-relative geometry rig driven by projected lip displacement, "
                "opening, and width"
                if args.jaw_motion == "geometry-rig"
                else "source-static"
            ),
            "mode": args.jaw_motion,
            "jaw": motion_distribution(
                target_points_sequence, source_points, JAW_POSITIONS
            ),
            "flesh": motion_distribution(
                target_points_sequence, source_points, FLESH_POSITIONS
            ),
        },
        "detail_contract": {
            "mode": args.detail_mode,
            "skin_strength": args.skin_detail_strength,
            "transition_strength": args.transition_detail_strength,
            "mouth_strength": args.mouth_detail_strength,
            "note": (
                "Bounded high-frequency transfer; this does not replace a trained "
                "perceptual/detail refinement stage."
            ),
        },
        "audio_geometry_runtime": audio_runtime,
        "structural_gates": {
            "max_exterior_error": 0,
            "max_nose_error": 0,
            "mask_frames": len(mask_metrics),
        },
        "outputs": {
            "generated_crop": str(crop_output),
            "jaw_raw": str(raw_output),
            "final": str(final_output),
            "review": str(review_output),
            "mask_contract": str(inputs_dir / "source_mask_contract.jpg"),
        },
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
