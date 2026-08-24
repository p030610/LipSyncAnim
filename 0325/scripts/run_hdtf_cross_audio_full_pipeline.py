from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lipsync_postprocess.restoration import build_gfpgan, restore_frame_gfpgan
from conditional_gfpgan.model_v2 import ConditionalGFPGANEnhancerV2
from perioral_alignment.articulatory_projection import (
    expression_aware_projection_sequence,
    load_articulatory_anchor,
)
from perioral_alignment.inference import align_face, load_alignnet
from pose_aware_roi_generator.audio_conditioning import (
    AudioWindowSpec,
    build_wav2vec_window,
    load_wav2vec_features,
    parse_audio_contexts,
)
from pose_aware_roi_generator.rasterizer import (
    INNER_LIP_NODES,
    INNER_LIP_ORDER,
    OUTER_LIP_NODES,
    OUTER_LIP_ORDER,
)
from pose_aware_roi_generator.train_audio_geometry_v2 import (
    AudioGeometryV2Config,
    build_model as build_audio_geometry_model,
)
from stage1_0319.audio_windows import compute_speed_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run true HDTF cross-audio inference from wav2vec features through "
            "frontalized geometry81, projection63 V8, GFPGAN mouth restoration, "
            "and final face-crop compositing."
        )
    )
    parser.add_argument("--source-clip", default="DebFischer0_0")
    parser.add_argument("--driver-clip", default="DebbieDingell0_0")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"D:\LipSyncAnim_HDTF"),
    )
    parser.add_argument(
        "--probe-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData"),
    )
    parser.add_argument(
        "--roi-checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "pose_aware_roi_generator_v8_hdtf_frontal2d_v2"
        / "checkpoint_best.pth",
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
        "--gfpgan-checkpoint-root",
        type=Path,
        default=Path(r"C:\VideoRetalking\checkpoints"),
    )
    parser.add_argument(
        "--conditional-gfpgan-checkpoint",
        type=Path,
        default=None,
        help=(
            "Condition-aware GFPGAN V2 checkpoint. When supplied, it replaces "
            "the legacy unconditional GFPGAN restoration pass."
        ),
    )
    parser.add_argument(
        "--alignnet-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional geometry-anchored perioral AlignNet checkpoint. It runs "
            "after conditional GFPGAN and replaces fixed final compositing."
        ),
    )
    parser.add_argument(
        "--articulatory-anchor-checkpoint",
        type=Path,
        default=None,
        help=(
            "Geometry-to-expression anchor model. It replaces source-mouth "
            "placement with phoneme-dependent placement before V8 rendering."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "hdtf_cross_audio_full_pipeline",
    )
    parser.add_argument("--duration-frames", type=int, default=250)
    parser.add_argument("--source-frame-start", type=int, default=-1)
    parser.add_argument("--driver-frame-start", type=int, default=-1)
    parser.add_argument("--selection-stride", type=int, default=25)
    parser.add_argument("--reference-seed", type=int, default=325)
    parser.add_argument("--roi-batch-size", type=int, default=8)
    parser.add_argument("--geometry-batch-size", type=int, default=512)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--geometry-smoothing", type=float, default=0.65)
    parser.add_argument(
        "--alignnet-composite-mask",
        choices=("learned", "dilated-square"),
        default="learned",
        help="Final AlignNet placement mask. dilated-square avoids semantic set masks.",
    )
    parser.add_argument("--square-mask-dilation", type=int, default=8)
    parser.add_argument("--square-mask-feather", type=int, default=5)
    parser.add_argument("--square-mask-temporal-ema", type=float, default=0.85)
    parser.add_argument("--skip-gfpgan", action="store_true")
    parser.add_argument("--crf", type=int, default=14)
    return parser.parse_args()


def identity_for_clip(clip_id: str) -> str:
    return clip_id.rsplit("_", 1)[0]


def compact_metadata_dir(root: Path, clip_id: str) -> Path:
    identity = identity_for_clip(clip_id)
    return (
        root
        / "processed"
        / "roi_metadata_frontal2d_v2"
        / f"{identity}_roi"
        / clip_id
    )


def legacy_metadata_dir(root: Path, clip_id: str) -> Path:
    identity = identity_for_clip(clip_id)
    return (
        root
        / "processed"
        / "roi_metadata"
        / f"{identity}_roi"
        / clip_id
    )


def feature_path(root: Path, clip_id: str) -> Path:
    identity = identity_for_clip(clip_id)
    direct = (
        root
        / "processed"
        / "features_layer6"
        / f"{identity}_16khz"
        / f"{clip_id}_c.npy"
    )
    if direct.exists():
        return direct
    matches = list(
        (root / "processed" / "features_layer6").rglob(f"{clip_id}_c.npy")
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one wav2vec feature file for {clip_id}, got {matches}"
        )
    return matches[0]


def face_frame_path(root: Path, clip_id: str, frame_idx: int) -> Path:
    return (
        root
        / "processed"
        / "facial"
        / clip_id
        / f"{clip_id}_f{frame_idx:06d}.jpg"
    )


def roi_sequence_root(root: Path) -> Path:
    return root / "processed" / "Image"


def run_command(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print("$ " + " ".join(command), flush=True)
    result = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        env=env,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}: "
            + " ".join(command)
        )


def audio_model_config(payload: dict) -> AudioGeometryV2Config:
    valid = {field.name for field in fields(AudioGeometryV2Config)}
    values = {
        key: value
        for key, value in dict(payload["config"]).items()
        if key in valid
    }
    return AudioGeometryV2Config(**values)


def predict_audio_geometry(
    checkpoint: Path,
    features: np.ndarray,
    frame_count: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, dict]:
    payload = torch.load(
        checkpoint,
        map_location=device,
        weights_only=False,
    )
    cfg = audio_model_config(payload)
    model = build_audio_geometry_model(cfg).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    spec = AudioWindowSpec(
        feature_dim=cfg.feature_dim,
        video_to_audio_scale=cfg.video_to_audio_scale,
        contexts=parse_audio_contexts(cfg.audio_contexts),
        speed_aware=False,
    )
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(
            range(0, frame_count, batch_size),
            desc="audio_to_geometry81",
        ):
            stop = min(frame_count, start + batch_size)
            windows = np.stack(
                [
                    build_wav2vec_window(features, index, spec)[0]
                    for index in range(start, stop)
                ]
            ).astype(np.float32)
            audio = torch.from_numpy(windows).to(device)
            prediction = model(audio)["geometry"].float().cpu().numpy()
            predictions.append(prediction.astype(np.float32))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(predictions), {
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": int(payload.get("epoch", -1)),
        "checkpoint_metrics": payload.get("metrics", {}),
        "audio_contexts": list(spec.contexts),
        "video_to_audio_scale": spec.video_to_audio_scale,
        "speed_aware": spec.speed_aware,
    }


def bidirectional_smooth(values: np.ndarray, current_weight: float) -> np.ndarray:
    weight = float(np.clip(current_weight, 0.0, 1.0))
    if weight >= 0.999 or len(values) <= 2:
        return values.astype(np.float32, copy=True)
    forward = values.astype(np.float32, copy=True)
    backward = values.astype(np.float32, copy=True)
    for index in range(1, len(values)):
        forward[index] = weight * values[index] + (1.0 - weight) * forward[index - 1]
    for index in range(len(values) - 2, -1, -1):
        backward[index] = weight * values[index] + (1.0 - weight) * backward[index + 1]
    smoothed = 0.5 * (forward + backward)
    smoothed[:, 80] = np.clip(smoothed[:, 80], 0.0, 1.0)
    return smoothed.astype(np.float32)


def normalized_opening(geometry81: np.ndarray) -> np.ndarray:
    points = geometry81[:, :80].reshape(-1, 40, 2)
    inner = points[:, np.asarray(INNER_LIP_NODES)]
    outer = points[:, np.asarray(OUTER_LIP_NODES)]
    opening = np.ptp(inner[..., 1], axis=1)
    width = np.ptp(outer[..., 0], axis=1)
    return opening / np.maximum(width, 1e-6)


def select_dynamic_driver_window(
    geometry81: np.ndarray,
    duration: int,
    stride: int,
) -> tuple[int, dict[str, float]]:
    opening = normalized_opening(geometry81)
    if len(opening) < duration:
        return 0, {
            "opening_std": float(np.std(opening)),
            "opening_range": float(np.ptp(opening)),
        }
    best_start = 0
    best_score = float("-inf")
    best_metrics: dict[str, float] = {}
    for start in range(0, len(opening) - duration + 1, max(1, stride)):
        values = opening[start : start + duration]
        temporal = float(np.mean(np.abs(np.diff(values))))
        metrics = {
            "opening_std": float(np.std(values)),
            "opening_range": float(np.ptp(values)),
            "opening_temporal_mean": temporal,
            "teeth_mean": float(
                np.mean(geometry81[start : start + duration, 80])
            ),
        }
        score = (
            metrics["opening_std"]
            + 0.45 * metrics["opening_range"]
            + 0.25 * temporal
        )
        if score > best_score:
            best_score = score
            best_start = start
            best_metrics = {**metrics, "score": score}
    return best_start, best_metrics


def pose_angles(pose6: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose6, dtype=np.float32)
    return np.stack(
        [
            np.arctan2(pose[:, 0], pose[:, 1]),
            np.arctan2(pose[:, 2], pose[:, 3]),
            np.arctan2(pose[:, 4], pose[:, 5]),
        ],
        axis=1,
    )


def select_stable_source_window(
    pose6: np.ndarray,
    lip_rois: np.ndarray,
    duration: int,
    stride: int,
) -> tuple[int, dict[str, float]]:
    frame_count = min(len(pose6), len(lip_rois))
    if frame_count < duration:
        raise ValueError(
            f"Source has {frame_count} frames, shorter than requested {duration}"
        )
    angles = pose_angles(pose6[:frame_count])
    boxes = lip_rois[:frame_count].astype(np.float32)
    centers = boxes[:, :2] + 0.5 * boxes[:, 2:4]
    sizes = np.maximum(boxes[:, 2:4], 1.0)
    features = np.concatenate(
        [
            angles / math.radians(20.0),
            centers / 512.0,
            np.log(sizes / np.median(sizes, axis=0, keepdims=True)),
        ],
        axis=1,
    )
    best_start = 0
    best_score = float("inf")
    best_metrics: dict[str, float] = {}
    for start in range(0, frame_count - duration + 1, max(1, stride)):
        window = features[start : start + duration]
        velocity = np.diff(window, axis=0)
        spread = float(np.mean(np.std(window, axis=0)))
        motion = float(
            np.mean(np.linalg.norm(velocity, axis=1))
        )
        score = spread + 0.35 * motion
        if score < best_score:
            best_score = score
            best_start = start
            best_metrics = {
                "score": score,
                "feature_spread": spread,
                "frame_motion": motion,
            }
    return best_start, best_metrics


def extract_audio_segment(
    source_video: Path,
    start_frame: int,
    frame_count: int,
    fps: float,
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_frame / fps:.8f}",
            "-t",
            f"{frame_count / fps:.8f}",
            "-i",
            str(source_video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(output),
        ]
    )


def infer_roi_sequence(
    args: argparse.Namespace,
    geometry_path: Path,
    pose_path: Path,
    projection_path: Path,
    features_path: Path,
    wav_path: Path,
    source_start: int,
    projection_start: int,
    driver_start: int,
    render_dir: Path,
) -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SRC_ROOT)
    command = [
        sys.executable,
        "-m",
        "pose_aware_roi_generator.infer_v8_audio_film",
        "--checkpoint",
        str(args.roi_checkpoint),
        "--source-sequence-root",
        str(roi_sequence_root(args.probe_root)),
        "--source-video-id",
        args.source_clip,
        "--source-frame-start",
        str(source_start),
        "--source-frame-end",
        str(source_start + args.duration_frames - 1),
        "--reference-sequence-root",
        str(roi_sequence_root(args.probe_root)),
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
        str(projection_start),
        "--audio-features",
        str(features_path),
        "--target-frame-start",
        str(driver_start),
        "--wav-path",
        str(wav_path),
        "--out-dir",
        str(render_dir),
        "--fps",
        f"{args.fps:.8f}",
        "--batch-size",
        str(args.roi_batch_size),
        "--save-diagnostics",
    ]
    run_command(command, env=environment)


class RawVideoWriter:
    def __init__(
        self,
        output: Path,
        width: int,
        height: int,
        fps: float,
        crf: int,
        audio: Path,
    ) -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        self.output = output
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                f"{fps:.8f}",
                "-i",
                "pipe:0",
                "-i",
                str(audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if self.process.stdin is None:
            raise RuntimeError("ffmpeg raw-video pipe is closed")
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        return_code = self.process.wait()
        if return_code != 0:
            raise RuntimeError(
                f"ffmpeg failed writing {self.output}: {return_code}"
            )


def add_label(frame: np.ndarray, text: str) -> np.ndarray:
    output = frame.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 34), (12, 12, 12), -1)
    cv2.putText(
        output,
        text,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return output


def geometry_panel(
    predicted: np.ndarray,
    target: np.ndarray | None,
    size: int,
    frame_index: int,
) -> np.ndarray:
    panel = np.full((size, size, 3), 18, dtype=np.uint8)
    cv2.line(panel, (size // 2, 40), (size // 2, size - 1), (55, 55, 55), 1)
    cv2.line(panel, (0, size // 2), (size - 1, size // 2), (55, 55, 55), 1)

    def points_for(geometry: np.ndarray) -> np.ndarray:
        points = geometry[:80].reshape(40, 2)
        scale = 0.6667 * float(size - 1)
        return np.rint(0.5 * (size - 1) + points * scale).astype(np.int32)

    if target is not None:
        target_points = points_for(target)
        cv2.polylines(
            panel,
            [target_points[np.asarray(OUTER_LIP_ORDER)]],
            True,
            (80, 180, 80),
            2,
            cv2.LINE_AA,
        )
        cv2.polylines(
            panel,
            [target_points[np.asarray(INNER_LIP_ORDER)]],
            True,
            (80, 180, 80),
            2,
            cv2.LINE_AA,
        )
    prediction_points = points_for(predicted)
    cv2.polylines(
        panel,
        [prediction_points[np.asarray(OUTER_LIP_ORDER)]],
        True,
        (80, 130, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.polylines(
        panel,
        [prediction_points[np.asarray(INNER_LIP_ORDER)]],
        True,
        (80, 130, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(panel, (0, 0), (size, 40), (12, 12, 12), -1)
    cv2.putText(
        panel,
        f"PRED AUDIO GEOMETRY | f{frame_index:04d}",
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "orange: predicted   green: driver GT",
        (12, size - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return panel


def boundary_match_roi(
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
    generated_lab = cv2.cvtColor(generated_bgr, cv2.COLOR_BGR2LAB).astype(
        np.float32
    )
    original_lab = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2LAB).astype(
        np.float32
    )
    delta = np.median(
        original_lab[ring] - generated_lab[ring],
        axis=0,
    ).astype(np.float32)
    delta = np.clip(delta, [-12.0, -8.0, -8.0], [12.0, 8.0, 8.0])
    if previous_delta is not None:
        delta = ema * previous_delta + (1.0 - ema) * delta
    corrected = np.clip(generated_lab + delta[None, None], 0, 255).astype(
        np.uint8
    )
    return cv2.cvtColor(corrected, cv2.COLOR_LAB2BGR), delta


def load_conditional_gfpgan(
    checkpoint: Path,
    device: torch.device,
) -> tuple[ConditionalGFPGANEnhancerV2, dict]:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if payload.get("stage") != ConditionalGFPGANEnhancerV2.architecture_version:
        raise ValueError(
            f"Unsupported conditional GFPGAN checkpoint stage: {payload.get('stage')}"
        )
    vendor_root = payload.get("config", {}).get(
        "vendor_root", "0325/vendor/videoretalking/GFPGAN"
    )
    model = ConditionalGFPGANEnhancerV2(vendor_root).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return model, payload


def conditional_restore_face(
    model: ConditionalGFPGANEnhancerV2,
    raw_face_bgr: np.ndarray,
    raw_alpha: np.ndarray,
    geometry81: np.ndarray,
    pose6: np.ndarray,
    projection63: np.ndarray,
    roi_box: tuple[int, int, int, int],
    audio_window: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    raw_rgb = cv2.cvtColor(raw_face_bgr, cv2.COLOR_BGR2RGB)
    raw_tensor = (
        torch.from_numpy(raw_rgb.astype(np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )
    alpha_tensor = torch.from_numpy(raw_alpha.astype(np.float32))[None, None].to(
        device
    )
    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    ):
        output = model(
            raw_tensor,
            alpha_tensor,
            torch.from_numpy(geometry81.astype(np.float32))[None].to(device),
            torch.from_numpy(pose6.astype(np.float32))[None].to(device),
            torch.from_numpy(projection63.astype(np.float32))[None].to(device),
            torch.tensor(roi_box, dtype=torch.int64, device=device)[None],
            torch.from_numpy(audio_window.astype(np.float32))[None].to(device),
        )
    enhanced_rgb = np.uint8(
        np.clip(output["enhanced"][0].float().cpu().permute(1, 2, 0).numpy(), 0, 1)
        * 255.0
        + 0.5
    )
    learned_alpha = output["alpha"][0, 0].float().cpu().numpy()
    return cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR), learned_alpha


def composite_face_outputs(
    args: argparse.Namespace,
    source_start: int,
    driver_start: int,
    geometry: np.ndarray,
    original_geometry: np.ndarray,
    pose: np.ndarray,
    projection: np.ndarray,
    original_projection: np.ndarray,
    driver_features: np.ndarray,
    driver_gt: np.ndarray | None,
    render_dir: Path,
    wav_path: Path,
    output_dir: Path,
) -> dict[str, str]:
    predicted_rgb = np.load(render_dir / "pred_roi_rgb.npy", mmap_mode="r")
    replace_alpha = np.load(render_dir / "replace_alpha.npy", mmap_mode="r")
    lip_rois = np.load(
        legacy_metadata_dir(args.probe_root, args.source_clip)
        / "lip_rois.npy",
        mmap_mode="r",
    )
    if len(predicted_rgb) != args.duration_frames:
        raise ValueError(
            f"Expected {args.duration_frames} generated frames, "
            f"got {len(predicted_rgb)}"
        )

    raw_path = output_dir / "cross_audio_face_raw_h264.mp4"
    if args.alignnet_checkpoint is not None:
        final_name = "cross_audio_face_alignnet_h264.mp4"
    elif args.conditional_gfpgan_checkpoint is not None:
        final_name = "cross_audio_face_conditional_gfpgan_alpha_h264.mp4"
    elif args.skip_gfpgan:
        final_name = "cross_audio_face_no_gfpgan_h264.mp4"
    else:
        final_name = "cross_audio_face_gfpgan_h264.mp4"
    final_path = output_dir / final_name
    review_path = output_dir / "cross_audio_3view_h264.mp4"
    gt_source_result_path = (
        output_dir / "cross_audio_gt_source_result_3view_h264.mp4"
    )
    detailed_path = output_dir / "cross_audio_detailed_2x2_h264.mp4"
    raw_writer = RawVideoWriter(raw_path, 512, 512, args.fps, args.crf, wav_path)
    final_writer = RawVideoWriter(
        final_path, 512, 512, args.fps, args.crf, wav_path
    )
    review_writer = RawVideoWriter(
        review_path, 1536, 512, args.fps, args.crf, wav_path
    )
    gt_source_result_writer = RawVideoWriter(
        gt_source_result_path, 1536, 512, args.fps, args.crf, wav_path
    )
    detailed_writer = RawVideoWriter(
        detailed_path, 1024, 1024, args.fps, args.crf, wav_path
    )
    alpha_path = output_dir / "conditional_gfpgan_learned_alpha_h264.mp4"
    alpha_writer = (
        RawVideoWriter(alpha_path, 512, 512, args.fps, args.crf, wav_path)
        if args.conditional_gfpgan_checkpoint is not None
        else None
    )
    align_mask_path = output_dir / "alignnet_masks_h264.mp4"
    align_mask_writer = (
        RawVideoWriter(align_mask_path, 512, 512, args.fps, args.crf, wav_path)
        if args.alignnet_checkpoint is not None
        else None
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conditional_model = None
    conditional_payload = None
    if args.conditional_gfpgan_checkpoint is not None:
        conditional_model, conditional_payload = load_conditional_gfpgan(
            args.conditional_gfpgan_checkpoint, device
        )
    align_model = None
    align_payload = None
    if args.alignnet_checkpoint is not None:
        align_model, align_payload = load_alignnet(args.alignnet_checkpoint, device)
    gfpgan = (
        None
        if args.skip_gfpgan or conditional_model is not None
        else build_gfpgan(args.gfpgan_checkpoint_root)
    )
    audio_spec = AudioWindowSpec(
        video_to_audio_scale=2.0,
        contexts=(1, 2, 3),
        speed_aware=True,
    )
    speed_stats = compute_speed_stats(driver_features)
    color_delta: np.ndarray | None = None
    previous_square_box: tuple[int, int, int, int] | None = None
    preview_indices = {0, args.duration_frames // 2, args.duration_frames - 1}
    try:
        for index in tqdm(
            range(args.duration_frames),
            desc="composite_and_gfpgan",
        ):
            source_index = source_start + index
            driver_index = driver_start + index
            source_face = cv2.imread(
                str(face_frame_path(args.data_root, args.source_clip, source_index)),
                cv2.IMREAD_COLOR,
            )
            driver_face = cv2.imread(
                str(face_frame_path(args.data_root, args.driver_clip, driver_index)),
                cv2.IMREAD_COLOR,
            )
            if source_face is None:
                raise FileNotFoundError(
                    face_frame_path(args.data_root, args.source_clip, source_index)
                )
            if driver_face is None:
                raise FileNotFoundError(
                    face_frame_path(args.data_root, args.driver_clip, driver_index)
                )
            source_face = cv2.resize(
                source_face, (512, 512), interpolation=cv2.INTER_LANCZOS4
            )
            driver_face = cv2.resize(
                driver_face, (512, 512), interpolation=cv2.INTER_LANCZOS4
            )
            x, y, width, height = (
                int(value) for value in lip_rois[source_index]
            )
            x = int(np.clip(x, 0, 511))
            y = int(np.clip(y, 0, 511))
            width = int(np.clip(width, 1, 512 - x))
            height = int(np.clip(height, 1, 512 - y))
            generated_roi = cv2.cvtColor(
                np.uint8(
                    np.clip(predicted_rgb[index], 0.0, 1.0) * 255.0 + 0.5
                ),
                cv2.COLOR_RGB2BGR,
            )
            alpha_roi = np.asarray(
                replace_alpha[index, ..., 0],
                dtype=np.float32,
            )
            original_roi = cv2.resize(
                source_face[y : y + height, x : x + width],
                (generated_roi.shape[1], generated_roi.shape[0]),
                interpolation=cv2.INTER_LANCZOS4,
            )
            generated_roi, color_delta = boundary_match_roi(
                generated_roi,
                original_roi,
                alpha_roi,
                color_delta,
            )
            generated_fit = cv2.resize(
                generated_roi,
                (width, height),
                interpolation=cv2.INTER_LANCZOS4,
            )
            alpha_fit = cv2.resize(
                alpha_roi,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
            alpha_fit = np.clip(alpha_fit, 0.0, 1.0)[..., None]
            raw_face = source_face.copy()
            raw_region = (
                generated_fit.astype(np.float32) * alpha_fit
                + raw_face[y : y + height, x : x + width].astype(np.float32)
                * (1.0 - alpha_fit)
            )
            raw_face[y : y + height, x : x + width] = np.uint8(
                np.clip(raw_region, 0, 255) + 0.5
            )

            raw_alpha_face = np.zeros((512, 512), dtype=np.float32)
            raw_alpha_face[y : y + height, x : x + width] = alpha_fit[..., 0]

            learned_alpha = None
            if conditional_model is not None:
                audio_window, _ = build_wav2vec_window(
                    driver_features,
                    driver_index,
                    audio_spec,
                    speed_stats=speed_stats,
                )
                final_face, learned_alpha = conditional_restore_face(
                    conditional_model,
                    raw_face,
                    raw_alpha_face,
                    geometry[index],
                    pose[index],
                    projection[index],
                    (x, y, width, height),
                    audio_window,
                    device,
                )
            elif gfpgan is None:
                final_face = raw_face
            else:
                restored_face = restore_frame_gfpgan(raw_face, gfpgan)
                core = cv2.dilate(
                    np.uint8(alpha_fit[..., 0] > 0.35),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                )
                core = cv2.GaussianBlur(core.astype(np.float32), (5, 5), 0)
                restore_alpha = np.zeros((512, 512), dtype=np.float32)
                restore_alpha[y : y + height, x : x + width] = core
                restore_alpha = np.clip(restore_alpha, 0.0, 1.0)[..., None]
                final_face = np.uint8(
                    np.clip(
                        restored_face.astype(np.float32) * restore_alpha
                        + raw_face.astype(np.float32) * (1.0 - restore_alpha),
                        0,
                        255,
                    )
                    + 0.5
                )

            align_debug = None
            if align_model is not None:
                align_alpha = (
                    learned_alpha
                    if learned_alpha is not None
                    else raw_alpha_face
                )
                final_face, align_debug = align_face(
                    align_model,
                    source_face,
                    final_face,
                    align_alpha,
                    geometry[index],
                    pose[index],
                    projection[index],
                    original_geometry[index],
                    original_projection[index],
                    (x, y, width, height),
                    device,
                    composite_mask_mode=args.alignnet_composite_mask,
                    square_dilation_px=args.square_mask_dilation,
                    square_feather_px=args.square_mask_feather,
                    previous_square_box=previous_square_box,
                    square_temporal_ema=args.square_mask_temporal_ema,
                )
                if "square_box" in align_debug:
                    previous_square_box = tuple(
                        int(value) for value in align_debug["square_box"]
                    )

            raw_writer.write(raw_face)
            final_writer.write(final_face)
            if learned_alpha is not None:
                alpha_frame = np.uint8(
                    np.clip(learned_alpha, 0.0, 1.0)[..., None] * 255.0 + 0.5
                )
                alpha_frame = np.repeat(alpha_frame, 3, axis=2)
                alpha_writer.write(alpha_frame)
                final_label = "CONDITIONAL GFPGAN / LEARNED ALPHA"
            elif args.skip_gfpgan:
                final_label = "NO-GFPGAN FINAL / ALPHA + LAB COMPOSITE"
            else:
                final_label = "GFPGAN MOUTH-CORE FINAL"
            if align_debug is not None:
                final_label = (
                    "ALIGNNET / DILATED-SQUARE SMOOTHING"
                    if args.alignnet_composite_mask == "dilated-square"
                    else "GEOMETRY-ANCHORED ALIGNNET FINAL"
                )
                mask_panel = np.zeros((512, 512, 3), dtype=np.uint8)
                if args.alignnet_composite_mask == "dilated-square":
                    composite_alpha = align_debug["composite_alpha"]
                    local_mask = np.repeat(composite_alpha[..., None], 3, axis=2)
                else:
                    local_mask = np.stack(
                        [
                            align_debug["ring"],
                            align_debug["hole"],
                            align_debug["core"],
                        ],
                        axis=2,
                    )
                local_mask = np.uint8(np.clip(local_mask, 0.0, 1.0) * 255.0 + 0.5)
                mask_panel[y : y + height, x : x + width] = cv2.resize(
                    local_mask, (width, height), interpolation=cv2.INTER_LINEAR
                )
                align_mask_writer.write(mask_panel)
            review = np.concatenate(
                [
                    add_label(source_face, "SOURCE FACE / ORIGINAL AUDIO MOTION"),
                    add_label(raw_face, "V8 CROSS-AUDIO RAW COMPOSITE"),
                    add_label(final_face, final_label),
                ],
                axis=1,
            )
            review_writer.write(review)
            gt_source_result = np.concatenate(
                [
                    add_label(driver_face, "DRIVER GT / AUDIO"),
                    add_label(source_face, "SOURCE"),
                    add_label(final_face, "RESULT"),
                ],
                axis=1,
            )
            gt_source_result_writer.write(gt_source_result)
            geometry_view = geometry_panel(
                geometry[index],
                None if driver_gt is None else driver_gt[index],
                512,
                index,
            )
            detailed = np.concatenate(
                [
                    np.concatenate(
                        [
                            add_label(source_face, "SOURCE FACE"),
                            add_label(driver_face, "DRIVER GT / AUDIO"),
                        ],
                        axis=1,
                    ),
                    np.concatenate(
                        [
                            add_label(final_face, "CROSS-AUDIO FINAL"),
                            geometry_view,
                        ],
                        axis=1,
                    ),
                ],
                axis=0,
            )
            detailed_writer.write(detailed)
            if index in preview_indices:
                cv2.imwrite(
                    str(output_dir / f"preview_f{index:04d}.jpg"),
                    review,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                )
    finally:
        raw_writer.close()
        final_writer.close()
        review_writer.close()
        gt_source_result_writer.close()
        detailed_writer.close()
        if alpha_writer is not None:
            alpha_writer.close()
        if align_mask_writer is not None:
            align_mask_writer.close()
    return {
        "raw_face_video": str(raw_path),
        "final_face_video": str(final_path),
        "review_3view_video": str(review_path),
        "gt_source_result_3view_video": str(gt_source_result_path),
        "detailed_2x2_video": str(detailed_path),
        "learned_alpha_video": (
            str(alpha_path)
            if args.conditional_gfpgan_checkpoint is not None
            else ""
        ),
        "conditional_gfpgan_checkpoint_epoch": (
            int(conditional_payload.get("epoch", -1))
            if conditional_payload is not None
            else -1
        ),
        "alignnet_mask_video": (
            str(align_mask_path) if args.alignnet_checkpoint is not None else ""
        ),
        "alignnet_checkpoint_epoch": (
            int(align_payload.get("epoch", -1)) if align_payload is not None else -1
        ),
    }


def main() -> None:
    args = parse_args()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = args.out_dir / "inputs"
    render_dir = args.out_dir / "roi_render"
    output_dir = args.out_dir / "outputs"
    for directory in (inputs_dir, render_dir, output_dir):
        directory.mkdir(parents=True, exist_ok=True)

    if identity_for_clip(args.source_clip) == identity_for_clip(
        args.driver_clip
    ):
        raise ValueError("Cross-audio inference requires different identities")
    required_paths = [args.roi_checkpoint, args.audio_geometry_checkpoint]
    if args.alignnet_checkpoint is not None:
        required_paths.append(args.alignnet_checkpoint)
    if args.articulatory_anchor_checkpoint is not None:
        required_paths.append(args.articulatory_anchor_checkpoint)
    if args.conditional_gfpgan_checkpoint is not None:
        required_paths.append(args.conditional_gfpgan_checkpoint)
    elif not args.skip_gfpgan:
        required_paths.append(args.gfpgan_checkpoint_root / "GFPGANv1.3.pth")
    for path in required_paths:
        if not path.exists() and not (
            args.skip_gfpgan
            and path.name == "GFPGANv1.3.pth"
        ):
            raise FileNotFoundError(path)

    source_meta = compact_metadata_dir(args.probe_root, args.source_clip)
    driver_meta = compact_metadata_dir(args.probe_root, args.driver_clip)
    source_pose = np.load(source_meta / "pose6.npy", mmap_mode="r")
    source_geometry = np.load(source_meta / "geometry81.npy", mmap_mode="r")
    source_projection = np.load(
        source_meta / "mouth_projection63.npy",
        mmap_mode="r",
    )
    source_lip_rois = np.load(
        legacy_metadata_dir(args.probe_root, args.source_clip)
        / "lip_rois.npy",
        mmap_mode="r",
    )
    driver_features_path = feature_path(args.probe_root, args.driver_clip)
    driver_features = load_wav2vec_features(driver_features_path)
    driver_frame_count = min(
        len(np.load(driver_meta / "pose6.npy", mmap_mode="r")),
        int((len(driver_features) - 1) / 2.0) + 1,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predicted_full, audio_model_summary = predict_audio_geometry(
        args.audio_geometry_checkpoint,
        driver_features,
        driver_frame_count,
        args.geometry_batch_size,
        device,
    )
    predicted_full_smoothed = bidirectional_smooth(
        predicted_full,
        args.geometry_smoothing,
    )

    if args.driver_frame_start >= 0:
        driver_start = args.driver_frame_start
        driver_selection = {"mode": "explicit"}
    else:
        driver_start, driver_selection = select_dynamic_driver_window(
            predicted_full_smoothed,
            args.duration_frames,
            args.selection_stride,
        )
        driver_selection["mode"] = "predicted_geometry_dynamic_window"
    if args.source_frame_start >= 0:
        source_start = args.source_frame_start
        source_selection = {"mode": "explicit"}
    else:
        source_start, source_selection = select_stable_source_window(
            source_pose,
            source_lip_rois,
            args.duration_frames,
            args.selection_stride,
        )
        source_selection["mode"] = "stable_pose_and_roi_window"

    source_stop = source_start + args.duration_frames
    driver_stop = driver_start + args.duration_frames
    if source_stop > min(
        len(source_pose), len(source_projection), len(source_geometry)
    ):
        raise ValueError("Selected source window exceeds source metadata")
    if driver_stop > len(predicted_full_smoothed):
        raise ValueError("Selected driver window exceeds predicted geometry")

    geometry = predicted_full_smoothed[driver_start:driver_stop].copy()
    pose = np.asarray(source_pose[source_start:source_stop], dtype=np.float32)
    original_projection = np.asarray(
        source_projection[source_start:source_stop], dtype=np.float32
    )
    target_projection = original_projection.copy()
    geometry_path = inputs_dir / "predicted_driver_geometry81.npy"
    raw_geometry_path = inputs_dir / "predicted_driver_geometry81_raw.npy"
    pose_path = inputs_dir / "source_pose6.npy"
    np.save(geometry_path, geometry)
    np.save(
        raw_geometry_path,
        predicted_full[driver_start:driver_stop].astype(np.float32),
    )
    np.save(pose_path, pose)

    projection_path = source_meta / "mouth_projection63.npy"
    projection_frame_start = source_start
    source_anchor_delta = None
    target_anchor_delta = None
    if args.articulatory_anchor_checkpoint is not None:
        face_scale_path = source_meta / "mouth_expression_face_scale.npy"
        if not face_scale_path.exists():
            raise FileNotFoundError(
                f"Missing {face_scale_path}. Re-run frontal2d preprocessing "
                "with mouth-expression anchor output enabled."
            )
        anchor_model, _ = load_articulatory_anchor(
            args.articulatory_anchor_checkpoint, device
        )
        source_scales = np.asarray(
            np.load(face_scale_path, mmap_mode="r")[source_start:source_stop],
            dtype=np.float32,
        )
        target_projection, source_anchor_delta, target_anchor_delta = (
            expression_aware_projection_sequence(
                anchor_model,
                original_projection,
                np.asarray(source_geometry[source_start:source_stop], dtype=np.float32),
                geometry,
                source_scales,
                device,
            )
        )
        projection_path = inputs_dir / "expression_aware_projection63.npy"
        projection_frame_start = 0
        np.save(projection_path, target_projection)
        np.save(inputs_dir / "source_expression_anchor3_pred.npy", source_anchor_delta)
        np.save(inputs_dir / "target_expression_anchor3_pred.npy", target_anchor_delta)

    driver_gt_path = driver_meta / "geometry81.npy"
    driver_gt = (
        np.asarray(
            np.load(driver_gt_path, mmap_mode="r")[driver_start:driver_stop],
            dtype=np.float32,
        )
        if driver_gt_path.exists()
        else None
    )
    geometry_metrics: dict[str, float] = {}
    if driver_gt is not None and len(driver_gt) == len(geometry):
        geometry_metrics = {
            "coord_rmse": float(
                np.sqrt(np.mean((geometry[:, :80] - driver_gt[:, :80]) ** 2))
            ),
            "teeth_mae": float(
                np.mean(np.abs(geometry[:, 80] - driver_gt[:, 80]))
            ),
            "predicted_opening_std": float(
                np.std(normalized_opening(geometry))
            ),
            "gt_opening_std": float(
                np.std(normalized_opening(driver_gt))
            ),
        }

    driver_video = (
        args.data_root / "clips_cfr25" / f"{args.driver_clip}.mp4"
    )
    wav_path = inputs_dir / "driver_audio_segment.wav"
    extract_audio_segment(
        driver_video,
        driver_start,
        args.duration_frames,
        args.fps,
        wav_path,
    )
    infer_roi_sequence(
        args,
        geometry_path,
        pose_path,
        projection_path,
        driver_features_path,
        wav_path,
        source_start,
        projection_frame_start,
        driver_start,
        render_dir,
    )
    outputs = composite_face_outputs(
        args,
        source_start,
        driver_start,
        geometry,
        np.asarray(
            source_geometry[source_start:source_stop], dtype=np.float32
        ),
        pose,
        target_projection,
        original_projection,
        driver_features,
        driver_gt,
        render_dir,
        wav_path,
        output_dir,
    )

    roi_payload = torch.load(
        args.roi_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    summary = {
        "stage": "hdtf_true_cross_audio_full_pipeline",
        "source_clip": args.source_clip,
        "driver_clip": args.driver_clip,
        "different_identities": True,
        "source_frame_start": source_start,
        "source_frame_stop_exclusive": source_stop,
        "driver_frame_start": driver_start,
        "driver_frame_stop_exclusive": driver_stop,
        "frames": args.duration_frames,
        "fps": args.fps,
        "source_selection": source_selection,
        "driver_selection": driver_selection,
        "audio_geometry": audio_model_summary,
        "geometry_metrics_against_driver_gt_for_qa_only": geometry_metrics,
        "roi_checkpoint": str(args.roi_checkpoint),
        "roi_checkpoint_epoch": int(roi_payload.get("epoch", -1)),
        "roi_checkpoint_metrics": roi_payload.get("metrics", {}),
        "geometry_used_for_generation": "audio_regressor_prediction",
        "driver_gt_used_for_generation": False,
        "mouth_projection": (
            "source pose plus predicted phoneme-dependent expression anchor"
            if args.articulatory_anchor_checkpoint is not None
            else "source footage projection63 sequence (legacy static articulation anchor)"
        ),
        "articulatory_anchor_checkpoint": (
            str(args.articulatory_anchor_checkpoint)
            if args.articulatory_anchor_checkpoint is not None
            else ""
        ),
        "articulatory_anchor_mode": (
            "geometry81_to_head_relative_delta3_before_v8"
            if args.articulatory_anchor_checkpoint is not None
            else "disabled"
        ),
        "reference_count": 5,
        "gfpgan_mode": (
            "conditional_v2_learned_alpha"
            if args.conditional_gfpgan_checkpoint is not None
            else ("disabled" if args.skip_gfpgan else "legacy_unconditional")
        ),
        "conditional_gfpgan_checkpoint": (
            str(args.conditional_gfpgan_checkpoint)
            if args.conditional_gfpgan_checkpoint is not None
            else ""
        ),
        "alignnet_mode": (
            "projection63_residual_feature_flow_completion_"
            + args.alignnet_composite_mask.replace("-", "_")
            if args.alignnet_checkpoint is not None
            else "disabled"
        ),
        "alignnet_composite_mask": args.alignnet_composite_mask,
        "square_mask_dilation": int(args.square_mask_dilation),
        "square_mask_feather": int(args.square_mask_feather),
        "square_mask_temporal_ema": float(args.square_mask_temporal_ema),
        "alignnet_checkpoint": (
            str(args.alignnet_checkpoint)
            if args.alignnet_checkpoint is not None
            else ""
        ),
        "driver_audio": str(wav_path),
        "roi_render_summary": str(render_dir / "summary.json"),
        **outputs,
    }
    summary_path = args.out_dir / "cross_audio_full_pipeline_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
