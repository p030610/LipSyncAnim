from __future__ import annotations

import argparse
import json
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

from lower_face_generator.audio_motion_dataset import find_unique  # noqa: E402
from lower_face_generator.audio_motion_dataset_v11 import load_identity_template  # noqa: E402
from lower_face_generator.audio_motion_v11 import (  # noqa: E402
    IdentityFactoredAudioMotionConfig,
    IdentityFactoredAudioMotionModel,
)
from lower_face_generator.geometry import LIP_INDICES  # noqa: E402
from lower_face_generator.motion_representation import (  # noqa: E402
    REGIONAL_LOCAL_INDICES,
    inject_regional_delta,
)
from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceCompletionDatasetV2,
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
)
from lower_face_generator_v2.rasterizer import project_geometry_to_crop  # noqa: E402
from train_lower_face_generator_v2_mixed50 import MODEL_KEYS  # noqa: E402


REFERENCE_KEYS = (
    "references_rgb",
    "reference_geometry_xyz",
    "reference_geometry81",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-drive the M6 lower-face renderer from unrelated audio."
    )
    parser.add_argument("--renderer-checkpoint", type=Path, required=True)
    parser.add_argument("--audio-motion-checkpoint", type=Path, required=True)
    parser.add_argument("--source-clip", required=True)
    parser.add_argument("--driver-clip", required=True)
    parser.add_argument("--driver-media", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-output", type=Path)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument(
        "--index",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
    )
    parser.add_argument(
        "--wav2vec-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\features_layer6"),
    )
    parser.add_argument(
        "--prosody-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\prosody50_v1"),
    )
    parser.add_argument(
        "--lower-face-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\lower_face_v1"),
    )
    parser.add_argument(
        "--motion-probe",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "lower_face_motion_probe_v1"
        / "lower_face_motion_probe_v1.npz",
    )
    return parser.parse_args()


def bgr(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(
        value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255
        + 0.5
    )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def fit_panel(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if frame is None or frame.size == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    scale = min(width / frame.shape[1], height / frame.shape[0])
    resized = cv2.resize(
        frame,
        (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def label(frame: np.ndarray, text: str) -> np.ndarray:
    value = frame.copy()
    cv2.rectangle(value, (0, 0), (value.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(
        value, text, (9, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
        cv2.LINE_AA,
    )
    return value


def infer_audio_motion(
    model: IdentityFactoredAudioMotionModel,
    wav2vec: np.ndarray,
    prosody: np.ndarray,
    frames_count: int,
    identity: np.ndarray,
    device: torch.device,
    chunk: int = 64,
) -> np.ndarray:
    available = min(len(wav2vec), len(prosody))
    indices = np.clip(np.arange(frames_count, dtype=np.int64) * 2, 0, available - 1)
    outputs = []
    identity_tensor = torch.from_numpy(identity[None]).to(device)
    for start in range(0, frames_count, chunk):
        stop = min(frames_count, start + chunk)
        selected = indices[start:stop]
        audio = torch.from_numpy(np.asarray(wav2vec[selected], dtype=np.float32).copy())[None].to(device)
        pitch = torch.from_numpy(np.asarray(prosody[selected], dtype=np.float32).copy())[None].to(device)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            prediction = model(audio, pitch, identity_tensor)["dynamic120"]
        outputs.append(prediction[0].float().cpu().numpy())
    return np.concatenate(outputs).astype(np.float32)


def fit_lip_geometry_map(template81: np.ndarray, neutral_xyz: np.ndarray) -> np.ndarray:
    source = np.asarray(template81[:80], dtype=np.float32).reshape(40, 2)
    design = np.concatenate([source, np.ones((len(source), 1), dtype=np.float32)], axis=1)
    target = np.asarray(neutral_xyz[: len(LIP_INDICES), :2], dtype=np.float32)
    return np.linalg.lstsq(design, target, rcond=None)[0].astype(np.float32)


def build_target_geometry(
    state120: np.ndarray,
    neutral_xyz: np.ndarray,
    pca_components: np.ndarray,
    pca_mean: np.ndarray,
    lip_map: np.ndarray,
) -> np.ndarray:
    regional_delta = (
        state120[:, 88:120] @ pca_components + pca_mean
    ).reshape(len(state120), len(REGIONAL_LOCAL_INDICES), 3)
    geometry = inject_regional_delta(neutral_xyz, regional_delta)
    lip2d = state120[:, :80].reshape(len(state120), 40, 2)
    design = np.concatenate(
        [lip2d, np.ones((len(state120), 40, 1), dtype=np.float32)], axis=2
    )
    geometry[:, : len(LIP_INDICES), :2] = design @ lip_map
    return geometry.astype(np.float32)


def mux(video: Path, media: Path, output: Path, duration: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(media),
            "-map", "0:v:0", "-map", "1:a:0", "-t", f"{duration:.6f}",
            "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(output),
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    if args.source_clip == args.driver_clip:
        raise ValueError("Cross-driving requires different source and driver clips")

    renderer_state = torch.load(args.renderer_checkpoint, map_location="cpu", weights_only=False)
    renderer_config = LowerFaceGeneratorV2Config(**renderer_state["config"])
    renderer_args = renderer_state.get("args", {})
    dataset = LowerFaceCompletionDatasetV2(
        args.index,
        split="val",
        reference_count=renderer_config.reference_count,
        metadata_cache_size=24,
        upper_boundary_mode=str(renderer_args.get("upper_boundary_mode", "legacy_horizontal")),
        upper_overlap_px=int(renderer_args.get("upper_overlap_px", 0)),
    )
    local_clip = next(
        (index for index, clip in enumerate(dataset.clips) if clip.row["clip_id"] == args.source_clip),
        None,
    )
    if local_clip is None:
        raise ValueError(f"Validation source clip not found: {args.source_clip}")
    source_clip = dataset.clips[local_clip]
    source_start = 0 if local_clip == 0 else int(dataset.ends[local_clip - 1])

    wav2vec_path = find_unique(args.wav2vec_root, f"{args.driver_clip}_c.npy")
    prosody_path = args.prosody_root / f"{args.driver_clip}_prosody.npy"
    wav2vec = np.load(wav2vec_path, mmap_mode="r")
    prosody = np.load(prosody_path, mmap_mode="r")
    available_audio_frames = (min(len(wav2vec), len(prosody)) + 1) // 2
    count = min(int(source_clip.row["frame_count"]), available_audio_frames)
    if args.frames > 0:
        count = min(count, int(args.frames))

    source_state_path = (
        args.lower_face_root / args.source_clip / "lower_face_motion_state_v1.npz"
    )
    source_motion = np.load(source_state_path)
    source_template = load_identity_template(source_state_path)
    neutral_xyz = np.asarray(source_motion["neutral_xyz"], dtype=np.float32)
    probe = np.load(args.motion_probe)

    audio_state = torch.load(args.audio_motion_checkpoint, map_location="cpu", weights_only=False)
    valid = {field.name for field in fields(IdentityFactoredAudioMotionConfig)}
    audio_config = IdentityFactoredAudioMotionConfig(
        **{key: value for key, value in audio_state["model_config"].items() if key in valid}
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audio_model = IdentityFactoredAudioMotionModel(audio_config).to(device).eval()
    audio_model.load_state_dict(audio_state["model"])
    identity = np.clip(
        (source_template - np.asarray(audio_state["identity_mean"], dtype=np.float32))
        / np.asarray(audio_state["identity_scale"], dtype=np.float32),
        -5.0,
        5.0,
    ).astype(np.float32)
    normalized = infer_audio_motion(
        audio_model, wav2vec, prosody, count, identity, device
    )
    predicted_state = (
        normalized * np.asarray(audio_state["dynamic_scale"], dtype=np.float32)
        + np.asarray(audio_state["dynamic_mean"], dtype=np.float32)
        + source_template
    ).astype(np.float32)
    target_geometry = build_target_geometry(
        predicted_state,
        neutral_xyz,
        np.asarray(probe["pca_components"], dtype=np.float32),
        np.asarray(probe["pca_mean"], dtype=np.float32),
        fit_lip_geometry_map(source_template[:81], neutral_xyz),
    )

    renderer = LowerFaceGeneratorV2(renderer_config).to(device).eval()
    renderer.load_state_dict(renderer_state["model"])
    reference_sample = dataset[source_start + count // 2]
    fixed_references = {key: reference_sample[key].clone() for key in REFERENCE_KEYS}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    clean_temp = args.output.with_suffix(".video_only.mp4")
    clean_writer = cv2.VideoWriter(
        str(clean_temp), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
        (renderer_config.image_width, renderer_config.image_height),
    )
    review_writer = None
    review_temp = None
    driver_capture = None
    if args.review_output:
        args.review_output.parent.mkdir(parents=True, exist_ok=True)
        review_temp = args.review_output.with_suffix(".video_only.mp4")
        review_writer = cv2.VideoWriter(
            str(review_temp), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
            (renderer_config.image_width * 3, renderer_config.image_height),
        )
        driver_capture = cv2.VideoCapture(str(args.driver_media))

    with torch.inference_mode():
        for frame in tqdm(range(count), desc="cross_drive"):
            sample = dataset[source_start + frame]
            for key, value in fixed_references.items():
                sample[key] = value
            geometry = torch.from_numpy(target_geometry[frame])
            sample["target_geometry_xyz"] = geometry
            sample["geometry81"] = torch.from_numpy(predicted_state[frame, :81])
            sample["target_points_px"] = project_geometry_to_crop(
                geometry,
                sample["projection19"],
                sample["face_to_crop_affine"],
            )
            batch = {key: sample[key][None].to(device) for key in MODEL_KEYS}
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                prediction = renderer(**batch)
            generated = bgr(prediction["output"][0])
            clean_writer.write(generated)
            if review_writer is not None and driver_capture is not None:
                ok, driver_frame = driver_capture.read()
                if not ok:
                    driver_frame = np.zeros_like(generated)
                source_panel = label(bgr(sample["source_rgb"]), f"SOURCE: {args.source_clip}")
                driver_panel = label(
                    fit_panel(driver_frame, renderer_config.image_width, renderer_config.image_height),
                    f"AUDIO DRIVER: {args.driver_clip}",
                )
                result_panel = label(generated, "CROSS-DRIVEN RESULT")
                review_writer.write(np.concatenate([source_panel, driver_panel, result_panel], axis=1))

    clean_writer.release()
    if review_writer is not None:
        review_writer.release()
    if driver_capture is not None:
        driver_capture.release()

    duration = count / float(args.fps)
    mux(clean_temp, args.driver_media, args.output, duration)
    clean_temp.unlink(missing_ok=True)
    if args.review_output and review_temp is not None:
        mux(review_temp, args.driver_media, args.review_output, duration)
        review_temp.unlink(missing_ok=True)

    report = {
        "stage": "lower_face_v2_cross_drive",
        "source_clip": args.source_clip,
        "driver_clip": args.driver_clip,
        "source_and_driver_are_distinct": True,
        "driver_gt_geometry_used": False,
        "motion_source": "driver wav2vec layer-6 + prosody -> identity-factored audio-motion120",
        "spatial_projection": "predicted source-identity geometry through source-frame projection19",
        "frames": count,
        "duration_seconds": duration,
        "renderer_checkpoint": str(args.renderer_checkpoint),
        "audio_motion_checkpoint": str(args.audio_motion_checkpoint),
        "audio_motion_epoch": int(audio_state.get("epoch", -1)),
        "output": str(args.output),
        "review_output": str(args.review_output) if args.review_output else None,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
