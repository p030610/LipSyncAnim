from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator.audio_motion import AudioMotionModelConfig, TemporalAudioMotionModel  # noqa: E402
from lower_face_generator.audio_motion_dataset import load_state_vector  # noqa: E402
from lower_face_generator.audio_motion_dataset_v11 import load_identity_template  # noqa: E402
from lower_face_generator.audio_motion_v11 import (  # noqa: E402
    IdentityFactoredAudioMotionConfig,
    IdentityFactoredAudioMotionModel,
)
from lower_face_generator.geometry import project_lower_face_to_image  # noqa: E402
from lower_face_generator.motion_representation import (  # noqa: E402
    FLESH_REGIONAL_LOCAL_INDICES,
    JAW_REGIONAL_LOCAL_INDICES,
    REGIONAL_LOCAL_INDICES,
    inject_regional_delta,
)
from lower_face_generator.preprocess import transform_points  # noqa: E402
from pose_aware_roi_generator.audio_conditioning import (  # noqa: E402
    AudioWindowSpec,
    build_wav2vec_windows_for_frames,
    parse_audio_contexts,
)
from pose_aware_roi_generator.train_audio_geometry_v2 import (  # noqa: E402
    AudioGeometryV2Config,
    build_model as build_legacy_audio_geometry_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Identity-disjoint lower-face audio-motion evaluation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clips", default="AnnMarieBuerkle_0,DanKildee1_0,JohnKasich3_0,MarkWarner_0,MittRomney_0")
    parser.add_argument("--wav2vec-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\features_layer6"))
    parser.add_argument("--prosody-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\prosody50_v1"))
    parser.add_argument("--lower-face-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\lower_face_v1"))
    parser.add_argument("--motion-probe", type=Path, default=Path(r"0325\runs\lower_face_motion_probe_v1\lower_face_motion_probe_v1.npz"))
    parser.add_argument("--legacy-audio-geometry-checkpoint", type=Path, default=Path(r"0325\runs\hdtf_audio_geometry_frontal2d_v2\checkpoint_best.pth"))
    parser.add_argument("--audio-shift-frames", type=int, default=100, help="At 50 Hz; 100 is two seconds.")
    parser.add_argument("--out", type=Path, default=Path(r"0325\runs\lower_face_audio_motion_v1_eval\summary.json"))
    return parser.parse_args()


def find_unique(root: Path, pattern: str) -> Path:
    matches = list(root.rglob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {pattern}, got {matches}")
    return matches[0]


def infer_sequence(
    model: torch.nn.Module,
    wav2vec: np.ndarray,
    prosody: np.ndarray,
    video_frames: int,
    sequence_length: int,
    device: torch.device,
    audio_shift: int = 0,
    identity: np.ndarray | None = None,
) -> np.ndarray:
    indices = np.clip(np.rint(np.arange(video_frames) * 2.0).astype(np.int64), 0, min(len(wav2vec), len(prosody)) - 1)
    if audio_shift:
        indices = (indices + int(audio_shift)) % min(len(wav2vec), len(prosody))
    outputs = []
    for start in range(0, video_frames, sequence_length):
        stop = min(video_frames, start + sequence_length)
        selected = indices[start:stop]
        pad = sequence_length - len(selected)
        if pad:
            selected = np.pad(selected, (0, pad), mode="edge")
        audio = torch.from_numpy(np.asarray(wav2vec[selected], dtype=np.float32).copy())[None].to(device)
        pitch = torch.from_numpy(np.asarray(prosody[selected], dtype=np.float32).copy())[None].to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            if identity is None:
                prediction = model(audio, pitch)["state120"][0, : stop - start]
            else:
                identity_tensor = torch.from_numpy(identity[None]).to(device)
                prediction = model(audio, pitch, identity_tensor)["dynamic120"][0, : stop - start]
        outputs.append(prediction.float().cpu().numpy())
    return np.concatenate(outputs).astype(np.float32)


def project_region(points: np.ndarray, projections: np.ndarray, affine: np.ndarray) -> np.ndarray:
    output = []
    for value, projection in zip(points, projections):
        output.append(transform_points(project_lower_face_to_image(value, projection), affine))
    return np.stack(output)


def rmse(prediction: np.ndarray, target: np.ndarray, indices: np.ndarray) -> np.ndarray:
    difference = prediction[:, indices] - target[:, indices]
    return np.sqrt(np.mean(difference * difference, axis=(1, 2)))


def distribution(values: np.ndarray) -> dict[str, float]:
    return {
        "mean_px": float(np.mean(values)),
        "p50_px": float(np.quantile(values, 0.50)),
        "p95_px": float(np.quantile(values, 0.95)),
        "max_px": float(np.max(values)),
    }


def ridge_region(geometry81: np.ndarray, probe) -> np.ndarray:
    normalized = (geometry81 - probe["ridge_input_mean"]) / probe["ridge_input_scale"]
    normalized = np.clip(normalized, -5.0, 5.0)
    design = np.concatenate([normalized, np.ones((len(normalized), 1), dtype=np.float32)], axis=1)
    return (design @ probe["ridge_weights"]).reshape(len(geometry81), len(REGIONAL_LOCAL_INDICES), 3)


def load_legacy_audio_geometry(checkpoint: Path, device: torch.device):
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    valid = {field.name for field in fields(AudioGeometryV2Config)}
    cfg = AudioGeometryV2Config(
        **{key: value for key, value in payload["config"].items() if key in valid}
    )
    model = build_legacy_audio_geometry_model(cfg).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    spec = AudioWindowSpec(
        feature_dim=cfg.feature_dim,
        video_to_audio_scale=cfg.video_to_audio_scale,
        contexts=parse_audio_contexts(cfg.audio_contexts),
        speed_aware=False,
    )
    return model, spec


def predict_legacy_geometry(
    model,
    spec: AudioWindowSpec,
    wav2vec: np.ndarray,
    frames: int,
    device: torch.device,
) -> np.ndarray:
    windows, _ = build_wav2vec_windows_for_frames(
        np.asarray(wav2vec), np.arange(frames), spec
    )
    output = []
    for start in range(0, frames, 512):
        audio = torch.from_numpy(windows[start : start + 512]).to(device)
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.float16, enabled=device.type == "cuda"
        ):
            prediction = model(audio)["geometry"]
        output.append(prediction.float().cpu().numpy())
    return np.concatenate(output).astype(np.float32)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    identity_factored = payload.get("stage") == "lower_face_audio_motion_v1_1"
    if identity_factored:
        valid = {field.name for field in fields(IdentityFactoredAudioMotionConfig)}
        cfg = IdentityFactoredAudioMotionConfig(
            **{key: value for key, value in payload["model_config"].items() if key in valid}
        )
        model = IdentityFactoredAudioMotionModel(cfg).to(device)
        mean = np.asarray(payload["dynamic_mean"], dtype=np.float32)
        scale = np.asarray(payload["dynamic_scale"], dtype=np.float32)
        identity_mean = np.asarray(payload["identity_mean"], dtype=np.float32)
        identity_scale = np.asarray(payload["identity_scale"], dtype=np.float32)
    else:
        valid = {field.name for field in fields(AudioMotionModelConfig)}
        cfg = AudioMotionModelConfig(
            **{key: value for key, value in payload["model_config"].items() if key in valid}
        )
        model = TemporalAudioMotionModel(cfg).to(device)
        mean = np.asarray(payload["state_mean"], dtype=np.float32)
        scale = np.asarray(payload["state_scale"], dtype=np.float32)
    model.load_state_dict(payload["model"])
    model.eval()
    probe = np.load(args.motion_probe)
    legacy_model, legacy_spec = load_legacy_audio_geometry(
        args.legacy_audio_geometry_checkpoint, device
    )
    reports = []
    for clip in [value.strip() for value in args.clips.split(",") if value.strip()]:
        root = args.lower_face_root / clip
        target_state = load_state_vector(root / "lower_face_motion_state_v1.npz")
        wav2vec = np.load(find_unique(args.wav2vec_root, f"{clip}_c.npy"), mmap_mode="r")
        prosody = np.load(args.prosody_root / f"{clip}_prosody.npy", mmap_mode="r")
        if identity_factored:
            template = load_identity_template(root / "lower_face_motion_state_v1.npz")
            identity = np.clip(
                (template - identity_mean) / identity_scale, -5.0, 5.0
            ).astype(np.float32)
            normalized = infer_sequence(
                model, wav2vec, prosody, len(target_state), 16, device,
                identity=identity,
            )
            wrong_normalized = infer_sequence(
                model, wav2vec, prosody, len(target_state), 16, device,
                args.audio_shift_frames, identity,
            )
            prediction = normalized * scale + mean + template
            target_normalized = (target_state - template - mean) / scale
        else:
            normalized = infer_sequence(model, wav2vec, prosody, len(target_state), 16, device)
            wrong_normalized = infer_sequence(
                model, wav2vec, prosody, len(target_state), 16, device,
                args.audio_shift_frames,
            )
            prediction = normalized * scale + mean
            target_normalized = (target_state - mean) / scale
        correct_error = np.mean((normalized - target_normalized) ** 2, axis=1)
        wrong_error = np.mean((wrong_normalized - target_normalized) ** 2, axis=1)
        motion = np.load(root / "lower_face_motion_state_v1.npz")
        neutral = motion["neutral_xyz"]
        pca_delta = (prediction[:, 88:120] @ probe["pca_components"] + probe["pca_mean"]).reshape(len(prediction), len(REGIONAL_LOCAL_INDICES), 3)
        geometry_delta = ridge_region(prediction[:, :81], probe)
        legacy_geometry81 = predict_legacy_geometry(
            legacy_model, legacy_spec, wav2vec, len(target_state), device
        )
        legacy_geometry_delta = ridge_region(legacy_geometry81, probe)
        zero_delta = np.zeros_like(pca_delta)
        projection = np.load(root / "lower_face_projection19.npy")
        affine = np.load(root / "face_to_crop_affine.npy")
        target_crop = np.load(root / "lower_face_landmarks_crop.npy")
        projected = {
            "audio_motion": project_region(inject_regional_delta(neutral, pca_delta), projection, affine),
            "predicted_geometry81_ridge": project_region(inject_regional_delta(neutral, geometry_delta), projection, affine),
            "legacy_audio_geometry81_ridge": project_region(inject_regional_delta(neutral, legacy_geometry_delta), projection, affine),
            "zero_motion": project_region(inject_regional_delta(neutral, zero_delta), projection, affine),
        }
        report = {
            "clip_id": clip,
            "frames": len(target_state),
            "audio_advantage": float(np.mean(wrong_error - correct_error)),
            "pca_variance_ratio": float(np.mean(np.std(prediction[:, 88:120], axis=0)) / max(float(np.mean(np.std(target_state[:, 88:120], axis=0))), 1e-8)),
        }
        for name, points in projected.items():
            report[name] = {
                "all": distribution(rmse(points, target_crop, REGIONAL_LOCAL_INDICES)),
                "jaw": distribution(rmse(points, target_crop, JAW_REGIONAL_LOCAL_INDICES)),
                "flesh": distribution(rmse(points, target_crop, FLESH_REGIONAL_LOCAL_INDICES)),
            }
        report["gate"] = {
            "positive_audio_advantage": report["audio_advantage"] > 0.0,
            "beats_zero_motion": report["audio_motion"]["all"]["mean_px"]
            < report["zero_motion"]["all"]["mean_px"],
            "jaw_beats_zero_motion": report["audio_motion"]["jaw"]["mean_px"]
            < report["zero_motion"]["jaw"]["mean_px"],
            "flesh_beats_zero_motion": report["audio_motion"]["flesh"]["mean_px"]
            < report["zero_motion"]["flesh"]["mean_px"],
            "motion_variance_at_least_50pct": report["pca_variance_ratio"] >= 0.5,
        }
        reports.append(report)
    summary = {
        "stage": "lower_face_audio_motion_v11_eval" if identity_factored else "lower_face_audio_motion_v1_eval",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(payload["epoch"]),
        "clips": reports,
        "aggregate": {
            "audio_advantage": float(np.mean([row["audio_advantage"] for row in reports])),
            "pca_variance_ratio": float(np.mean([row["pca_variance_ratio"] for row in reports])),
            "audio_motion_rmse": float(np.mean([row["audio_motion"]["all"]["mean_px"] for row in reports])),
            "geometry81_ridge_rmse": float(np.mean([row["predicted_geometry81_ridge"]["all"]["mean_px"] for row in reports])),
            "legacy_audio_geometry81_ridge_rmse": float(np.mean([row["legacy_audio_geometry81_ridge"]["all"]["mean_px"] for row in reports])),
            "zero_motion_rmse": float(np.mean([row["zero_motion"]["all"]["mean_px"] for row in reports])),
        },
    }
    aggregate = summary["aggregate"]
    passing_identities = sum(
        row["gate"]["positive_audio_advantage"]
        and row["gate"]["beats_zero_motion"]
        and row["gate"]["jaw_beats_zero_motion"]
        and row["gate"]["flesh_beats_zero_motion"]
        and row["gate"]["motion_variance_at_least_50pct"]
        for row in reports
    )
    summary["gate"] = {
        "positive_audio_advantage": aggregate["audio_advantage"] > 0.0,
        "beats_zero_motion": aggregate["audio_motion_rmse"] < aggregate["zero_motion_rmse"],
        "beats_legacy_audio_geometry81_ridge": aggregate["audio_motion_rmse"] < aggregate["legacy_audio_geometry81_ridge_rmse"],
        "motion_variance_at_least_50pct": aggregate["pca_variance_ratio"] >= 0.5,
        "passing_identities": int(passing_identities),
        "identity_count": len(reports),
        "identity_pass_rate": float(passing_identities / max(len(reports), 1)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
