from __future__ import annotations

import json
import subprocess
from pathlib import Path

import librosa
import numpy as np


PROSODY_FEATURE_NAMES = (
    "relative_log_f0",
    "voiced_flag",
    "voiced_probability",
    "relative_log_rms",
)


def load_audio_ffmpeg(
    path: str | Path,
    sample_rate: int = 16000,
    duration_seconds: float | None = None,
) -> np.ndarray:
    command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
    ]
    if duration_seconds is not None and duration_seconds > 0:
        command.extend(["-t", f"{duration_seconds:.8f}"])
    command.extend(
        ["-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"]
    )
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    waveform = np.frombuffer(result.stdout, dtype="<f4").astype(np.float32)
    if len(waveform) == 0:
        raise ValueError(f"No audio decoded from {path}")
    return waveform


def resample_feature_sequence(values: np.ndarray, target_frames: int) -> np.ndarray:
    source = np.asarray(values, dtype=np.float32)
    if source.ndim == 1:
        source = source[:, None]
    if len(source) == target_frames:
        return source.copy()
    if len(source) == 1:
        return np.repeat(source, target_frames, axis=0)
    source_axis = np.linspace(0.0, 1.0, len(source), dtype=np.float64)
    target_axis = np.linspace(0.0, 1.0, target_frames, dtype=np.float64)
    output = np.stack(
        [np.interp(target_axis, source_axis, source[:, index]) for index in range(source.shape[1])],
        axis=1,
    )
    return output.astype(np.float32)


def extract_prosody(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    hop_length: int = 320,
    frame_length: int = 1024,
    target_frames: int | None = None,
) -> tuple[np.ndarray, dict[str, float | int | list[str]]]:
    audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
    f0, voiced_flag, voiced_probability = librosa.pyin(
        audio,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )
    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )[0]
    frame_count = min(len(f0), len(rms))
    f0 = np.asarray(f0[:frame_count], dtype=np.float32)
    voiced = np.asarray(voiced_flag[:frame_count], dtype=np.float32)
    probability = np.nan_to_num(
        np.asarray(voiced_probability[:frame_count], dtype=np.float32),
        nan=0.0,
    )
    valid_f0 = np.isfinite(f0) & (f0 > 0.0) & (voiced > 0.5)
    log_f0 = np.zeros(frame_count, dtype=np.float32)
    if valid_f0.any():
        voiced_log = np.log(np.maximum(f0[valid_f0], 1e-5))
        f0_center = float(np.median(voiced_log))
        log_f0[valid_f0] = voiced_log - f0_center
    else:
        f0_center = 0.0
    log_rms = np.log(np.maximum(rms[:frame_count], 1e-7)).astype(np.float32)
    rms_center = float(np.median(log_rms))
    log_rms -= rms_center
    features = np.stack([log_f0, voiced, probability, log_rms], axis=1)
    raw_frames = len(features)
    if target_frames is not None:
        features = resample_feature_sequence(features, int(target_frames))
    report: dict[str, float | int | list[str]] = {
        "sample_rate": int(sample_rate),
        "hop_length": int(hop_length),
        "frame_length": int(frame_length),
        "raw_frames": int(raw_frames),
        "output_frames": int(len(features)),
        "voiced_fraction": float(np.mean(voiced > 0.5)),
        "log_f0_center": f0_center,
        "log_rms_center": rms_center,
        "feature_names": list(PROSODY_FEATURE_NAMES),
    }
    return features.astype(np.float32), report


def save_prosody_cache(
    output: Path,
    features: np.ndarray,
    report: dict[str, object],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, np.asarray(features, dtype=np.float32))
    output.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


__all__ = [
    "PROSODY_FEATURE_NAMES",
    "extract_prosody",
    "load_audio_ffmpeg",
    "resample_feature_sequence",
    "save_prosody_cache",
]
