from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from stage1_0319.audio_windows import build_audio_window, compute_speed_stats


@dataclass(frozen=True)
class AudioWindowSpec:
    feature_dim: int = 768
    video_to_audio_scale: float = 1.6666667
    contexts: tuple[int, ...] = (1, 2, 3)
    speed_aware: bool = True
    speed_sensitivity: float = 1.0
    speed_min_scale: float = 0.5
    speed_max_scale: float = 1.75
    speed_smoothing_radius: int = 3

    @property
    def window_size(self) -> int:
        return 2 * max(self.contexts) + 1


def parse_audio_contexts(value: str | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if isinstance(value, str):
        contexts = tuple(int(token.strip()) for token in value.split(",") if token.strip())
    else:
        contexts = tuple(int(token) for token in value)
    if not contexts or any(context < 0 for context in contexts):
        raise ValueError(f"audio contexts must contain non-negative integers, got {value!r}")
    return contexts


def resolve_wav2vec_feature_path(feature_root: str | Path, video_id: str) -> Path:
    root = Path(feature_root)
    speaker = video_id.split("_", 1)[0].upper()
    speaker_dir = root / f"{speaker}_16khz"
    candidates = [speaker_dir / f"{video_id}_c.npy"]

    if "_" in video_id:
        prefix, suffix = video_id.rsplit("_", 1)
        if suffix.isdigit():
            candidates.extend(
                [
                    speaker_dir / f"{prefix}_{int(suffix)}_c.npy",
                    speaker_dir / f"{prefix}_{int(suffix):03d}_c.npy",
                ]
            )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No wav2vec layer-6 feature for video_id={video_id!r} under {speaker_dir}"
    )


def load_wav2vec_features(path: str | Path, feature_dim: int = 768) -> np.ndarray:
    features = np.load(Path(path)).astype(np.float32)
    if features.ndim != 2 or features.shape[1] != int(feature_dim):
        raise ValueError(
            f"Expected wav2vec features [T, {feature_dim}], got {features.shape} from {path}"
        )
    if len(features) == 0:
        raise ValueError(f"Empty wav2vec feature sequence: {path}")
    return features


def _stage1_config(spec: AudioWindowSpec) -> SimpleNamespace:
    mode = "speed_aware" if spec.speed_aware else "multi_window"
    return SimpleNamespace(
        data=SimpleNamespace(context_frames=max(spec.contexts)),
        ablation=SimpleNamespace(
            audio_mode=mode,
            multi_window_contexts=list(spec.contexts),
            index_audio_context=max(spec.contexts),
            speed_sensitivity=spec.speed_sensitivity,
            speed_min_scale=spec.speed_min_scale,
            speed_max_scale=spec.speed_max_scale,
            speed_scale_mode="inverse",
            speed_smoothing_radius=spec.speed_smoothing_radius,
        ),
    )


def build_wav2vec_window(
    features: np.ndarray,
    frame_idx: int,
    spec: AudioWindowSpec,
    speed_stats: tuple[np.ndarray, float] | None = None,
) -> tuple[np.ndarray, int]:
    if features.ndim != 2 or features.shape[1] != spec.feature_dim:
        raise ValueError(
            f"Expected features [T, {spec.feature_dim}], got {features.shape}"
        )
    center_idx = int(round(float(frame_idx) * spec.video_to_audio_scale))
    center_idx = int(np.clip(center_idx, 0, len(features) - 1))
    stats = speed_stats
    if spec.speed_aware and stats is None:
        stats = compute_speed_stats(features)
    window = build_audio_window(
        features,
        center_idx,
        _stage1_config(spec),
        speed_stats=stats,
    )
    expected = (len(spec.contexts), spec.window_size, spec.feature_dim)
    if window.shape != expected:
        raise RuntimeError(f"Audio window shape mismatch: expected {expected}, got {window.shape}")
    return np.asarray(window, dtype=np.float32), center_idx


def build_wav2vec_windows_for_frames(
    features: np.ndarray,
    frame_indices: np.ndarray,
    spec: AudioWindowSpec,
) -> tuple[np.ndarray, np.ndarray]:
    stats = compute_speed_stats(features) if spec.speed_aware else None
    windows: list[np.ndarray] = []
    centers: list[int] = []
    for frame_idx in np.asarray(frame_indices, dtype=np.int64).tolist():
        window, center = build_wav2vec_window(features, int(frame_idx), spec, speed_stats=stats)
        windows.append(window)
        centers.append(center)
    return np.stack(windows).astype(np.float32), np.asarray(centers, dtype=np.int64)
