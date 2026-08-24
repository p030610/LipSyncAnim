from __future__ import annotations

from typing import Any

import numpy as np


def audio_mode(cfg: Any) -> str:
    return str(getattr(getattr(cfg, "ablation", object()), "audio_mode", "fixed")).strip().lower()


def multi_window_contexts(cfg: Any) -> list[int]:
    values = getattr(getattr(cfg, "ablation", object()), "multi_window_contexts", [1, 2, 4])
    contexts = [max(0, int(value)) for value in values]
    return contexts if contexts else [int(cfg.data.context_frames)]


def required_audio_context(cfg: Any) -> int:
    mode = audio_mode(cfg)
    if mode == "fixed":
        needed = int(cfg.data.context_frames)
        return max(needed, int(getattr(cfg.ablation, "index_audio_context", 0)))
    max_context = max(multi_window_contexts(cfg))
    if mode == "speed_aware":
        max_scale = float(getattr(cfg.ablation, "speed_max_scale", 1.75))
        needed = int(np.ceil(max_context * max_scale))
    else:
        needed = max_context
    return max(needed, int(getattr(cfg.ablation, "index_audio_context", 0)))


def compute_speed_stats(audio_seq: np.ndarray) -> tuple[np.ndarray, float]:
    if len(audio_seq) < 2:
        diff_norms = np.zeros((max(len(audio_seq) - 1, 0),), dtype=np.float32)
        return diff_norms, 1.0
    diff_norms = np.linalg.norm(np.diff(audio_seq.astype(np.float32), axis=0), axis=1).astype(np.float32)
    positive = diff_norms[diff_norms > 1e-8]
    median = float(np.median(positive)) if positive.size else 1.0
    return diff_norms, max(median, 1e-6)


def _sample_context_window(
    audio_seq: np.ndarray,
    center_idx: int,
    context: int,
    target_length: int,
) -> np.ndarray:
    if len(audio_seq) == 0:
        raise ValueError("Cannot build an audio window from an empty sequence.")
    context = max(0, int(context))
    target_length = max(1, int(target_length))
    offsets = np.linspace(-context, context, num=target_length)
    indices = np.rint(center_idx + offsets).astype(np.int64)
    indices = np.clip(indices, 0, len(audio_seq) - 1)
    return audio_seq[indices].astype(np.float32, copy=False)


def _speed_scale(
    cfg: Any,
    center_idx: int,
    speed_stats: tuple[np.ndarray, float],
) -> float:
    diff_norms, median_speed = speed_stats
    if diff_norms.size == 0:
        ratio = 1.0
    else:
        radius = max(0, int(getattr(cfg.ablation, "speed_smoothing_radius", 2)))
        left = max(0, center_idx - radius)
        right = min(diff_norms.size, center_idx + radius + 1)
        local_speed = float(diff_norms[left:right].mean()) if right > left else float(diff_norms.mean())
        ratio = local_speed / max(float(median_speed), 1e-6)
    sensitivity = float(getattr(cfg.ablation, "speed_sensitivity", 0.5))
    min_scale = float(getattr(cfg.ablation, "speed_min_scale", 0.5))
    max_scale = float(getattr(cfg.ablation, "speed_max_scale", 1.75))
    mode = str(getattr(cfg.ablation, "speed_scale_mode", "inverse")).strip().lower()
    if mode in {"inverse", "paper_inverse"}:
        # Fast speech (ratio > 1) receives a narrower effective context;
        # slow speech (ratio < 1) receives a wider context.
        scale = 1.0 + sensitivity * (1.0 - ratio)
    elif mode == "direct":
        scale = 1.0 + sensitivity * (ratio - 1.0)
    else:
        raise ValueError(f"Unsupported speed_scale_mode={mode!r}")
    return float(np.clip(scale, min_scale, max_scale))


def build_audio_window(
    audio_seq: np.ndarray,
    center_idx: int,
    cfg: Any,
    speed_stats: tuple[np.ndarray, float] | None = None,
) -> np.ndarray:
    mode = audio_mode(cfg)
    if mode == "fixed":
        context = int(cfg.data.context_frames)
        return _sample_context_window(audio_seq, center_idx, context, 2 * context + 1)

    contexts = multi_window_contexts(cfg)
    max_context = max(contexts)
    target_length = 2 * max_context + 1

    if mode == "multi_window":
        windows = [
            _sample_context_window(audio_seq, center_idx, context, target_length)
            for context in contexts
        ]
        return np.stack(windows, axis=0).astype(np.float32)

    if mode == "speed_aware":
        stats = speed_stats if speed_stats is not None else compute_speed_stats(audio_seq)
        scale = _speed_scale(cfg, center_idx, stats)
        windows = [
            _sample_context_window(audio_seq, center_idx, max(1, int(round(context * scale))), target_length)
            for context in contexts
        ]
        return np.stack(windows, axis=0).astype(np.float32)

    raise ValueError(f"Unsupported ablation.audio_mode={mode!r}")


def build_audio_windows_for_sequence(audio_seq: np.ndarray, cfg: Any) -> np.ndarray:
    stats = compute_speed_stats(audio_seq) if audio_mode(cfg) == "speed_aware" else None
    windows = [
        build_audio_window(audio_seq, center_idx, cfg, speed_stats=stats)
        for center_idx in range(len(audio_seq))
    ]
    return np.stack(windows, axis=0).astype(np.float32)
