from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


def normalize_audio_id(stem: str) -> str:
    stem = stem[:-2] if stem.endswith("_c") else stem
    return re.sub(r"\d+", lambda m: str(int(m.group(0))), stem)


def load_noise_hold_segments(marker_path: Path, audio_path: Path) -> list[tuple[int, int]]:
    raw = json.loads(marker_path.read_text(encoding="utf-8"))
    audio_id = normalize_audio_id(audio_path.stem)
    selected: dict[str, object] | None = None
    for payload in raw.values():
        if normalize_audio_id(str(payload.get("audio_id", ""))) == audio_id:
            selected = payload
            break
        if normalize_audio_id(str(payload.get("normalized_audio_id", ""))) == audio_id:
            selected = payload
            break
    if selected is None:
        return []
    segments = []
    for seg in selected.get("segments", []):
        start = int(seg.get("feature_start", 0))
        end = int(seg.get("feature_end_exclusive", start))
        if end > start:
            segments.append((start, end))
    return segments


def apply_hold_segments_to_sequence(seq: np.ndarray, segments: list[tuple[int, int]]) -> np.ndarray:
    if seq.ndim < 1:
        return seq
    out = np.array(seq, copy=True)
    total = int(out.shape[0])
    for start, end in segments:
        start = max(0, min(total, int(start)))
        end = max(start, min(total, int(end)))
        if start >= total or end <= start:
            continue
        anchor_idx = max(0, start - 1)
        anchor = np.array(out[anchor_idx], copy=True)
        out[start:end] = anchor
    return out
