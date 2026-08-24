from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class AudioMotionClip:
    clip_id: str
    frame_count: int
    wav2vec_path: Path
    prosody_path: Path
    state_path: Path


def find_unique(root: Path, pattern: str) -> Path:
    matches = list(root.rglob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {pattern} under {root}, got {matches}")
    return matches[0]


def load_state_vector(path: Path) -> np.ndarray:
    payload = np.load(path)
    return np.concatenate(
        [
            payload["lip_geometry81"],
            payload["articulation_anchor_delta3"],
            payload["chin_delta3"],
            payload["jaw_opening_delta"][:, None],
            payload["regional_pca_coefficients"],
        ],
        axis=1,
    ).astype(np.float32)


def compute_state_stats(clips: list[AudioMotionClip]) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(120, dtype=np.float64)
    squared = np.zeros(120, dtype=np.float64)
    count = 0
    for clip in clips:
        values = load_state_vector(clip.state_path).astype(np.float64)
        total += values.sum(axis=0)
        squared += (values * values).sum(axis=0)
        count += len(values)
    mean = total / max(count, 1)
    variance = squared / max(count, 1) - mean * mean
    scale = np.sqrt(np.maximum(variance, 1e-10))
    return mean.astype(np.float32), np.maximum(scale, 1e-5).astype(np.float32)


class AudioMotionSequenceDataset(Dataset):
    def __init__(
        self,
        clip_ids: list[str],
        wav2vec_root: Path,
        prosody_root: Path,
        lower_face_root: Path,
        sequence_length: int = 16,
        sequence_stride: int = 1,
        state_mean: np.ndarray | None = None,
        state_scale: np.ndarray | None = None,
    ) -> None:
        self.sequence_length = int(sequence_length)
        clips = []
        sequence_counts = []
        for clip_id in clip_ids:
            state_path = lower_face_root / clip_id / "lower_face_motion_state_v1.npz"
            wav2vec_path = find_unique(wav2vec_root, f"{clip_id}_c.npy")
            prosody_path = prosody_root / f"{clip_id}_prosody.npy"
            if not state_path.exists() or not prosody_path.exists():
                raise FileNotFoundError(f"Incomplete audio-motion inputs for {clip_id}")
            frame_count = len(load_state_vector(state_path))
            count = max(0, (frame_count - self.sequence_length) // max(1, sequence_stride) + 1)
            if count == 0:
                raise ValueError(f"Clip {clip_id} is shorter than sequence length")
            clips.append(AudioMotionClip(clip_id, frame_count, wav2vec_path, prosody_path, state_path))
            sequence_counts.append(count)
        self.clips = clips
        self.sequence_stride = max(1, int(sequence_stride))
        self.ends = np.cumsum(sequence_counts, dtype=np.int64)
        if state_mean is None or state_scale is None:
            state_mean, state_scale = compute_state_stats(clips)
        self.state_mean = np.asarray(state_mean, dtype=np.float32)
        self.state_scale = np.asarray(state_scale, dtype=np.float32)

    def __len__(self) -> int:
        return int(self.ends[-1])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        clip_index = bisect.bisect_right(self.ends, index)
        local = index - (0 if clip_index == 0 else int(self.ends[clip_index - 1]))
        start = int(local * self.sequence_stride)
        stop = start + self.sequence_length
        clip = self.clips[clip_index]
        state = load_state_vector(clip.state_path)[start:stop]
        wav2vec = np.load(clip.wav2vec_path, mmap_mode="r")
        prosody = np.load(clip.prosody_path, mmap_mode="r")
        video_indices = np.arange(start, stop, dtype=np.float32)
        audio_indices = np.rint(video_indices * 2.0).astype(np.int64)
        audio_indices = np.clip(audio_indices, 0, min(len(wav2vec), len(prosody)) - 1)
        normalized = (state - self.state_mean) / self.state_scale
        return {
            "wav2vec": torch.from_numpy(np.asarray(wav2vec[audio_indices], dtype=np.float32).copy()),
            "prosody": torch.from_numpy(np.asarray(prosody[audio_indices], dtype=np.float32).copy()),
            "target": torch.from_numpy(normalized.astype(np.float32)),
            "clip_id": clip.clip_id,
            "start": start,
        }


__all__ = [
    "AudioMotionClip", "AudioMotionSequenceDataset", "compute_state_stats", "load_state_vector",
]
