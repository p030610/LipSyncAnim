from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .audio_motion import MOTION_STATE_DIM
from .audio_motion_dataset import find_unique, load_state_vector


@dataclass(frozen=True)
class IdentityFactoredClip:
    clip_id: str
    frame_count: int
    wav2vec_path: Path
    prosody_path: Path
    state_path: Path
    identity_template: np.ndarray
    state: np.ndarray
    wav2vec: np.ndarray
    prosody: np.ndarray


def _low_opening_mask(geometry81: np.ndarray, quantile: float = 0.20) -> np.ndarray:
    points = np.asarray(geometry81, dtype=np.float32)[:, :80].reshape(-1, 40, 2)
    width = np.ptp(points[..., 0], axis=1)
    height = np.ptp(points[..., 1], axis=1)
    opening = height / np.maximum(width, 1e-6)
    mask = opening <= np.quantile(opening, quantile)
    if int(mask.sum()) < 3:
        mask = np.ones(len(points), dtype=bool)
    return mask


def load_identity_template(path: Path) -> np.ndarray:
    payload = np.load(path)
    state = load_state_vector(path)
    if "neutral_frames" in payload.files:
        selected = np.asarray(payload["neutral_frames"], dtype=bool)
        if len(selected) != len(state) or int(selected.sum()) < 3:
            selected = _low_opening_mask(state[:, :81])
    else:
        selected = _low_opening_mask(state[:, :81])
    return np.median(state[selected], axis=0).astype(np.float32)


def build_clips(
    clip_ids: list[str],
    wav2vec_root: Path,
    prosody_root: Path,
    lower_face_root: Path,
) -> list[IdentityFactoredClip]:
    clips = []
    for clip_id in clip_ids:
        state_path = lower_face_root / clip_id / "lower_face_motion_state_v1.npz"
        wav2vec_path = find_unique(wav2vec_root, f"{clip_id}_c.npy")
        prosody_path = prosody_root / f"{clip_id}_prosody.npy"
        if not state_path.exists() or not prosody_path.exists():
            raise FileNotFoundError(f"Incomplete identity-factored inputs for {clip_id}")
        state = load_state_vector(state_path)
        wav2vec = np.load(wav2vec_path, mmap_mode="r")
        prosody = np.load(prosody_path, mmap_mode="r")
        frame_count = min(len(state), (min(len(wav2vec), len(prosody)) + 1) // 2)
        clips.append(
            IdentityFactoredClip(
                clip_id=clip_id,
                frame_count=frame_count,
                wav2vec_path=wav2vec_path,
                prosody_path=prosody_path,
                state_path=state_path,
                identity_template=load_identity_template(state_path),
                state=np.asarray(state[:frame_count], dtype=np.float32),
                wav2vec=np.asarray(
                    wav2vec[: min(len(wav2vec), frame_count * 2)], dtype=np.float32
                ).copy(),
                prosody=np.asarray(
                    prosody[: min(len(prosody), frame_count * 2)], dtype=np.float32
                ).copy(),
            )
        )
    return clips


def compute_factored_stats(
    clips: list[IdentityFactoredClip],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dynamic_values = []
    templates = []
    for clip in clips:
        dynamic_values.append(clip.state - clip.identity_template[None])
        templates.append(clip.identity_template)
    dynamic = np.concatenate(dynamic_values, axis=0).astype(np.float64)
    identity = np.stack(templates).astype(np.float64)
    dynamic_mean = dynamic.mean(axis=0)
    dynamic_scale = np.maximum(dynamic.std(axis=0), 1e-5)
    identity_mean = identity.mean(axis=0)
    identity_scale = np.maximum(identity.std(axis=0), 1e-5)
    return tuple(
        value.astype(np.float32)
        for value in (dynamic_mean, dynamic_scale, identity_mean, identity_scale)
    )


class IdentityFactoredAudioMotionDataset(Dataset):
    def __init__(
        self,
        clip_ids: list[str],
        wav2vec_root: Path,
        prosody_root: Path,
        lower_face_root: Path,
        sequence_length: int = 16,
        sequence_stride: int = 1,
        dynamic_mean: np.ndarray | None = None,
        dynamic_scale: np.ndarray | None = None,
        identity_mean: np.ndarray | None = None,
        identity_scale: np.ndarray | None = None,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self.sequence_stride = max(1, int(sequence_stride))
        self.clips = build_clips(
            clip_ids, wav2vec_root, prosody_root, lower_face_root
        )
        counts = []
        for clip in self.clips:
            count = max(
                0,
                (clip.frame_count - self.sequence_length) // self.sequence_stride + 1,
            )
            if count == 0:
                raise ValueError(f"Clip {clip.clip_id} is shorter than sequence length")
            counts.append(count)
        self.ends = np.cumsum(counts, dtype=np.int64)
        provided = (dynamic_mean, dynamic_scale, identity_mean, identity_scale)
        if any(value is None for value in provided):
            dynamic_mean, dynamic_scale, identity_mean, identity_scale = (
                compute_factored_stats(self.clips)
            )
        self.dynamic_mean = np.asarray(dynamic_mean, dtype=np.float32)
        self.dynamic_scale = np.asarray(dynamic_scale, dtype=np.float32)
        self.identity_mean = np.asarray(identity_mean, dtype=np.float32)
        self.identity_scale = np.asarray(identity_scale, dtype=np.float32)
        for name in (
            "dynamic_mean",
            "dynamic_scale",
            "identity_mean",
            "identity_scale",
        ):
            if getattr(self, name).shape != (MOTION_STATE_DIM,):
                raise ValueError(f"{name} must have shape ({MOTION_STATE_DIM},)")

    def __len__(self) -> int:
        return int(self.ends[-1])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        clip_index = bisect.bisect_right(self.ends, index)
        local = index - (0 if clip_index == 0 else int(self.ends[clip_index - 1]))
        start = int(local * self.sequence_stride)
        stop = start + self.sequence_length
        clip = self.clips[clip_index]
        state = clip.state[start:stop]
        dynamic = state - clip.identity_template[None]
        target = (dynamic - self.dynamic_mean) / self.dynamic_scale
        identity = (clip.identity_template - self.identity_mean) / self.identity_scale
        identity = np.clip(identity, -5.0, 5.0)
        audio_indices = np.arange(start, stop, dtype=np.int64) * 2
        audio_indices = np.clip(
            audio_indices, 0, min(len(clip.wav2vec), len(clip.prosody)) - 1
        )
        return {
            "wav2vec": torch.from_numpy(
                np.asarray(clip.wav2vec[audio_indices], dtype=np.float32).copy()
            ),
            "prosody": torch.from_numpy(
                np.asarray(clip.prosody[audio_indices], dtype=np.float32).copy()
            ),
            "identity": torch.from_numpy(identity.astype(np.float32)),
            "identity_raw": torch.from_numpy(clip.identity_template.copy()),
            "target": torch.from_numpy(target.astype(np.float32)),
            "clip_id": clip.clip_id,
            "start": start,
        }


__all__ = [
    "IdentityFactoredAudioMotionDataset",
    "IdentityFactoredClip",
    "build_clips",
    "compute_factored_stats",
    "load_identity_template",
]
