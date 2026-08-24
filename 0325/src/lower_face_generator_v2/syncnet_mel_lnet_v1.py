from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Final

import numpy as np

from pose_aware_roi_generator.dataset import _latentsync_melspectrogram

from .sync_dataset_v4j import resolve_clip_audio


SYNCNET_SAMPLE_RATE: Final = 16000
SYNCNET_HOP_LENGTH: Final = 200
SYNCNET_MEL_BINS: Final = 80
SYNCNET_WINDOW_LENGTH: Final = 52
SYNCNET_MEL_RATE: Final = 80.0
SYNCNET_OFFSETS: Final[dict[str, int]] = {"fixture": 0, "hdtf": 8, "voxceleb2": 4}
DEFAULT_HDTF_AUDIO_ROOTS: Final = (
    Path(r"C:\LipSyncAnim_HDTF_Cache\raw\audio"),
    Path(r"D:\LipSyncAnim_HDTF\raw\audio"),
)
DEFAULT_VOXCELEB2_AUDIO_ROOT: Final = Path(r"C:\LipSyncAnim_VoxCeleb2_Work\audio_16k")


class SyncNetMelError(ValueError):
    pass


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_lnet_syncnet_audio(
    row: dict,
    hdtf_audio_roots: tuple[Path, ...],
    voxceleb2_audio_root: Path,
) -> Path:
    declared = row.get("syncnet_audio_path")
    if isinstance(declared, str) and declared:
        path = Path(declared)
        if not path.is_file():
            raise SyncNetMelError(f"Missing SyncNet source audio for {row.get('clip_id')!r}: {path}")
        return path
    try:
        return resolve_clip_audio(row, hdtf_audio_roots, voxceleb2_audio_root)
    except (FileNotFoundError, ValueError) as error:
        raise SyncNetMelError(str(error)) from error


def build_syncnet_mel_cache(
    row: dict,
    cache_dir: str | Path,
    *,
    hdtf_audio_roots: tuple[Path, ...] = DEFAULT_HDTF_AUDIO_ROOTS,
    voxceleb2_audio_root: Path = DEFAULT_VOXCELEB2_AUDIO_ROOT,
) -> tuple[Path, Path]:
    audio_path = resolve_lnet_syncnet_audio(row, hdtf_audio_roots, voxceleb2_audio_root)
    mel = _latentsync_melspectrogram(audio_path).numpy()
    if mel.ndim != 2 or mel.shape[0] != SYNCNET_MEL_BINS or mel.shape[1] < 1 or not np.isfinite(mel).all():
        raise SyncNetMelError(f"Malformed SyncNet mel derived for {row.get('clip_id')!r}: {mel.shape}")
    path = Path(cache_dir) / str(row["domain"]).lower() / f"{row['clip_id']}_syncnet_mel.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(mel, dtype=np.float32), allow_pickle=False)
    return path.resolve(), audio_path.resolve()


def load_syncnet_mel_cache(path: str | Path, expected_sha256: str) -> np.ndarray:
    resolved = Path(path)
    if not resolved.is_file() or file_sha256(resolved) != expected_sha256:
        raise SyncNetMelError(f"Stale SyncNet mel hash for {resolved}")
    try:
        mel = np.load(resolved, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise SyncNetMelError(f"Malformed SyncNet mel cache {resolved}: {error}") from error
    if mel.ndim != 2 or mel.shape[0] != SYNCNET_MEL_BINS or mel.shape[1] < 1:
        raise SyncNetMelError(f"Malformed SyncNet mel shape for {resolved}: {mel.shape}")
    if not np.issubdtype(mel.dtype, np.floating) or not np.isfinite(mel).all():
        raise SyncNetMelError(f"SyncNet mel must be finite floating point: {resolved}")
    return mel


def crop_syncnet_mel(mel: np.ndarray, start_column: int) -> np.ndarray:
    end = start_column + SYNCNET_WINDOW_LENGTH
    value = np.asarray(mel[:, max(start_column, 0) : max(end, 0)], dtype=np.float32).copy()
    if start_column < 0:
        value = np.concatenate(
            (np.full((SYNCNET_MEL_BINS, -start_column), -4.0, dtype=np.float32), value), axis=1
        )
    if value.shape[1] < SYNCNET_WINDOW_LENGTH:
        value = np.concatenate(
            (
                value,
                np.full((SYNCNET_MEL_BINS, SYNCNET_WINDOW_LENGTH - value.shape[1]), -4.0, dtype=np.float32),
            ),
            axis=1,
        )
    return value[:, :SYNCNET_WINDOW_LENGTH]


__all__ = [
    "DEFAULT_HDTF_AUDIO_ROOTS",
    "DEFAULT_VOXCELEB2_AUDIO_ROOT",
    "SYNCNET_HOP_LENGTH",
    "SYNCNET_MEL_BINS",
    "SYNCNET_MEL_RATE",
    "SYNCNET_OFFSETS",
    "SYNCNET_SAMPLE_RATE",
    "SYNCNET_WINDOW_LENGTH",
    "SyncNetMelError",
    "build_syncnet_mel_cache",
    "crop_syncnet_mel",
    "file_sha256",
    "load_syncnet_mel_cache",
]
