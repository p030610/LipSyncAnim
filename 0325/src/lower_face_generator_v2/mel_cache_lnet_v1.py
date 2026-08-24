from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from pose_aware_roi_generator.dataset import _latentsync_melspectrogram

from .preflight_io_lnet_v1 import atomic_write_model
from .preflight_models_lnet_v1 import MEL_CACHE_VERSION, MelEntry, MelSidecar
from .preflight_validate_lnet_v1 import ManifestRow
from .syncnet_mel_lnet_v1 import (
    DEFAULT_HDTF_AUDIO_ROOTS,
    DEFAULT_VOXCELEB2_AUDIO_ROOT,
    SYNCNET_MEL_BINS,
    file_sha256,
    load_syncnet_mel_cache,
    resolve_lnet_syncnet_audio,
)


class MelCacheError(ValueError):
    pass


def _binding(row: ManifestRow, audio_sha256: str) -> str:
    payload = {
        "version": MEL_CACHE_VERSION, "clip_id": row.clip_id, "domain": row.domain,
        "fps": row.fps, "frame_count": row.frame_count, "audio_sha256": audio_sha256,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _paths(cache_dir: Path, row: ManifestRow) -> tuple[Path, Path]:
    path = cache_dir / row.domain / f"{row.clip_id}_syncnet_mel.npy"
    return path, path.with_suffix(".json")


@dataclass(frozen=True, slots=True)
class ReuseRequest:
    row: ManifestRow
    path: Path
    sidecar_path: Path
    audio_sha: str


def _try_reuse(request: ReuseRequest) -> MelEntry | None:
    try:
        sidecar = MelSidecar.model_validate_json(
            request.sidecar_path.read_text(encoding="utf-8"), strict=True
        )
    except (OSError, UnicodeDecodeError, ValidationError):
        return None
    if sidecar.clip_id != request.row.clip_id or sidecar.audio_sha256 != request.audio_sha:
        return None
    if sidecar.row_binding_sha256 != _binding(request.row, request.audio_sha):
        return None
    try:
        mel = load_syncnet_mel_cache(request.path, sidecar.mel_sha256)
    except ValueError:
        return None
    required = math.ceil(request.row.frame_count / request.row.fps * 80.0)
    if tuple(mel.shape) != sidecar.shape or mel.shape[1] < required:
        return None
    return MelEntry(
        clip_id=request.row.clip_id, path=request.path.resolve(), sha256=sidecar.mel_sha256,
        audio_sha256=request.audio_sha, shape=sidecar.shape, reused=True,
    )


def prepare_mel(row: ManifestRow, cache_dir: Path) -> MelEntry:
    try:
        audio_path = resolve_lnet_syncnet_audio(
            row.model_dump(mode="python"), DEFAULT_HDTF_AUDIO_ROOTS, DEFAULT_VOXCELEB2_AUDIO_ROOT
        )
    except ValueError as error:
        raise MelCacheError(str(error)) from error
    audio_sha = file_sha256(audio_path)
    path, sidecar_path = _paths(cache_dir, row)
    reused = _try_reuse(ReuseRequest(row, path, sidecar_path, audio_sha))
    if reused is not None:
        return reused
    mel = np.asarray(_latentsync_melspectrogram(audio_path).numpy(), dtype=np.float32)
    required = math.ceil(row.frame_count / row.fps * 80.0)
    if mel.ndim != 2 or mel.shape[0] != SYNCNET_MEL_BINS or mel.shape[1] < required:
        raise MelCacheError(f"mel_coverage: {row.clip_id}: {mel.shape}, required={required}")
    if not np.isfinite(mel).all():
        raise MelCacheError(f"mel_finite: {row.clip_id}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
    try:
        np.save(temporary, mel, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    mel_sha = file_sha256(path)
    sidecar = MelSidecar(
        version=MEL_CACHE_VERSION, clip_id=row.clip_id,
        row_binding_sha256=_binding(row, audio_sha), audio_path=str(audio_path.resolve()),
        audio_sha256=audio_sha, mel_sha256=mel_sha,
        shape=(int(mel.shape[0]), int(mel.shape[1])),
    )
    atomic_write_model(sidecar_path, sidecar)
    return MelEntry(
        clip_id=row.clip_id, path=path.resolve(), sha256=mel_sha, audio_sha256=audio_sha,
        shape=sidecar.shape, reused=False,
    )
