from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from .catalog_lnet_v1 import ClipCatalog, ClipCatalogRow


AUDIO_AUTHORITY_MAPPING_VERSION: Final = "lower_face_audio_authority_mapping_v2"
AUDIO_AUTHORITY_MAPPING_FORMULA: Final = (
    "video_frame=floor(audio_index*feature_stride_seconds*fps+0.5);"
    "audio_window=17_unpadded_ordered;geometry=17x80_preserve_repeats;center=81"
)
AUDIO_WINDOW_TOKENS: Final = 17
AUDIO_WINDOW_RADIUS: Final = 8
AUDIO_FEATURE_WIDTH: Final = 768
GEOMETRY_WIDTH: Final = 80
CENTER_GEOMETRY_WIDTH: Final = 81
MINIMUM_AUDIO_ACTIVITY: Final = 0.05


@dataclass(frozen=True, slots=True)
class AuthorityDataV2Error(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class WindowMappingV2:
    clip_id: str
    frame_index: int
    token_indices: tuple[int, ...]
    mapped_video_indices: tuple[int, ...]
    repeat_count: int
    audio_sha256: str
    geometry_sha256: str
    center_geometry_sha256: str
    audio_activity: float
    padded: bool


def _sha256_array(value: NDArray[np.float32]) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def half_up_audio_token_to_video_frame(
    audio_index: int, *, fps: float, feature_stride_seconds: float
) -> int:
    if audio_index < 0 or not math.isfinite(fps) or fps <= 0.0:
        raise AuthorityDataV2Error(reason="mapping_input: invalid audio index or fps")
    if not math.isfinite(feature_stride_seconds) or feature_stride_seconds <= 0.0:
        raise AuthorityDataV2Error(reason="mapping_input: invalid feature stride")
    return math.floor(audio_index * feature_stride_seconds * fps + 0.5)


def mapping_contract_sha256() -> str:
    payload = f"{AUDIO_AUTHORITY_MAPPING_VERSION}|{AUDIO_AUTHORITY_MAPPING_FORMULA}"
    return hashlib.sha256(payload.encode()).hexdigest()


class AuthorityArrayStoreV2:
    """Bounded mutable mmap cache used to materialize immutable authority windows."""

    def __init__(self, catalog: ClipCatalog, cache_size: int = 32) -> None:
        self.catalog = catalog
        self.cache_size = max(1, cache_size)
        self._audio: OrderedDict[str, NDArray[np.floating]] = OrderedDict()
        self._geometry: OrderedDict[str, NDArray[np.floating]] = OrderedDict()

    def _cached(
        self,
        cache: OrderedDict[str, NDArray[np.floating]],
        clip_id: str,
        path: str,
    ) -> NDArray[np.floating]:
        value = cache.get(clip_id)
        if value is None:
            try:
                value = np.load(Path(path), mmap_mode="r", allow_pickle=False)
            except (OSError, ValueError) as error:
                raise AuthorityDataV2Error(reason=f"array_load: {clip_id}: {error}") from error
            cache[clip_id] = value
            while len(cache) > self.cache_size:
                cache.popitem(last=False)
        else:
            cache.move_to_end(clip_id)
        return value

    def materialize(
        self, row: ClipCatalogRow, frame_index: int
    ) -> tuple[WindowMappingV2, NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        capability = row.audio_authority_window_valid_frames
        if frame_index < capability.start or frame_index >= capability.stop:
            raise AuthorityDataV2Error(
                reason=f"capability: {row.clip_id}:{frame_index} outside [{capability.start},{capability.stop})"
            )
        audio_raw = self._cached(self._audio, row.clip_id, row.caches.wav2vec_path)
        geometry_raw = self._cached(self._geometry, row.clip_id, row.caches.geometry_path)
        if audio_raw.ndim != 2 or audio_raw.shape[1] != AUDIO_FEATURE_WIDTH:
            raise AuthorityDataV2Error(reason=f"audio_shape: {row.clip_id}: {audio_raw.shape}")
        if geometry_raw.ndim != 2 or geometry_raw.shape[1] < CENTER_GEOMETRY_WIDTH:
            raise AuthorityDataV2Error(reason=f"geometry_shape: {row.clip_id}: {geometry_raw.shape}")
        center = math.floor((frame_index / row.fps) / self.catalog.feature_stride_seconds + 0.5)
        token_indices = tuple(range(center - AUDIO_WINDOW_RADIUS, center + AUDIO_WINDOW_RADIUS + 1))
        if len(token_indices) != AUDIO_WINDOW_TOKENS or token_indices[0] < 0 or token_indices[-1] >= len(audio_raw):
            raise AuthorityDataV2Error(reason=f"padding: {row.clip_id}:{frame_index}")
        mapped = tuple(
            half_up_audio_token_to_video_frame(
                index, fps=row.fps, feature_stride_seconds=self.catalog.feature_stride_seconds
            )
            for index in token_indices
        )
        if any(index < row.valid_frames.start or index >= row.valid_frames.stop for index in mapped):
            raise AuthorityDataV2Error(reason=f"mapping_overflow: {row.clip_id}:{frame_index}")
        audio = np.asarray(audio_raw[list(token_indices)], dtype=np.float32).copy()
        geometry = np.asarray(geometry_raw[list(mapped), :GEOMETRY_WIDTH], dtype=np.float32).copy()
        center_geometry = np.asarray(geometry_raw[frame_index, :CENTER_GEOMETRY_WIDTH], dtype=np.float32).copy()
        if not np.isfinite(audio).all() or not np.isfinite(geometry).all() or not np.isfinite(center_geometry).all():
            raise AuthorityDataV2Error(reason=f"nonfinite: {row.clip_id}:{frame_index}")
        activity = float(np.abs(np.diff(audio, axis=0)).mean())
        if not math.isfinite(activity) or activity < MINIMUM_AUDIO_ACTIVITY:
            raise AuthorityDataV2Error(reason=f"activity: {row.clip_id}:{frame_index}")
        mapping = WindowMappingV2(
            clip_id=row.clip_id,
            frame_index=frame_index,
            token_indices=token_indices,
            mapped_video_indices=mapped,
            repeat_count=len(mapped) - len(set(mapped)),
            audio_sha256=_sha256_array(audio),
            geometry_sha256=_sha256_array(geometry),
            center_geometry_sha256=_sha256_array(center_geometry),
            audio_activity=activity,
            padded=False,
        )
        return mapping, audio, geometry, center_geometry

    def window(self, row: ClipCatalogRow, frame_index: int) -> WindowMappingV2:
        return self.materialize(row, frame_index)[0]


def build_mapped_window_v2(
    catalog: ClipCatalog, row: ClipCatalogRow, frame_index: int
) -> WindowMappingV2:
    return AuthorityArrayStoreV2(catalog).window(row, frame_index)


__all__ = [
    "AUDIO_AUTHORITY_MAPPING_FORMULA", "AUDIO_AUTHORITY_MAPPING_VERSION",
    "AUDIO_WINDOW_TOKENS", "AuthorityArrayStoreV2", "AuthorityDataV2Error",
    "WindowMappingV2", "build_mapped_window_v2", "half_up_audio_token_to_video_frame",
    "mapping_contract_sha256",
]
