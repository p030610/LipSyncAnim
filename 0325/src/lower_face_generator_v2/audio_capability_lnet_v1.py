from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np


AUDIO_CAPABILITY_VERSION: Final = "lower_face_lnet_v1_audio_capability_v1"
AUDIO_CAPABILITY_FORMULA: Final = (
    "center=floor((frame/fps)/feature_stride_seconds+0.5);"
    "window=[center-8,center+8];sequence16=all_frames_window_valid"
)
AUTHORITY_WINDOW_RADIUS: Final = 8
AUTHORITY_SEQUENCE_FRAMES: Final = 16
AUDIO_FEATURE_WIDTH: Final = 768


@dataclass(frozen=True, slots=True)
class IntRange:
    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class AudioFeatureInspection:
    shape: tuple[int, int]
    sha256: str
    stat_sha256: str


@dataclass(frozen=True, slots=True)
class CapabilityInputs:
    frame_count: int
    fps: float
    feature_stride_seconds: float
    audio_length: int


@dataclass(frozen=True, slots=True)
class AudioCapabilities:
    center_valid_frames: IntRange
    authority_window_valid_frames: IntRange
    authority_sequence16_starts: tuple[IntRange, ...]


@dataclass(frozen=True, slots=True)
class AudioCapabilityError(ValueError):
    reason: str

    def __str__(self) -> str:
        return self.reason


def _contiguous_ranges(values: list[int], *, label: str) -> tuple[IntRange, ...]:
    if not values:
        raise AudioCapabilityError(reason=f"audio_{label}: no valid frames")
    ranges: list[IntRange] = []
    begin = values[0]
    previous = begin
    for value in values[1:]:
        if value != previous + 1:
            ranges.append(IntRange(start=begin, stop=previous + 1))
            begin = value
        previous = value
    ranges.append(IntRange(start=begin, stop=previous + 1))
    return tuple(ranges)


def _single_range(values: list[int], *, label: str) -> IntRange:
    ranges = _contiguous_ranges(values, label=label)
    if len(ranges) != 1:
        raise AudioCapabilityError(reason=f"audio_{label}: noncontiguous capability")
    return ranges[0]


def _center(frame: int, inputs: CapabilityInputs) -> int:
    timestamp = frame / inputs.fps
    return math.floor(timestamp / inputs.feature_stride_seconds + 0.5)


def derive_visual_sequence_ranges(frame_count: int, radius: int) -> tuple[IntRange, ...]:
    starts = [
        start
        for start in range(frame_count - AUTHORITY_SEQUENCE_FRAMES + 1)
        if max(0, start - radius)
        + max(0, frame_count - (start + AUTHORITY_SEQUENCE_FRAMES + radius))
        >= 5
    ]
    if not starts:
        raise AudioCapabilityError(reason="clip has no valid sequence16 window with five references")
    return _contiguous_ranges(starts, label="visual_sequence16_starts")


def derive_audio_capabilities(inputs: CapabilityInputs) -> AudioCapabilities:
    if (
        inputs.frame_count < AUTHORITY_SEQUENCE_FRAMES
        or not math.isfinite(inputs.fps)
        or inputs.fps <= 0.0
        or not math.isfinite(inputs.feature_stride_seconds)
        or inputs.feature_stride_seconds <= 0.0
        or inputs.audio_length <= 0
    ):
        raise AudioCapabilityError(reason="audio_capability_input: invalid dimensions or timing")
    centers = tuple(_center(frame, inputs) for frame in range(inputs.frame_count))
    center_values = [frame for frame, center in enumerate(centers) if center < inputs.audio_length]
    window_values = [
        frame
        for frame, center in enumerate(centers)
        if center >= AUTHORITY_WINDOW_RADIUS
        and center + AUTHORITY_WINDOW_RADIUS < inputs.audio_length
    ]
    center_range = _single_range(center_values, label="center_valid_frames")
    window_range = _single_range(window_values, label="authority_window_valid_frames")
    valid_window_frames = set(window_values)
    sequence_values = [
        start
        for start in range(inputs.frame_count - AUTHORITY_SEQUENCE_FRAMES + 1)
        if all(
            frame in valid_window_frames
            for frame in range(start, start + AUTHORITY_SEQUENCE_FRAMES)
        )
    ]
    return AudioCapabilities(
        center_valid_frames=center_range,
        authority_window_valid_frames=window_range,
        authority_sequence16_starts=_contiguous_ranges(
            sequence_values, label="authority_sequence16_starts"
        ),
    )


def inspect_audio_features(path: Path) -> AudioFeatureInspection:
    try:
        values = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise AudioCapabilityError(reason=f"audio_load: {path}: {error}") from error
    if values.ndim != 2 or values.shape[1] != AUDIO_FEATURE_WIDTH:
        raise AudioCapabilityError(reason=f"audio_shape: {values.shape}")
    if not np.issubdtype(values.dtype, np.floating):
        raise AudioCapabilityError(reason=f"audio_dtype: {values.dtype}")
    for start in range(0, len(values), 4096):
        if not np.isfinite(values[start : start + 4096]).all():
            raise AudioCapabilityError(reason="audio_finite")
    stat = path.stat()
    stat_payload = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()
    return AudioFeatureInspection(
        shape=(int(values.shape[0]), int(values.shape[1])),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        stat_sha256=hashlib.sha256(stat_payload).hexdigest(),
    )


def capability_implementation_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def capability_dependency_sha256() -> str:
    payload = json.dumps(
        {"numpy": np.__version__}, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "AUDIO_CAPABILITY_FORMULA",
    "AUDIO_CAPABILITY_VERSION",
    "AudioCapabilities",
    "AudioCapabilityError",
    "AudioFeatureInspection",
    "CapabilityInputs",
    "IntRange",
    "capability_dependency_sha256",
    "capability_implementation_sha256",
    "derive_audio_capabilities",
    "derive_visual_sequence_ranges",
    "inspect_audio_features",
]
