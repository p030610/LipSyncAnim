from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from .audio_capability_lnet_v1 import AudioCapabilityError, inspect_audio_features
from .catalog_lnet_v1 import ClipCatalogRow
from .mask_cache_v5 import MASK_CACHE_V5_BINARY_NAMES, MASK_CACHE_V5_VERSION
from .preflight_io_lnet_v1 import combined_sha256
from .preflight_models_lnet_v1 import RowEvidence
from .syncnet_mel_lnet_v1 import file_sha256


class ManifestRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", strict=True)
    domain: str
    identity: str
    clip_id: str
    split: str
    frame_count: int = Field(ge=1)
    fps: float = Field(gt=0, allow_inf_nan=False)
    root: str
    lower_face_points: str
    geometry81: str
    audio_features: str
    mask_cache_v5: str
    mask_cache_chunk_frames_v5: int = Field(gt=0)
    syncnet_audio_path: str | None = None
    version: str
    version_v5: str
    mask_cache_format_v5: str
    source_pairing_v5: str


class RowValidationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class TensorSpec:
    path: Path
    expected_tail: tuple[int, ...]
    frames: int
    name: str


def _tensor_hash(spec: TensorSpec) -> str:
    try:
        value = np.load(spec.path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise RowValidationError(f"{spec.name}_load: {spec.path}: {error}") from error
    if (
        value.ndim != len(spec.expected_tail) + 1
        or value.shape[0] != spec.frames
        or value.shape[1:] != spec.expected_tail
    ):
        raise RowValidationError(f"{spec.name}_shape: {value.shape}")
    if not np.issubdtype(value.dtype, np.floating):
        raise RowValidationError(f"{spec.name}_dtype: {value.dtype}")
    for start in range(0, spec.frames, 4096):
        if not np.isfinite(value[start : start + 4096]).all():
            raise RowValidationError(f"{spec.name}_finite")
    return file_sha256(spec.path)


def _audio_hash(row: ManifestRow, stride: float) -> str:
    del stride
    try:
        return inspect_audio_features(Path(row.audio_features)).sha256
    except AudioCapabilityError as error:
        raise RowValidationError(str(error)) from error


def _image_hash(row: ManifestRow) -> str:
    entries: list[tuple[str, str]] = []
    crops = Path(row.root) / "crops"
    for frame in range(row.frame_count):
        name = f"{row.clip_id}_f{frame:06d}.jpg"
        path = crops / name
        try:
            with Image.open(path) as image:
                shape = (image.height, image.width, len(image.getbands()))
                if shape != (256, 320, 3) or image.mode != "RGB":
                    raise RowValidationError(f"image_shape: {path}: {shape}/{image.mode}")
                image.verify()
        except (OSError, UnidentifiedImageError) as error:
            raise RowValidationError(f"image_missing_or_corrupt: {path}: {error}") from error
        entries.append((name, file_sha256(path)))
    return combined_sha256(entries)


def _mask_hash(row: ManifestRow) -> str:
    entries: list[tuple[str, str]] = []
    root = Path(row.mask_cache_v5)
    chunk_count = math.ceil(row.frame_count / row.mask_cache_chunk_frames_v5)
    covered = 0
    for chunk_index in range(chunk_count):
        path = root / f"chunk_{chunk_index:06d}.npz"
        try:
            with np.load(path, allow_pickle=False) as payload:
                count = min(row.mask_cache_chunk_frames_v5, row.frame_count - covered)
                expected_packed = (count, len(MASK_CACHE_V5_BINARY_NAMES), 256, 40)
                if str(payload["version"].item()) != MASK_CACHE_V5_VERSION:
                    raise RowValidationError(f"mask_version: {path}")
                if tuple(str(value) for value in payload["binary_mask_names"]) != MASK_CACHE_V5_BINARY_NAMES:
                    raise RowValidationError(f"mask_names: {path}")
                if payload["packed_masks"].shape != expected_packed or payload["packed_masks"].dtype != np.uint8:
                    raise RowValidationError(f"mask_shape: {path}: {payload['packed_masks'].shape}")
                if payload["alpha_target_u8"].shape != (count, 256, 320):
                    raise RowValidationError(f"alpha_shape: {path}")
                if payload["alpha_target_u8"].dtype != np.uint8:
                    raise RowValidationError(f"alpha_dtype: {path}")
                if int(payload["image_height"].item()) != 256 or int(payload["image_width"].item()) != 320:
                    raise RowValidationError(f"mask_image_shape: {path}")
                if int(payload["target_frame_start"].item()) != covered:
                    raise RowValidationError(f"mask_frame_start: {path}")
                indices = np.asarray(payload["source_frame_indices"], dtype=np.int64)
                if not np.array_equal(indices, np.arange(covered, covered + count)):
                    raise RowValidationError(f"mask_frame_coverage: {path}")
                points = np.asarray(payload["target_points_px"])
                if (
                    points.shape != (count, 93, 2)
                    or not np.issubdtype(points.dtype, np.floating)
                    or not np.isfinite(points).all()
                ):
                    raise RowValidationError(f"mask_points: {path}")
                unpacked = np.unpackbits(payload["packed_masks"], axis=-1, count=320, bitorder="little")
                for name in ("target_lip_support", "edit_union", "direct_rgb_ownership"):
                    index = MASK_CACHE_V5_BINARY_NAMES.index(name)
                    if not unpacked[:, index].reshape(count, -1).any(axis=1).all():
                        raise RowValidationError(f"mask_support_empty: {path}: {name}")
        except (OSError, KeyError, ValueError) as error:
            if isinstance(error, RowValidationError):
                raise
            raise RowValidationError(f"mask_load: {path}: {error}") from error
        entries.append((path.name, file_sha256(path)))
        covered += count
    extras = list(root.glob(f"chunk_{chunk_count:06d}.npz"))
    if covered != row.frame_count or extras:
        raise RowValidationError(f"mask_frame_coverage: {row.clip_id}")
    return combined_sha256(entries)


def validate_row(catalog: ClipCatalogRow, row: ManifestRow, stride: float) -> RowEvidence:
    if (
        row.version != "lower_face_completion_dataset_v2"
        or row.version_v5 != catalog.caches.mask_stage
        or row.mask_cache_format_v5 != catalog.caches.mask_format
        or row.source_pairing_v5 != "same_frame_reconstruction"
    ):
        raise RowValidationError("cache_contract")
    expected = (
        catalog.domain, catalog.identity, catalog.clip_id, catalog.split, catalog.frame_count,
        catalog.caches.crop_root, catalog.caches.points_path, catalog.caches.geometry_path,
        catalog.caches.wav2vec_path, catalog.caches.mask_root,
    )
    actual = (
        row.domain, row.identity, row.clip_id, row.split, row.frame_count, row.root,
        row.lower_face_points, row.geometry81, row.audio_features, row.mask_cache_v5,
    )
    if actual != expected:
        raise RowValidationError("catalog_manifest_binding")
    initial_stat = row_stat_sha256(row)
    try:
        audio = inspect_audio_features(Path(row.audio_features))
    except AudioCapabilityError as error:
        raise RowValidationError(str(error)) from error
    if (
        audio.shape,
        audio.sha256,
        audio.stat_sha256,
    ) != (
        catalog.audio_features.shape,
        catalog.audio_features.sha256,
        catalog.audio_features.stat_sha256,
    ):
        raise RowValidationError("audio_catalog_provenance")
    tensor_entries = [
        ("points", _tensor_hash(TensorSpec(Path(row.lower_face_points), (93, 2), row.frame_count, "points"))),
        ("geometry", _tensor_hash(TensorSpec(Path(row.geometry81), (81,), row.frame_count, "geometry"))),
        ("audio", audio.sha256),
    ]
    tensor_hash = combined_sha256(tensor_entries)
    image_hash = _image_hash(row)
    mask_hash = _mask_hash(row)
    content_hash = combined_sha256([
        ("tensor", tensor_hash), ("image", image_hash), ("mask", mask_hash)
    ])
    final_stat = row_stat_sha256(row)
    if initial_stat != final_stat:
        raise RowValidationError("row_changed_during_validation")
    return RowEvidence(
        clip_id=row.clip_id, split=catalog.split, domain=catalog.domain, identity=row.identity,
        frame_count=row.frame_count, content_sha256=content_hash, image_sha256=image_hash,
        mask_sha256=mask_hash, tensor_sha256=tensor_hash, audio_sha256=audio.sha256,
        audio_shape=audio.shape, audio_stat_sha256=audio.stat_sha256,
        audio_center_valid_frames=catalog.audio_center_valid_frames,
        audio_authority_window_valid_frames=catalog.audio_authority_window_valid_frames,
        audio_authority_sequence16_starts=catalog.audio_authority_sequence16_starts,
        stat_sha256=final_stat,
    )


def row_stat_sha256(row: ManifestRow) -> str:
    paths = [Path(row.lower_face_points), Path(row.geometry81), Path(row.audio_features)]
    crops = Path(row.root) / "crops"
    paths.extend(crops / f"{row.clip_id}_f{frame:06d}.jpg" for frame in range(row.frame_count))
    mask_root = Path(row.mask_cache_v5)
    chunk_count = math.ceil(row.frame_count / row.mask_cache_chunk_frames_v5)
    paths.extend(mask_root / f"chunk_{index:06d}.npz" for index in range(chunk_count))
    entries: list[tuple[str, str]] = []
    try:
        for path in paths:
            stat = path.stat()
            entries.append((str(path.resolve()), f"{stat.st_size}:{stat.st_mtime_ns}"))
    except OSError as error:
        raise RowValidationError(f"row_stat: {path}: {error}") from error
    return combined_sha256(entries)
