from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .audio_capability_lnet_v1 import (
    AUDIO_CAPABILITY_FORMULA,
    AUDIO_CAPABILITY_VERSION,
    AudioCapabilityError,
    CapabilityInputs,
    capability_dependency_sha256,
    capability_implementation_sha256,
    derive_audio_capabilities,
    derive_visual_sequence_ranges,
    inspect_audio_features,
)
from .catalog_models_lnet_v1 import (
    AudioFeatureProvenance,
    CacheIdentities,
    ClipCatalog,
    ClipCatalogRow,
    Domain,
    FrameRange,
    LNET_V1_CATALOG_VERSION,
    MelProvenance,
    Sha256,
    Split,
)


class _ManifestRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", strict=True)
    version: Literal["lower_face_completion_dataset_v2"]
    version_v5: Literal["lower_face_mask_cache_v5_2"]
    mask_cache_format_v5: str
    domain: Domain
    identity: Annotated[str, Field(min_length=1, strict=True)]
    clip_id: Annotated[str, Field(min_length=1, strict=True)]
    split: Split
    frame_count: Annotated[int, Field(ge=16, strict=True)]
    fps: Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)]
    root: str
    lower_face_points: str
    geometry81: str
    audio_features: str
    mask_cache_v5: str
    syncnet_mel_path: str | None = None
    syncnet_mel_sha256: Sha256 | None = None
    syncnet_mel_shape: tuple[int, int] | None = None
    syncnet_audio_path: str | None = None


@dataclass(frozen=True, slots=True)
class CatalogBuildConfig:
    manifest: Path
    output: Path
    feature_stride_seconds: float = 0.02
    reference_temporal_radius: int = 8


@dataclass(frozen=True, slots=True)
class CatalogError(ValueError):
    reason: str

    def __str__(self) -> str:
        return self.reason


def _parse_manifest(path: Path) -> tuple[_ManifestRow, ...]:
    try:
        encoded_rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
        rows = tuple(_ManifestRow.model_validate_json(line, strict=True) for line in encoded_rows)
    except (OSError, UnicodeDecodeError, ValidationError) as error:
        raise CatalogError(reason=f"malformed manifest {path}: {error}") from error
    if not rows:
        raise CatalogError(reason=f"malformed manifest {path}: no accepted clips")
    return rows


def _canonical_hash(encoded: str) -> str:
    return hashlib.sha256(encoded.encode()).hexdigest()


def _build_clip_catalog(config: CatalogBuildConfig) -> ClipCatalog:
    rows = _parse_manifest(config.manifest.resolve())
    pools: dict[tuple[Split, Domain], set[str]] = {}
    identity_splits: dict[str, set[Split]] = {}
    for row in rows:
        pools.setdefault((row.split, row.domain), set()).add(row.identity)
        identity_splits.setdefault(row.identity, set()).add(row.split)
    if any(len(splits) != 1 for splits in identity_splits.values()):
        raise CatalogError(reason="catalog identity leakage across splits")
    clips: list[ClipCatalogRow] = []
    for row in rows:
        sequence_ranges = derive_visual_sequence_ranges(row.frame_count, config.reference_temporal_radius)
        inspection = inspect_audio_features(Path(row.audio_features))
        capabilities = derive_audio_capabilities(CapabilityInputs(
            frame_count=row.frame_count,
            fps=float(row.fps),
            feature_stride_seconds=float(config.feature_stride_seconds),
            audio_length=inspection.shape[0],
        ))
        cache_payload = {
            "crop_root": row.root,
            "points_path": row.lower_face_points,
            "geometry_path": row.geometry81,
            "wav2vec_path": row.audio_features,
            "mask_root": row.mask_cache_v5,
            "mask_format": row.mask_cache_format_v5,
            "mask_stage": row.version_v5,
        }
        mel_declared = all(
            value is not None
            for value in (row.syncnet_mel_path, row.syncnet_mel_sha256, row.syncnet_mel_shape)
        )
        clips.append(ClipCatalogRow(
            split=row.split, domain=row.domain, identity=row.identity, clip_id=row.clip_id,
            fps=float(row.fps), frame_count=row.frame_count,
            valid_frames=FrameRange(start=0, stop=row.frame_count),
            valid_sequence16_starts=tuple(
                FrameRange(start=item.start, stop=item.stop) for item in sequence_ranges
            ),
            audio_center_valid_frames=FrameRange(
                start=capabilities.center_valid_frames.start,
                stop=capabilities.center_valid_frames.stop,
            ),
            audio_authority_window_valid_frames=FrameRange(
                start=capabilities.authority_window_valid_frames.start,
                stop=capabilities.authority_window_valid_frames.stop,
            ),
            audio_authority_sequence16_starts=tuple(
                FrameRange(start=item.start, stop=item.stop)
                for item in capabilities.authority_sequence16_starts
            ),
            reference_candidates=FrameRange(start=0, stop=row.frame_count),
            counterfactual_selector="same_split_domain_different_identity",
            counterfactual_candidate_count=len(pools[(row.split, row.domain)] - {row.identity}),
            caches=CacheIdentities(
                **cache_payload,
                identity_sha256=_canonical_hash(
                    json.dumps(cache_payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
                ),
            ),
            audio_features=AudioFeatureProvenance(
                shape=inspection.shape,
                sha256=inspection.sha256,
                stat_sha256=inspection.stat_sha256,
            ),
            mel=MelProvenance(
                status="declared" if mel_declared else "missing", path=row.syncnet_mel_path,
                sha256=row.syncnet_mel_sha256, shape=row.syncnet_mel_shape,
                audio_path=row.syncnet_audio_path,
            ),
        ))
    manifest_path = config.manifest.resolve()
    body = {
        "version": LNET_V1_CATALOG_VERSION,
        "manifest_path": str(manifest_path),
        "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "feature_stride_seconds": float(config.feature_stride_seconds),
        "reference_temporal_radius": config.reference_temporal_radius,
        "audio_capability_version": AUDIO_CAPABILITY_VERSION,
        "audio_capability_formula": AUDIO_CAPABILITY_FORMULA,
        "audio_capability_implementation_sha256": capability_implementation_sha256(),
        "audio_capability_dependency_sha256": capability_dependency_sha256(),
        "clips": [row.model_dump(mode="json") for row in clips],
    }
    catalog = ClipCatalog(
        version=LNET_V1_CATALOG_VERSION,
        catalog_sha256=_canonical_hash(
            json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
        ),
        manifest_path=str(manifest_path),
        source_manifest_sha256=body["source_manifest_sha256"],
        feature_stride_seconds=float(config.feature_stride_seconds),
        reference_temporal_radius=config.reference_temporal_radius,
        audio_capability_version=AUDIO_CAPABILITY_VERSION,
        audio_capability_formula=AUDIO_CAPABILITY_FORMULA,
        audio_capability_implementation_sha256=body["audio_capability_implementation_sha256"],
        audio_capability_dependency_sha256=body["audio_capability_dependency_sha256"],
        clips=tuple(clips),
    )
    config.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = config.output.with_name(f".{config.output.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(catalog.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, config.output)
    finally:
        temporary.unlink(missing_ok=True)
    return catalog


def build_clip_catalog(config: CatalogBuildConfig) -> ClipCatalog:
    try:
        return _build_clip_catalog(config)
    except (AudioCapabilityError, ValidationError) as error:
        raise CatalogError(reason=f"malformed catalog input: {error}") from error


def load_clip_catalog(manifest: str | Path, index: str | Path) -> ClipCatalog:
    try:
        catalog = ClipCatalog.model_validate_json(Path(index).read_text(encoding="utf-8"), strict=True)
    except (OSError, UnicodeDecodeError, ValidationError) as error:
        raise CatalogError(reason=f"malformed catalog {index}: {error}") from error
    manifest_path = Path(manifest).resolve()
    if Path(catalog.manifest_path) != manifest_path:
        raise CatalogError(reason="catalog source manifest path is stale")
    if catalog.source_manifest_sha256 != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        raise CatalogError(reason="catalog source manifest hash is stale")
    body = catalog.model_dump(mode="json", exclude={"catalog_sha256"})
    if catalog.catalog_sha256 != _canonical_hash(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    ):
        raise CatalogError(reason="catalog hash is stale")
    for row in catalog.clips:
        try:
            inspection = inspect_audio_features(Path(row.caches.wav2vec_path))
        except AudioCapabilityError as error:
            raise CatalogError(reason=str(error)) from error
        if (
            inspection.shape,
            inspection.sha256,
            inspection.stat_sha256,
        ) != (
            row.audio_features.shape,
            row.audio_features.sha256,
            row.audio_features.stat_sha256,
        ):
            raise CatalogError(reason=f"audio provenance is stale: {row.clip_id}")
    return catalog


__all__ = [
    "AudioFeatureProvenance", "CatalogBuildConfig", "CatalogError", "ClipCatalog", "ClipCatalogRow", "Domain",
    "FrameRange", "LNET_V1_CATALOG_VERSION", "Split", "build_clip_catalog", "load_clip_catalog",
]
