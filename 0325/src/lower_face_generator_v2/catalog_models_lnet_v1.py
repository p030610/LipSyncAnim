from __future__ import annotations

from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from .audio_capability_lnet_v1 import (
    CapabilityInputs,
    capability_dependency_sha256,
    capability_implementation_sha256,
    derive_audio_capabilities,
)


LNET_V1_CATALOG_VERSION: Final = "lower_face_lnet_v1_index_v4"
Split = Literal["train", "val", "test"]
Domain = Literal["hdtf", "voxceleb2", "fixture"]
MelStatus = Literal["missing", "declared"]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$", strict=True)]


def _invalid(message: str) -> PydanticCustomError:
    return PydanticCustomError("catalog_contract", message)


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class FrameRange(_FrozenModel):
    start: Annotated[int, Field(ge=0, strict=True)]
    stop: Annotated[int, Field(gt=0, strict=True)]

    @model_validator(mode="after")
    def require_ordered_range(self) -> FrameRange:
        if self.stop <= self.start:
            raise _invalid("range stop must be greater than start")
        return self


class CacheIdentities(_FrozenModel):
    crop_root: str
    points_path: str
    geometry_path: str
    wav2vec_path: str
    mask_root: str
    mask_format: str
    mask_stage: str
    identity_sha256: Sha256


class AudioFeatureProvenance(_FrozenModel):
    shape: tuple[Annotated[int, Field(gt=0, strict=True)], Literal[768]]
    sha256: Sha256
    stat_sha256: Sha256


class MelProvenance(_FrozenModel):
    status: MelStatus
    path: str | None
    sha256: Sha256 | None
    shape: tuple[int, int] | None
    audio_path: str | None

    @model_validator(mode="after")
    def require_status_payload(self) -> MelProvenance:
        declared = self.status == "declared"
        if declared != all(value is not None for value in (self.path, self.sha256, self.shape)):
            raise _invalid("declared mel status requires path, hash, and shape")
        return self


class ClipCatalogRow(_FrozenModel):
    split: Split
    domain: Domain
    identity: Annotated[str, Field(min_length=1, strict=True)]
    clip_id: Annotated[str, Field(min_length=1, strict=True)]
    fps: Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)]
    frame_count: Annotated[int, Field(ge=16, strict=True)]
    valid_frames: FrameRange
    valid_sequence16_starts: tuple[FrameRange, ...]
    audio_center_valid_frames: FrameRange
    audio_authority_window_valid_frames: FrameRange
    audio_authority_sequence16_starts: tuple[FrameRange, ...]
    reference_candidates: FrameRange
    counterfactual_selector: Literal["same_split_domain_different_identity"]
    counterfactual_candidate_count: Annotated[int, Field(ge=0, strict=True)]
    caches: CacheIdentities
    audio_features: AudioFeatureProvenance
    mel: MelProvenance

    @model_validator(mode="after")
    def require_ranges_within_clip(self) -> ClipCatalogRow:
        if self.valid_frames != FrameRange(start=0, stop=self.frame_count):
            raise _invalid("valid frame range must cover the accepted clip")
        if self.reference_candidates != self.valid_frames:
            raise _invalid("reference candidate range must match valid frames")
        if any(item.stop > self.frame_count - 15 for item in self.valid_sequence16_starts):
            raise _invalid("sequence range exceeds clip")
        if self.audio_center_valid_frames.stop > self.valid_frames.stop:
            raise _invalid("audio center capability exceeds visual validity")
        if self.audio_authority_window_valid_frames.stop > self.valid_frames.stop:
            raise _invalid("audio authority capability exceeds visual validity")
        if any(item.stop > self.frame_count - 15 for item in self.audio_authority_sequence16_starts):
            raise _invalid("audio authority sequence capability exceeds visual validity")
        return self


class ClipCatalog(_FrozenModel):
    version: Literal["lower_face_lnet_v1_index_v4"]
    catalog_sha256: Sha256
    manifest_path: str
    source_manifest_sha256: Sha256
    feature_stride_seconds: Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)]
    reference_temporal_radius: Annotated[int, Field(ge=0, strict=True)]
    audio_capability_version: Literal["lower_face_lnet_v1_audio_capability_v1"]
    audio_capability_formula: Literal[
        "center=floor((frame/fps)/feature_stride_seconds+0.5);window=[center-8,center+8];sequence16=all_frames_window_valid"
    ]
    audio_capability_implementation_sha256: Sha256
    audio_capability_dependency_sha256: Sha256
    clips: tuple[ClipCatalogRow, ...]

    @model_validator(mode="after")
    def require_unique_partition(self) -> ClipCatalog:
        clip_ids = [row.clip_id for row in self.clips]
        if not clip_ids or len(clip_ids) != len(set(clip_ids)):
            raise _invalid("catalog clip IDs must be non-empty and unique")
        identity_splits: dict[str, set[Split]] = {}
        for row in self.clips:
            identity_splits.setdefault(row.identity, set()).add(row.split)
        if any(len(splits) != 1 for splits in identity_splits.values()):
            raise _invalid("catalog identity leakage across splits")
        if self.audio_capability_implementation_sha256 != capability_implementation_sha256():
            raise _invalid("audio capability implementation hash is stale")
        if self.audio_capability_dependency_sha256 != capability_dependency_sha256():
            raise _invalid("audio capability dependency hash is stale")
        for row in self.clips:
            expected = derive_audio_capabilities(CapabilityInputs(
                frame_count=row.frame_count,
                fps=row.fps,
                feature_stride_seconds=self.feature_stride_seconds,
                audio_length=row.audio_features.shape[0],
            ))
            actual = (
                (row.audio_center_valid_frames.start, row.audio_center_valid_frames.stop),
                (row.audio_authority_window_valid_frames.start, row.audio_authority_window_valid_frames.stop),
                tuple((item.start, item.stop) for item in row.audio_authority_sequence16_starts),
            )
            derived = (
                (expected.center_valid_frames.start, expected.center_valid_frames.stop),
                (expected.authority_window_valid_frames.start, expected.authority_window_valid_frames.stop),
                tuple((item.start, item.stop) for item in expected.authority_sequence16_starts),
            )
            if actual != derived:
                raise _invalid("audio capability ranges do not match canonical derivation")
        return self


__all__ = [
    "AudioFeatureProvenance", "CacheIdentities", "ClipCatalog", "ClipCatalogRow", "Domain",
    "FrameRange", "LNET_V1_CATALOG_VERSION", "MelProvenance", "Sha256", "Split",
]
