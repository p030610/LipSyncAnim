from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from .catalog_lnet_v1 import FrameRange


PREFLIGHT_VERSION: Final = "lower_face_lnet_v1_preflight_v3"
MEL_CACHE_VERSION: Final = "lower_face_lnet_v1_syncnet_mel_v1"
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$", strict=True)]


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class Counts(FrozenModel):
    clips: Annotated[int, Field(ge=0, strict=True)]
    frames: Annotated[int, Field(ge=0, strict=True)]
    train: Annotated[int, Field(ge=0, strict=True)]
    val: Annotated[int, Field(ge=0, strict=True)]
    test: Annotated[int, Field(ge=0, strict=True)]


class Failure(FrozenModel):
    clip_id: str | None
    reason: str


class RowEvidence(FrozenModel):
    clip_id: str
    split: Literal["train", "val", "test"]
    domain: Literal["hdtf", "voxceleb2", "fixture"]
    identity: str
    frame_count: Annotated[int, Field(ge=1, strict=True)]
    content_sha256: Sha256
    image_sha256: Sha256
    mask_sha256: Sha256
    tensor_sha256: Sha256
    audio_sha256: Sha256
    audio_shape: tuple[Annotated[int, Field(gt=0, strict=True)], Literal[768]]
    audio_stat_sha256: Sha256
    audio_center_valid_frames: FrameRange
    audio_authority_window_valid_frames: FrameRange
    audio_authority_sequence16_starts: tuple[FrameRange, ...]
    stat_sha256: Sha256


class PreflightBinding(FrozenModel):
    configuration_sha256: Sha256
    implementation_sha256: Sha256
    dependency_sha256: Sha256
    manifest_path: Path
    catalog_path: Path


class MelEntry(FrozenModel):
    clip_id: str
    path: Path
    sha256: Sha256
    audio_sha256: Sha256
    shape: tuple[int, int]
    reused: bool


class MelSidecar(FrozenModel):
    version: Literal["lower_face_lnet_v1_syncnet_mel_v1"]
    clip_id: str
    row_binding_sha256: Sha256
    audio_path: str
    audio_sha256: Sha256
    mel_sha256: Sha256
    shape: tuple[int, int]


class ReportDocument(FrozenModel):
    version: Literal["lower_face_lnet_v1_preflight_v3"]
    binding: PreflightBinding
    production_ready: bool
    catalog_sha256: Sha256
    catalog_version: Literal["lower_face_lnet_v1_index_v4"]
    manifest_sha256: Sha256
    audio_capability_version: Literal["lower_face_lnet_v1_audio_capability_v1"]
    audio_capability_formula: Literal[
        "center=floor((frame/fps)/feature_stride_seconds+0.5);window=[center-8,center+8];sequence16=all_frames_window_valid"
    ]
    audio_capability_implementation_sha256: Sha256
    audio_capability_dependency_sha256: Sha256
    counts: Counts
    expected: Counts
    rows: tuple[RowEvidence, ...]
    failures: tuple[Failure, ...]
    mel_entries: tuple[MelEntry, ...]
    mels_reused: Annotated[int, Field(ge=0, strict=True)]
    mels_rebuilt: Annotated[int, Field(ge=0, strict=True)]
    artifact_sha256: Sha256


@dataclass(frozen=True, slots=True)
class ExpectedCounts:
    clips: int
    frames: int
    train: int
    val: int
    test: int

    def as_model(self) -> Counts:
        return Counts(
            clips=self.clips, frames=self.frames, train=self.train, val=self.val, test=self.test
        )


@dataclass(frozen=True, slots=True)
class PreflightConfig:
    manifest: Path
    catalog: Path
    output_dir: Path
    expected: ExpectedCounts
    prepare_mels: bool = False
    mel_cache_dir: Path | None = None
    minimum_free_bytes: int = 1_073_741_824
    resume: bool = False

    def with_mels(self, cache_dir: Path) -> PreflightConfig:
        return replace(self, prepare_mels=True, mel_cache_dir=cache_dir, resume=True)


@dataclass(frozen=True, slots=True)
class PreflightReport:
    document: ReportDocument
    report_path: Path

    @property
    def production_ready(self) -> bool:
        return self.document.production_ready

    @property
    def failures(self) -> tuple[Failure, ...]:
        return self.document.failures

    @property
    def mel_entries(self) -> tuple[MelEntry, ...]:
        return self.document.mel_entries

    @property
    def mels_reused(self) -> int:
        return self.document.mels_reused

    @property
    def mels_rebuilt(self) -> int:
        return self.document.mels_rebuilt
