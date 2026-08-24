from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from .catalog_lnet_v1 import Domain, Split


StageId = Literal["M0", "M1", "M2", "M3", "M4", "M5"]
FrameTask = Literal[
    "reconstruction", "cross_articulation", "reference_counterfactual", "source_counterfactual"
]
SampleTask = FrameTask | Literal["sequence16"]


@dataclass(frozen=True, slots=True)
class SampleCoordinate:
    seed: int
    stage: StageId
    epoch: int
    offset: int


@dataclass(frozen=True, slots=True)
class SampleToken:
    sample_id: str
    catalog_sha256: str
    catalog_version: str
    audio_capability_version: str
    stage: StageId
    epoch: int
    offset: int
    task: SampleTask
    split: Split
    domain: Domain
    identity: str
    clip_id: str
    source_frame: int
    driver_frame: int
    reference_frames: tuple[int, int, int, int, int]
    sequence_start: int | None
    counterfactual_clip_id: str | None
    audio_supervision_valid: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class SamplerConfig:
    split: Split
    seed: int
    stage: StageId
    epoch: int
    sample_count: int


@dataclass(frozen=True, slots=True)
class ReferenceExclusion:
    frames: tuple[int, ...]
    radius: int


@dataclass(frozen=True, slots=True)
class SamplerError(ValueError):
    reason: str

    def __str__(self) -> str:
        return self.reason


class SamplerState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    schema_version: Literal["lower_face_lnet_v1_sampler_state_v2"]
    catalog_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$", strict=True)]
    catalog_version: Literal["lower_face_lnet_v1_index_v4"]
    audio_capability_version: Literal["lower_face_lnet_v1_audio_capability_v1"]
    split: Split
    seed: Annotated[int, Field(ge=0, strict=True)]
    stage: StageId
    epoch: Annotated[int, Field(ge=0, strict=True)]
    cursor: Annotated[int, Field(ge=0, strict=True)]

    @model_validator(mode="after")
    def require_nonnegative_coordinate(self) -> SamplerState:
        if self.seed < 0 or self.epoch < 0 or self.cursor < 0:
            raise PydanticCustomError(
                "sampler_coordinate", "sampler state coordinates must be non-negative"
            )
        return self


class SamplerRestoreBinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    schema_version: Literal["lower_face_lnet_v1_sampler_restore_binding_v2"]
    expected_cursor: Annotated[int, Field(ge=0, strict=True)]
    state_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$", strict=True)]


__all__ = [
    "FrameTask",
    "ReferenceExclusion",
    "SampleCoordinate",
    "SampleTask",
    "SampleToken",
    "SamplerConfig",
    "SamplerError",
    "SamplerRestoreBinding",
    "SamplerState",
    "StageId",
]
