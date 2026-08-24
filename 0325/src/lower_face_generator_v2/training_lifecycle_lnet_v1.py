from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from typing_extensions import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .catalog_lnet_v1 import ClipCatalog
from .checkpoint_lnet_v1 import CHECKPOINT_SCHEMA, file_sha256
from .contract_lnet_v1 import ARCHITECTURE_ID
from .losses_lnet_v1 import StageId
from .sampler_lnet_v1 import BalancedCatalogSampler, SamplerConfig
from .validation_checkpoint_lnet_v1 import (
    ValidationCheckpointError,
    atomic_checkpoint_copy,
    validate_validation_checkpoint,
)


class ArtifactContractError(RuntimeError):
    pass


class ValidationProvenance(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    producer: Literal["fixed_validation_loader"]
    stage_id: StageId
    optimizer_step: int = Field(ge=0)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    catalog_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cohort_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    protocol_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ValidationReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    schema_version: Literal["lower_face_lnet_v1_fixed_validation_v1"]
    status: Literal["complete"]
    source: Literal["fixed_validation"]
    split: Literal["val"]
    stage_id: StageId
    optimizer_step: int = Field(ge=0)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    catalog_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cohort_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    protocol_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    quality_surface: Literal["completed_lower_face"]
    support_surface: Literal["edit_union_mask"]
    provenance: ValidationProvenance
    expected_sample_ids: tuple[str, ...]
    observed_sample_ids: tuple[str, ...]
    ranking_metric: str
    ranking_value: float
    gate_passed: bool
    metrics: dict[str, float]

    @model_validator(mode="after")
    def require_complete_fixed_protocol(self) -> Self:
        if self.expected_sample_ids != self.observed_sample_ids:
            raise ArtifactContractError("validation sample IDs are incomplete or out of order")
        if not self.expected_sample_ids:
            raise ArtifactContractError("validation sample IDs must be non-empty")
        if self.ranking_metric not in self.metrics:
            raise ArtifactContractError("validation ranking metric is absent")
        if self.metrics[self.ranking_metric] != self.ranking_value:
            raise ArtifactContractError("validation ranking value is inconsistent")
        expected_provenance = (
            (self.provenance.stage_id, self.stage_id),
            (self.provenance.optimizer_step, self.optimizer_step),
            (self.provenance.checkpoint_sha256, self.checkpoint_sha256),
            (self.provenance.catalog_sha256, self.catalog_sha256),
            (self.provenance.cohort_sha256, self.cohort_sha256),
            (self.provenance.protocol_sha256, self.protocol_sha256),
        )
        if any(observed != expected for observed, expected in expected_provenance):
            raise ArtifactContractError("validation provenance does not bind the report")
        return self


@dataclass(frozen=True, slots=True)
class TrainingSchedule:
    validate_every: int = 1000
    checkpoint_every: int = 500
    patience: int = 8
    minimum_optimizer_steps: int = 0

    def __post_init__(self) -> None:
        if min(self.validate_every, self.checkpoint_every, self.patience) <= 0:
            raise ArtifactContractError("training cadence and patience must be positive")
        if self.minimum_optimizer_steps < 0:
            raise ArtifactContractError("minimum optimizer steps must be non-negative")

    def validation_due(self, step: int) -> bool:
        return step > 0 and step % self.validate_every == 0

    def checkpoint_due(self, step: int) -> bool:
        return step > 0 and step % self.checkpoint_every == 0

    def patience_exhausted(self, step: int, validations_without_improvement: int) -> bool:
        return (
            step >= self.minimum_optimizer_steps
            and validations_without_improvement >= self.patience
        )


class CheckpointWriter(Protocol):
    global_step: int
    config: TrainerConfigIdentity

    @property
    def component_identities(self) -> Mapping[str, str]: ...

    @property
    def loss_config_sha256(self) -> str: ...

    @property
    def model_config_sha256(self) -> str: ...

    def save_checkpoint(self, path: str | Path, *, metrics: Mapping[str, float]) -> Path: ...


class TrainerConfigIdentity(Protocol):
    stage_id: StageId
    index_file_sha256: str
    source_manifest_sha256: str


class TrainingArtifactStore:
    def __init__(
        self,
        output_dir: str | Path,
        schedule: TrainingSchedule,
        *,
        fixed_cohort_sha256: str | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.schedule = schedule
        self.fixed_cohort_sha256 = fixed_cohort_sha256

    def append_history(self, event: Mapping[str, str | int | float | bool]) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(dict(event), sort_keys=True, allow_nan=False) + "\n"
        descriptor = os.open(
            self.output_dir / "history.jsonl", os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644
        )
        try:
            os.write(descriptor, encoded.encode("utf-8"))
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def save_periodic(self, trainer: CheckpointWriter, metrics: Mapping[str, float]) -> Path:
        step = trainer.global_step
        if not self.schedule.checkpoint_due(step):
            raise ArtifactContractError("periodic checkpoint is outside the configured cadence")
        periodic = trainer.save_checkpoint(
            self.output_dir / f"checkpoint_step_{step:06d}.pth", metrics=metrics
        )
        trainer.save_checkpoint(self.output_dir / "checkpoint_last.pth", metrics=metrics)
        periodics = sorted(self.output_dir.glob("checkpoint_step_*.pth"))
        for stale in periodics[:-2]:
            stale.unlink()
            stale.with_name(stale.name + ".json").unlink(missing_ok=True)
        return periodic

    def save_best(self, trainer: CheckpointWriter, report: ValidationReport) -> Path:
        if type(report) is not ValidationReport or set(report.__dict__) != set(
            ValidationReport.model_fields
        ):
            raise ArtifactContractError("validation report provenance is malformed")
        if report.status != "complete":
            raise ArtifactContractError("best selection requires a complete validation report")
        if report.source != "fixed_validation":
            raise ArtifactContractError("best selection requires fixed validation, never a training batch")
        if report.split != "val":
            raise ArtifactContractError("best selection requires the val split")
        if report.quality_surface != "completed_lower_face":
            raise ArtifactContractError("validation quality surface is not generated-only")
        if report.support_surface != "edit_union_mask":
            raise ArtifactContractError("validation support surface is incompatible")
        if report.expected_sample_ids != report.observed_sample_ids:
            raise ArtifactContractError("validation sample IDs are incomplete or out of order")
        if not report.gate_passed:
            raise ArtifactContractError("best selection requires a passing validation gate")
        if report.stage_id != trainer.config.stage_id:
            raise ArtifactContractError("validation stage does not match the active run")
        if report.catalog_sha256 != trainer.config.index_file_sha256:
            raise ArtifactContractError("validation catalog hash does not match the active run")
        if self.fixed_cohort_sha256 is None:
            raise ArtifactContractError("active fixed validation cohort binding is required")
        if report.cohort_sha256 != self.fixed_cohort_sha256:
            raise ArtifactContractError("validation cohort hash does not match the fixed cohort")
        if report.protocol_sha256 != trainer.loss_config_sha256:
            raise ArtifactContractError("validation protocol hash does not match the active run")
        if report.optimizer_step != trainer.global_step:
            raise ArtifactContractError("stale validation optimizer step")
        candidate = self.output_dir / "checkpoint_last.pth"
        if not candidate.is_file():
            raise ArtifactContractError("stale validation checkpoint hash")
        candidate_sha256 = file_sha256(candidate)
        if report.checkpoint_sha256 != candidate_sha256:
            raise ArtifactContractError("stale validation checkpoint hash")
        raw_provenance = report.__dict__.get("provenance")
        if type(raw_provenance) is not ValidationProvenance or set(
            raw_provenance.__dict__
        ) != set(ValidationProvenance.model_fields):
            raise ArtifactContractError("validation report provenance is malformed")
        try:
            report = ValidationReport.model_validate(report.model_dump(mode="python"), strict=True)
        except (AttributeError, TypeError, ValidationError) as error:
            raise ArtifactContractError("validation report provenance is malformed") from error
        provenance = report.provenance
        active_provenance = (
            (provenance.stage_id, trainer.config.stage_id),
            (provenance.optimizer_step, trainer.global_step),
            (provenance.checkpoint_sha256, candidate_sha256),
            (provenance.catalog_sha256, trainer.config.index_file_sha256),
            (provenance.cohort_sha256, self.fixed_cohort_sha256),
            (provenance.protocol_sha256, trainer.loss_config_sha256),
        )
        if provenance.producer != "fixed_validation_loader" or any(
            observed != expected for observed, expected in active_provenance
        ):
            raise ArtifactContractError("validation provenance does not match the active run")
        component_identities = trainer.component_identities
        metadata_identity = {
            "architecture_id": ARCHITECTURE_ID,
            "stage_id": trainer.config.stage_id,
            "model_config_sha256": trainer.model_config_sha256,
            "source_manifest_sha256": trainer.config.source_manifest_sha256,
            "index_file_sha256": trainer.config.index_file_sha256,
            "loss_config_sha256": trainer.loss_config_sha256,
            **component_identities,
        }
        sidecar_identity = {
            name: value for name, value in metadata_identity.items()
            if name != "loss_config_sha256" and name not in component_identities
        }
        sidecar_identity.update({
            "bytes": candidate.stat().st_size,
            "checkpoint_sha256": candidate_sha256,
            "schema_version": CHECKPOINT_SCHEMA,
        })
        try:
            validate_validation_checkpoint(
                candidate,
                checkpoint_sha256=candidate_sha256,
                metadata_identity=metadata_identity,
                sidecar_identity=sidecar_identity,
            )
        except ValidationCheckpointError as error:
            raise ArtifactContractError(str(error)) from error
        destination = self.output_dir / "checkpoint_best.pth"
        atomic_checkpoint_copy(candidate, destination)
        atomic_checkpoint_copy(
            candidate.with_name(candidate.name + ".json"),
            destination.with_name(destination.name + ".json"),
        )
        return destination


def fixed_validation_sample_ids(
    catalog: ClipCatalog, *, stage_id: StageId, seed: int, count: int
) -> tuple[str, ...]:
    if count <= 0:
        raise ArtifactContractError("fixed validation count must be positive")
    sampler = BalancedCatalogSampler(
        catalog,
        SamplerConfig(split="val", seed=seed, stage=stage_id, epoch=0, sample_count=count),
    )
    return tuple(sampler.token_at(offset).sample_id for offset in range(count))


__all__ = [
    "ArtifactContractError", "TrainingArtifactStore", "TrainingSchedule", "ValidationReport",
    "ValidationProvenance", "fixed_validation_sample_ids",
]
