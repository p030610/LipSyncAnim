from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Annotated, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from .losses_lnet_v1 import StageId
from .stage_policy_lnet_v1 import CandidateGateConfig, candidate_eligibility


CATALOG_SCHEMA: Final = "lower_face_lnet_v1_clip_catalog_v1"
COHORT_SCHEMA: Final = "lower_face_lnet_v1_fixed_cohort_v1"
METRIC_REPORT_SCHEMA: Final = "lower_face_lnet_v1_generated_region_metrics_v1"
CAPACITY_SCHEMA: Final = "lower_face_lnet_v1_capacity_profile_v1"
STAGE_GATE_SCHEMA: Final = "lower_face_lnet_v1_stage_gate_v1"
RESUME_SCHEMA: Final = "lower_face_lnet_v1_exact_resume_v1"
PROMOTION_SCHEMA: Final = "lower_face_lnet_v1_model_promotion_v1"

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$", strict=True)]
Split = Literal["train", "val", "test"]
Domain = Literal["hdtf", "voxceleb2"]
MetricName = Literal[
    "psnr",
    "ssim",
    "lpips",
    "geometry_error",
    "audio_authority_margin",
    "syncnet_similarity",
    "temporal_error",
]


class _StrictContract(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, allow_inf_nan=False
    )


def _invalid(code: str, message: str) -> PydanticCustomError:
    return PydanticCustomError(code, message)


class ClipCatalogContract(_StrictContract):
    schema_version: Literal["lower_face_lnet_v1_clip_catalog_v1"]
    catalog_sha256: Sha256
    source_manifest_sha256: Sha256
    index_sha256: Sha256
    clip_count: Annotated[int, Field(gt=0, strict=True)]
    frame_count: Annotated[int, Field(gt=0, strict=True)]
    splits: dict[Split, Annotated[int, Field(ge=0, strict=True)]]
    domains: tuple[Domain, Domain]

    @model_validator(mode="after")
    def require_partition(self) -> ClipCatalogContract:
        if set(self.splits) != {"train", "val", "test"}:
            raise _invalid("catalog_partition", "catalog must declare exact train/val/test clip counts")
        if sum(self.splits.values()) != self.clip_count:
            raise _invalid("catalog_count", "catalog split counts must equal clip_count")
        if set(self.domains) != {"hdtf", "voxceleb2"}:
            raise _invalid("catalog_domains", "catalog must include exact production domains")
        return self


class FixedCohortContract(_StrictContract):
    schema_version: Literal["lower_face_lnet_v1_fixed_cohort_v1"]
    cohort_sha256: Sha256
    catalog_sha256: Sha256
    split: Literal["val", "test"]
    identity_balanced: Literal[True]
    frame_count: Annotated[int, Field(gt=0, strict=True)]
    sequence_count: Annotated[int, Field(gt=0, strict=True)]
    domains: tuple[Domain, Domain]

    @field_validator("domains")
    @classmethod
    def require_domains(cls, value: tuple[Domain, Domain]) -> tuple[Domain, Domain]:
        if set(value) != {"hdtf", "voxceleb2"}:
            raise _invalid("cohort_domains", "cohort must include both production domains")
        return value


class IdentityMacroMetrics(_StrictContract):
    identity_count: Annotated[int, Field(gt=0, strict=True)]
    identity_macro: dict[MetricName, float]


class GeneratedRegionMetricReport(_StrictContract):
    schema_version: Literal["lower_face_lnet_v1_generated_region_metrics_v1"]
    report_sha256: Sha256
    checkpoint_sha256: Sha256
    cohort_sha256: Sha256
    protocol_sha256: Sha256
    dependency_sha256: Sha256
    code_sha256: Sha256
    split: Literal["val", "test"]
    pairing: Literal["paired_reconstruction", "unpaired_cross_drive"]
    quality_surface: Literal["completed_lower_face"]
    support_surface: Literal["alpha_target_mask", "edit_union_mask"]
    metrics: tuple[MetricName, ...]
    domains: dict[Domain, IdentityMacroMetrics]

    @field_validator("metrics")
    @classmethod
    def require_metric_names(cls, value: tuple[MetricName, ...]) -> tuple[MetricName, ...]:
        if not value:
            raise _invalid("empty_metrics", "report metric names must be non-empty")
        if len(set(value)) != len(value):
            raise _invalid("duplicate_metrics", "report metric names must be unique")
        return value

    @model_validator(mode="after")
    def require_truthful_metrics(self) -> GeneratedRegionMetricReport:
        if set(self.domains) != {"hdtf", "voxceleb2"}:
            raise _invalid("report_domains", "report requires identity-macro metrics for both domains")
        if self.pairing == "unpaired_cross_drive" and set(self.metrics) & {"psnr", "ssim", "lpips"}:
            raise _invalid("unpaired_pixel_metric", "PSNR/SSIM/LPIPS are forbidden on unpaired cross-drive output")
        metric_set = set(self.metrics)
        for domain, summary in self.domains.items():
            if set(summary.identity_macro) != metric_set:
                raise _invalid("identity_macro_metrics", f"{domain} identity-macro metrics must match report metrics")
        return self


class CapacityProfileContract(_StrictContract):
    schema_version: Literal["lower_face_lnet_v1_capacity_profile_v1"]
    architecture_id: Literal["lower_face_lnet_v1_wav2vec_exclusive"]
    model_config_sha256: Sha256
    dependency_sha256: Sha256
    stage_id: StageId
    device_name: Annotated[str, StringConstraints(min_length=1, strict=True)]
    base_channels: Literal[36]
    image_height: Literal[256]
    image_width: Literal[320]
    sequence_length: Literal[16]
    all_declared_losses_enabled: Literal[True]
    peak_allocated_bytes: Annotated[int, Field(gt=0, strict=True)]


class StageGateContract(_StrictContract):
    schema_version: Literal["lower_face_lnet_v1_stage_gate_v1"]
    architecture_id: Literal["lower_face_lnet_v1_wav2vec_exclusive"]
    stage_id: StageId
    checkpoint_sha256: Sha256
    model_config_sha256: Sha256
    loss_config_sha256: Sha256
    catalog_sha256: Sha256
    cohort_sha256: Sha256
    report_sha256: Sha256
    gate_config_sha256: Sha256
    split: Literal["val"]
    decision: Literal[True]
    metrics: dict[str, float]
    report: GeneratedRegionMetricReport

    @field_validator("decision", mode="before")
    @classmethod
    def require_python_boolean(cls, value: str | int | float | bool | None) -> bool:
        if type(value) is not bool:
            raise _invalid("gate_decision_type", "stage gate decision must be a Python boolean")
        return value

    @model_validator(mode="after")
    def require_consistent_evaluation(self) -> StageGateContract:
        if self.report.split != "val":
            raise _invalid("gate_split", "stage selection requires the val split")
        for name, observed, expected in (
            ("checkpoint", self.report.checkpoint_sha256, self.checkpoint_sha256),
            ("cohort", self.report.cohort_sha256, self.cohort_sha256),
            ("report", self.report.report_sha256, self.report_sha256),
        ):
            if observed != expected:
                raise _invalid("stale_report", f"stale {name} hash in evaluation report")
        eligible, reasons = candidate_eligibility(
            self.metrics, CandidateGateConfig(), stage_id=self.stage_id
        )
        if not eligible:
            raise _invalid("ineligible_gate", "stage gate metrics are ineligible: " + "; ".join(reasons))
        return self


class ExactResumeContract(_StrictContract):
    schema_version: Literal["lower_face_lnet_v1_exact_resume_v1"]
    mode: Literal["exact_same_stage_resume"]
    stage_id: StageId
    checkpoint_stage_id: StageId
    checkpoint_sha256: Sha256
    model_config_sha256: Sha256
    loss_config_sha256: Sha256
    catalog_sha256: Sha256
    sampler_state_sha256: Sha256
    has_model: Literal[True]
    has_optimizer: Literal[True]
    has_scaler: Literal[True]
    has_rng: Literal[True]

    @model_validator(mode="after")
    def require_same_stage(self) -> ExactResumeContract:
        if self.stage_id != self.checkpoint_stage_id:
            raise _invalid("resume_stage", "exact resume requires the same stage")
        return self


class ModelPromotionContract(_StrictContract):
    schema_version: Literal["lower_face_lnet_v1_model_promotion_v1"]
    mode: Literal["previous_stage_model_only"]
    source_stage_id: StageId
    target_stage_id: StageId
    source_checkpoint_sha256: Sha256
    source_gate_sha256: Sha256
    model_config_sha256: Sha256
    imported_state: Literal["model"]

    @model_validator(mode="after")
    def require_previous_stage(self) -> ModelPromotionContract:
        stages = ("M0", "M1", "M2", "M3", "M4", "M5")
        if stages.index(self.target_stage_id) - stages.index(self.source_stage_id) != 1:
            raise _invalid("promotion_stage", "promotion source must be the immediate previous stage")
        return self


@dataclass(frozen=True, slots=True)
class StageGateExpectations:
    stage_id: StageId
    checkpoint_sha256: str
    model_config_sha256: str
    loss_config_sha256: str
    catalog_sha256: str
    cohort_sha256: str
    report_sha256: str
    protocol_sha256: str
    gate_config_sha256: str
    dependency_sha256: str
    code_sha256: str


@dataclass(frozen=True, slots=True)
class ProductionContractError(ValueError):
    reason: str

    def __str__(self) -> str:
        return self.reason


def parse_stage_gate_json(
    encoded: str | bytes, expectations: StageGateExpectations
) -> StageGateContract:
    try:
        gate = StageGateContract.model_validate_json(encoded, strict=True)
    except ValidationError as error:
        raise ProductionContractError(reason=str(error)) from error
    expected = (
        ("stage", gate.stage_id, expectations.stage_id),
        ("checkpoint", gate.checkpoint_sha256, expectations.checkpoint_sha256),
        ("model config", gate.model_config_sha256, expectations.model_config_sha256),
        ("loss config", gate.loss_config_sha256, expectations.loss_config_sha256),
        ("catalog", gate.catalog_sha256, expectations.catalog_sha256),
        ("cohort", gate.cohort_sha256, expectations.cohort_sha256),
        ("report", gate.report_sha256, expectations.report_sha256),
        ("protocol", gate.report.protocol_sha256, expectations.protocol_sha256),
        ("gate config", gate.gate_config_sha256, expectations.gate_config_sha256),
        ("dependency", gate.report.dependency_sha256, expectations.dependency_sha256),
        ("code", gate.report.code_sha256, expectations.code_sha256),
    )
    for name, observed, required in expected:
        if observed != required:
            raise ProductionContractError(reason=f"{name} drift: expected={required}; observed={observed}")
    return gate


def safe_contract_json(contract: _StrictContract) -> str:
    return json.dumps(contract.model_dump(mode="json"), sort_keys=True, allow_nan=False)


__all__ = [
    "CAPACITY_SCHEMA", "CATALOG_SCHEMA", "COHORT_SCHEMA", "METRIC_REPORT_SCHEMA",
    "PROMOTION_SCHEMA", "RESUME_SCHEMA", "STAGE_GATE_SCHEMA", "CapacityProfileContract",
    "ClipCatalogContract", "ExactResumeContract", "FixedCohortContract",
    "GeneratedRegionMetricReport", "IdentityMacroMetrics", "ModelPromotionContract",
    "ProductionContractError", "StageGateContract", "StageGateExpectations",
    "parse_stage_gate_json", "safe_contract_json",
]
