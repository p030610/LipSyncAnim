from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Final, Mapping

from .audio_authority_metrics_v2 import DomainMetricsV2, require_qualified_metrics
from .audio_authority_model_v2 import ARCHITECTURE_ID_V2
from .checkpoint_lnet_v1 import SafeCheckpointError, require_sha256


JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
REPORT_SCHEMA_V2: Final = "lower_face_audio_authority_qualification_v2"
COHORT_SEED_V2: Final = 523
MODEL_SEEDS_V2: Final = frozenset({1701, 2701})


@dataclass(frozen=True, slots=True)
class AuthorityReportV2Error(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class AuthorityProvenanceV2:
    manifest_sha256: str
    catalog_sha256: str
    preflight_binding_sha256: str
    mapping_contract_sha256: str
    cohort_sha256: str
    config_sha256: str
    code_sha256: str
    dependency_sha256: str
    cohort_seed: int
    model_seed: int


@dataclass(frozen=True, slots=True)
class QualificationReportV2:
    cohort_seed: int
    model_seed: int
    cohort_sha256: str
    fixed_val_sample_ids_sha256: str
    train_count: int
    val_count: int
    test_count: int
    metrics: tuple[DomainMetricsV2, ...]


def require_provenance_v2(provenance: AuthorityProvenanceV2) -> None:
    for name in (
        "manifest_sha256", "catalog_sha256", "preflight_binding_sha256",
        "mapping_contract_sha256", "cohort_sha256", "config_sha256", "code_sha256",
        "dependency_sha256",
    ):
        try:
            require_sha256(getattr(provenance, name), name)
        except SafeCheckpointError as error:
            raise AuthorityReportV2Error(reason=str(error)) from error
    if provenance.cohort_seed != COHORT_SEED_V2 or provenance.model_seed not in MODEL_SEEDS_V2:
        raise AuthorityReportV2Error(reason="checkpoint seed provenance is not production-bound")


def require_qualification_v2(
    qualification: QualificationReportV2, provenance: AuthorityProvenanceV2
) -> None:
    require_qualified_metrics(qualification.metrics)
    if (
        qualification.cohort_seed != provenance.cohort_seed
        or qualification.model_seed != provenance.model_seed
        or qualification.cohort_sha256 != provenance.cohort_sha256
    ):
        raise AuthorityReportV2Error(reason="qualification report provenance is stale")
    try:
        require_sha256(qualification.fixed_val_sample_ids_sha256, "fixed val sample ids")
    except SafeCheckpointError as error:
        raise AuthorityReportV2Error(reason=str(error)) from error
    if qualification.train_count <= 0 or qualification.val_count <= 0 or qualification.test_count != 0:
        raise AuthorityReportV2Error(
            reason="qualification must use train/fixed-val only and zero test"
        )


def qualification_payload_v2(
    qualification: QualificationReportV2, provenance: AuthorityProvenanceV2
) -> Mapping[str, JsonValue]:
    return {
        "schema_version": REPORT_SCHEMA_V2,
        "architecture_id": ARCHITECTURE_ID_V2,
        "qualified": True,
        "controlled_test_component": False,
        "manifest_sha256": provenance.manifest_sha256,
        "catalog_sha256": provenance.catalog_sha256,
        "preflight_binding_sha256": provenance.preflight_binding_sha256,
        "mapping_contract_sha256": provenance.mapping_contract_sha256,
        "config_sha256": provenance.config_sha256,
        "code_sha256": provenance.code_sha256,
        "dependency_sha256": provenance.dependency_sha256,
        "cohort_seed": qualification.cohort_seed,
        "model_seed": qualification.model_seed,
        "cohort_sha256": qualification.cohort_sha256,
        "fixed_val_sample_ids_sha256": qualification.fixed_val_sample_ids_sha256,
        "train_count": qualification.train_count,
        "val_count": qualification.val_count,
        "test_count": qualification.test_count,
        "metrics": [asdict(metric) for metric in qualification.metrics],
    }


def parse_metrics_v2(raw: JsonValue) -> tuple[DomainMetricsV2, ...]:
    if not isinstance(raw, list) or any(not isinstance(item, dict) for item in raw):
        raise AuthorityReportV2Error(reason="qualification metrics are malformed")
    try:
        metrics = tuple(DomainMetricsV2(**item) for item in raw)
        require_qualified_metrics(metrics)
    except (TypeError, KeyError, RuntimeError) as error:
        raise AuthorityReportV2Error(reason=f"qualification metrics are invalid: {error}") from error
    return metrics


def _string(raw: Mapping[str, JsonValue], name: str) -> str:
    value = raw.get(name)
    if not isinstance(value, str):
        raise AuthorityReportV2Error(reason=f"qualification field is malformed: {name}")
    return value


def _integer(raw: Mapping[str, JsonValue], name: str) -> int:
    value = raw.get(name)
    if type(value) is not int:
        raise AuthorityReportV2Error(reason=f"qualification field is malformed: {name}")
    return value


def parse_qualification_report_v2(
    raw: JsonValue,
    *,
    expected_qualification: QualificationReportV2,
    expected_provenance: AuthorityProvenanceV2,
) -> None:
    expected = qualification_payload_v2(expected_qualification, expected_provenance)
    if not isinstance(raw, dict) or set(raw) != set(expected):
        raise AuthorityReportV2Error(reason="qualification report schema fields are incomplete")
    if (
        raw.get("schema_version") != REPORT_SCHEMA_V2
        or raw.get("architecture_id") != ARCHITECTURE_ID_V2
        or raw.get("qualified") is not True
        or raw.get("controlled_test_component") is not False
    ):
        raise AuthorityReportV2Error(reason="qualification report is not production-qualified")
    metrics = parse_metrics_v2(raw.get("metrics"))
    provenance = AuthorityProvenanceV2(
        manifest_sha256=_string(raw, "manifest_sha256"),
        catalog_sha256=_string(raw, "catalog_sha256"),
        preflight_binding_sha256=_string(raw, "preflight_binding_sha256"),
        mapping_contract_sha256=_string(raw, "mapping_contract_sha256"),
        cohort_sha256=_string(raw, "cohort_sha256"),
        config_sha256=_string(raw, "config_sha256"),
        code_sha256=_string(raw, "code_sha256"),
        dependency_sha256=_string(raw, "dependency_sha256"),
        cohort_seed=_integer(raw, "cohort_seed"), model_seed=_integer(raw, "model_seed"),
    )
    qualification = QualificationReportV2(
        cohort_seed=_integer(raw, "cohort_seed"), model_seed=_integer(raw, "model_seed"),
        cohort_sha256=_string(raw, "cohort_sha256"),
        fixed_val_sample_ids_sha256=_string(raw, "fixed_val_sample_ids_sha256"),
        train_count=_integer(raw, "train_count"), val_count=_integer(raw, "val_count"),
        test_count=_integer(raw, "test_count"), metrics=metrics,
    )
    require_provenance_v2(provenance)
    require_qualification_v2(qualification, provenance)
    if provenance != expected_provenance or qualification != expected_qualification:
        raise AuthorityReportV2Error(reason="qualification report binding is stale")


__all__ = [
    "AuthorityProvenanceV2", "AuthorityReportV2Error", "QualificationReportV2",
    "parse_metrics_v2", "parse_qualification_report_v2", "qualification_payload_v2",
    "require_provenance_v2", "require_qualification_v2",
]
