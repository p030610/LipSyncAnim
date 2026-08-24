from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from .audio_authority_metrics_v2 import DomainMetricsV2, require_qualified_metrics
from .audio_authority_model_v3 import ARCHITECTURE_ID_V3
from .checkpoint_lnet_v1 import SafeCheckpointError, require_sha256

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]

REPORT_SCHEMA_V3: Final = "lower_face_audio_authority_qualification_v3"
SEED_REPORT_SCHEMA_V3: Final = "lower_face_audio_authority_seed_report_v3"
COHORT_SEED_V3: Final = 523
MODEL_SEEDS_V3: Final = frozenset({1701, 2701})
STATE_SHAPES_V3: Final = {
    "shift_logits": (3,), "audio_projection.weight": (96, 768),
    "audio_projection.bias": (96,), "geometry_projection.weight": (96, 80),
    "geometry_projection.bias": (96,), "audio_norm.weight": (96,),
    "audio_norm.bias": (96,), "geometry_norm.weight": (96,),
    "geometry_norm.bias": (96,), "audio_temporal.weight": (96, 1, 3),
    "audio_temporal.bias": (96,), "geometry_temporal.weight": (96, 1, 3),
    "geometry_temporal.bias": (96,),
}


@dataclass(frozen=True, slots=True)
class AuthorityReportV3Error(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class AuthorityProvenanceV3:
    manifest_sha256: str
    catalog_sha256: str
    preflight_binding_sha256: str
    mapping_contract_sha256: str
    cohort_sha256: str
    config_sha256: str
    code_sha256: str
    dependency_sha256: str
    runtime_profile_sha256: str
    h9_source_sha256: str
    h9_json_sha256: str
    cohort_seed: int
    model_seed: int


@dataclass(frozen=True, slots=True)
class QualificationReportV3:
    cohort_seed: int
    model_seed: int
    cohort_sha256: str
    fixed_val_sample_ids_sha256: str
    train_count: int
    val_count: int
    test_count: int
    metrics: tuple[DomainMetricsV2, ...]


@dataclass(frozen=True, slots=True)
class SeedReportV3:
    model_seed: int
    fixed_val_repeat_equal: bool
    history: tuple[float, ...]
    metrics: tuple[DomainMetricsV2, ...]


def read_json_v3(path: Path) -> JsonValue:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuthorityReportV3Error(reason=f"missing or malformed JSON member: {path.name}") from error


def write_json_v3(path: Path, payload: Mapping[str, JsonValue]) -> None:
    encoded = json.dumps(dict(payload), sort_keys=True, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", delete=False, newline="",
    ) as stream:
        temporary = Path(stream.name)
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def require_provenance_v3(provenance: AuthorityProvenanceV3) -> None:
    for name in (
        "manifest_sha256", "catalog_sha256", "preflight_binding_sha256",
        "mapping_contract_sha256", "cohort_sha256", "config_sha256", "code_sha256",
        "dependency_sha256", "runtime_profile_sha256", "h9_source_sha256",
        "h9_json_sha256",
    ):
        try:
            require_sha256(getattr(provenance, name), name)
        except SafeCheckpointError as error:
            raise AuthorityReportV3Error(reason=str(error)) from error
    if provenance.cohort_seed != COHORT_SEED_V3 or provenance.model_seed not in MODEL_SEEDS_V3:
        raise AuthorityReportV3Error(reason="authority-v3 seed provenance is not production-bound")


def require_qualification_v3(
    qualification: QualificationReportV3, provenance: AuthorityProvenanceV3
) -> None:
    try:
        require_qualified_metrics(qualification.metrics)
        require_sha256(qualification.fixed_val_sample_ids_sha256, "fixed val sample ids")
    except (RuntimeError, SafeCheckpointError) as error:
        raise AuthorityReportV3Error(reason=str(error)) from error
    if (
        qualification.cohort_seed != provenance.cohort_seed
        or qualification.model_seed != provenance.model_seed
        or qualification.cohort_sha256 != provenance.cohort_sha256
    ):
        raise AuthorityReportV3Error(reason="authority-v3 qualification provenance is stale")
    if qualification.train_count <= 0 or qualification.val_count <= 0 or qualification.test_count != 0:
        raise AuthorityReportV3Error(reason="qualification requires nonempty train/fixed-val and zero test")


def qualification_payload_v3(
    qualification: QualificationReportV3, provenance: AuthorityProvenanceV3
) -> Mapping[str, JsonValue]:
    require_provenance_v3(provenance)
    require_qualification_v3(qualification, provenance)
    return {
        "schema_version": REPORT_SCHEMA_V3,
        "architecture_id": ARCHITECTURE_ID_V3,
        "qualified": True,
        "controlled_test_component": False,
        **{name: getattr(provenance, name) for name in (
            "manifest_sha256", "catalog_sha256", "preflight_binding_sha256",
            "mapping_contract_sha256", "config_sha256", "code_sha256",
            "dependency_sha256", "runtime_profile_sha256", "h9_source_sha256",
            "h9_json_sha256",
        )},
        "cohort_seed": qualification.cohort_seed,
        "model_seed": qualification.model_seed,
        "cohort_sha256": qualification.cohort_sha256,
        "fixed_val_sample_ids_sha256": qualification.fixed_val_sample_ids_sha256,
        "train_count": qualification.train_count,
        "val_count": qualification.val_count,
        "test_count": qualification.test_count,
        "metrics": [asdict(metric) for metric in qualification.metrics],
    }


def seed_report_payload_v3(
    report: SeedReportV3,
    qualification: QualificationReportV3,
    provenance: AuthorityProvenanceV3,
) -> Mapping[str, JsonValue]:
    require_provenance_v3(provenance)
    require_qualification_v3(qualification, provenance)
    if report.model_seed not in MODEL_SEEDS_V3 or not report.fixed_val_repeat_equal:
        raise AuthorityReportV3Error(reason="seed report identity or fixed-val repeat is invalid")
    if not report.history or not all(math.isfinite(value) for value in report.history):
        raise AuthorityReportV3Error(reason="seed report history is empty or nonfinite")
    try:
        require_qualified_metrics(report.metrics)
    except RuntimeError as error:
        raise AuthorityReportV3Error(reason=str(error)) from error
    payload = dict(qualification_payload_v3(qualification, provenance))
    payload.update({
        "schema_version": SEED_REPORT_SCHEMA_V3,
        "qualification_model_seed": qualification.model_seed,
        "model_seed": report.model_seed,
        "fixed_val_repeat_equal": True,
        "history": list(report.history),
        "metrics": [asdict(metric) for metric in report.metrics],
    })
    return payload


def string_field_v3(item: Mapping[str, JsonValue], name: str) -> str:
    value = item.get(name)
    if not isinstance(value, str):
        raise AuthorityReportV3Error(reason=f"authority-v3 field is malformed: {name}")
    return value


def integer_field_v3(item: Mapping[str, JsonValue], name: str) -> int:
    value = item.get(name)
    if type(value) is not int:
        raise AuthorityReportV3Error(reason=f"authority-v3 field is malformed: {name}")
    return value


def number_field_v3(item: Mapping[str, JsonValue], name: str) -> float:
    value = item.get(name)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise AuthorityReportV3Error(reason=f"authority-v3 field is malformed: {name}")
    return float(value)


def parse_metrics_v3(raw: JsonValue) -> tuple[DomainMetricsV2, ...]:
    if not isinstance(raw, list):
        raise AuthorityReportV3Error(reason="authority-v3 metrics are malformed")
    items: list[dict[str, JsonValue]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise AuthorityReportV3Error(reason="authority-v3 metrics are malformed")
        items.append(item)

    try:
        metrics = tuple(DomainMetricsV2(
            domain=string_field_v3(item, "domain"), pair_count=integer_field_v3(item, "pair_count"),
            win_count=integer_field_v3(item, "win_count"), matched_mean=number_field_v3(item, "matched_mean"),
            temporal_mean=number_field_v3(item, "temporal_mean"), cross_mean=number_field_v3(item, "cross_mean"),
            order_mean=number_field_v3(item, "order_mean"), swap_mean=number_field_v3(item, "swap_mean"),
            win_rate=number_field_v3(item, "win_rate"), aggregate_margin=number_field_v3(item, "aggregate_margin"),
        ) for item in items)
        require_qualified_metrics(metrics)
    except (TypeError, RuntimeError) as error:
        raise AuthorityReportV3Error(reason=f"authority-v3 metrics are invalid: {error}") from error
    return metrics


def parse_qualification_report_v3(
    raw: JsonValue,
    *,
    expected_qualification: QualificationReportV3,
    expected_provenance: AuthorityProvenanceV3,
) -> None:
    expected = qualification_payload_v3(expected_qualification, expected_provenance)
    if not isinstance(raw, dict) or set(raw) != set(expected):
        raise AuthorityReportV3Error(reason="authority-v3 qualification fields are incomplete")
    parse_metrics_v3(raw.get("metrics"))
    if raw != expected:
        raise AuthorityReportV3Error(reason="authority-v3 qualification binding is stale")


def parse_seed_report_v3(
    raw: JsonValue,
    *,
    expected_seed: int,
    expected_qualification: QualificationReportV3,
    expected_provenance: AuthorityProvenanceV3,
) -> None:
    if expected_seed not in MODEL_SEEDS_V3:
        raise AuthorityReportV3Error(reason="unregistered authority-v3 model seed")
    if not isinstance(raw, dict):
        raise AuthorityReportV3Error(reason="authority-v3 seed report is malformed")
    history = raw.get("history")
    if not isinstance(history, list) or any(type(value) not in {int, float} for value in history):
        raise AuthorityReportV3Error(reason="authority-v3 seed history is malformed")
    numeric_history: list[float] = []
    for value in history:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise AuthorityReportV3Error(reason="authority-v3 seed history is malformed")
        numeric_history.append(float(value))
    report = SeedReportV3(
        model_seed=expected_seed,
        fixed_val_repeat_equal=True,
        history=tuple(numeric_history),
        metrics=parse_metrics_v3(raw.get("metrics")),
    )
    expected = seed_report_payload_v3(report, expected_qualification, expected_provenance)
    if set(raw) != set(expected) or raw != expected:
        raise AuthorityReportV3Error(reason="authority-v3 seed report binding is stale")


__all__ = ["STATE_SHAPES_V3", "AuthorityProvenanceV3", "AuthorityReportV3Error", "QualificationReportV3", "SeedReportV3", "integer_field_v3", "number_field_v3", "parse_metrics_v3", "parse_qualification_report_v3", "parse_seed_report_v3", "qualification_payload_v3", "read_json_v3", "require_provenance_v3", "require_qualification_v3", "seed_report_payload_v3", "string_field_v3", "write_json_v3"]
