from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Final

import torch

from .audio_authority_model_v3 import ARCHITECTURE_ID_V3, SequenceAuthorityScorerV3
from .audio_authority_report_v3 import (
    MODEL_SEEDS_V3,
    STATE_SHAPES_V3,
    AuthorityProvenanceV3,
    AuthorityReportV3Error,
    JsonValue,
    QualificationReportV3,
    integer_field_v3,
    parse_metrics_v3,
    parse_qualification_report_v3,
    parse_seed_report_v3,
    qualification_payload_v3,
    read_json_v3,
    require_provenance_v3,
    require_qualification_v3,
    string_field_v3,
    write_json_v3,
)
from .checkpoint_lnet_v1 import (
    SafeCheckpointError,
    file_sha256,
    load_safe_checkpoint,
    save_safe_checkpoint,
)

CHECKPOINT_SCHEMA_V3: Final = "lower_face_audio_authority_checkpoint_v3_safe"
QUALIFICATION_NAME_V3: Final = "qualification.json"
RUNTIME_PROFILE_NAME_V3: Final = "runtime-profile.json"
SEED_REPORT_NAMES_V3: Final = {1701: "seed-1701.json", 2701: "seed-2701.json"}
CheckpointValue = JsonValue | torch.Tensor | dict[str, torch.Tensor] | dict[str, JsonValue]


class AuthorityCheckpointV3Error(RuntimeError): pass


def _state(raw: CheckpointValue | None) -> dict[str, torch.Tensor]:
    if type(raw) is not dict or set(raw) != set(STATE_SHAPES_V3):
        raise AuthorityCheckpointV3Error("authority-v3 model state keys are incompatible")
    state: dict[str, torch.Tensor] = {}
    for name, shape in STATE_SHAPES_V3.items():
        value = raw.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != torch.float32:
            raise AuthorityCheckpointV3Error("authority-v3 model tensor shape or dtype is incompatible")
        if not torch.isfinite(value).all():
            raise AuthorityCheckpointV3Error("authority-v3 model state is nonfinite")
        state[name] = value.detach().cpu().contiguous()
    return state


def _provenance(raw: JsonValue) -> AuthorityProvenanceV3:
    if type(raw) is not dict or set(raw) != {field.name for field in fields(AuthorityProvenanceV3)}:
        raise AuthorityCheckpointV3Error("authority-v3 provenance fields are incomplete")
    try:
        provenance = AuthorityProvenanceV3(
            manifest_sha256=string_field_v3(raw, "manifest_sha256"), catalog_sha256=string_field_v3(raw, "catalog_sha256"), preflight_binding_sha256=string_field_v3(raw, "preflight_binding_sha256"), mapping_contract_sha256=string_field_v3(raw, "mapping_contract_sha256"), cohort_sha256=string_field_v3(raw, "cohort_sha256"), config_sha256=string_field_v3(raw, "config_sha256"), code_sha256=string_field_v3(raw, "code_sha256"), dependency_sha256=string_field_v3(raw, "dependency_sha256"),
            runtime_profile_sha256=string_field_v3(raw, "runtime_profile_sha256"), h9_source_sha256=string_field_v3(raw, "h9_source_sha256"), h9_json_sha256=string_field_v3(raw, "h9_json_sha256"), cohort_seed=integer_field_v3(raw, "cohort_seed"), model_seed=integer_field_v3(raw, "model_seed"),
        )
        require_provenance_v3(provenance)
    except (TypeError, AuthorityReportV3Error) as error:
        raise AuthorityCheckpointV3Error(str(error)) from error
    return provenance


def _integer(payload: dict[str, CheckpointValue], name: str) -> int:
    value = payload.get(name)
    if type(value) is not int:
        raise AuthorityCheckpointV3Error(f"authority-v3 checkpoint field is malformed: {name}")
    return value


def _qualification(
    payload: dict[str, CheckpointValue], provenance: AuthorityProvenanceV3
) -> QualificationReportV3:
    fixed_val = payload.get("fixed_val_sample_ids_sha256")
    if not isinstance(fixed_val, str):
        raise AuthorityCheckpointV3Error("authority-v3 fixed validation binding is malformed")
    try:
        qualification = QualificationReportV3(
            cohort_seed=provenance.cohort_seed,
            model_seed=provenance.model_seed,
            cohort_sha256=provenance.cohort_sha256,
            fixed_val_sample_ids_sha256=fixed_val,
            train_count=_integer(payload, "train_count"),
            val_count=_integer(payload, "val_count"),
            test_count=_integer(payload, "test_count"),
            metrics=parse_metrics_v3(json.loads(json.dumps(payload.get("metrics"), allow_nan=False))),
        )
        require_qualification_v3(qualification, provenance)
    except AuthorityReportV3Error as error:
        raise AuthorityCheckpointV3Error(str(error)) from error
    return qualification


def _seed_hashes(paths: tuple[Path, ...]) -> dict[str, str]:
    by_name = {path.name: path for path in paths}
    if set(by_name) != set(SEED_REPORT_NAMES_V3.values()):
        raise AuthorityCheckpointV3Error("both registered authority-v3 seed reports are required")
    return {str(seed): file_sha256(by_name[name]) for seed, name in SEED_REPORT_NAMES_V3.items()}


def save_qualified_authority_checkpoint_v3(
    path: str | Path,
    report_path: str | Path,
    *,
    model: SequenceAuthorityScorerV3,
    qualification: QualificationReportV3,
    provenance: AuthorityProvenanceV3,
    runtime_profile_path: str | Path,
    seed_report_paths: tuple[Path, ...],
) -> Path:
    try:
        require_provenance_v3(provenance)
        require_qualification_v3(qualification, provenance)
    except AuthorityReportV3Error as error:
        raise AuthorityCheckpointV3Error(str(error)) from error
    if model.architecture_id != ARCHITECTURE_ID_V3:
        raise AuthorityCheckpointV3Error("wrong authority-v3 architecture")
    runtime_profile = Path(runtime_profile_path)
    if runtime_profile.name != RUNTIME_PROFILE_NAME_V3 or file_sha256(runtime_profile) != provenance.runtime_profile_sha256:
        raise AuthorityCheckpointV3Error("authority-v3 runtime profile binding is stale")
    by_name = {item.name: item for item in seed_report_paths}
    seed_hashes = _seed_hashes(seed_report_paths)
    for seed, name in SEED_REPORT_NAMES_V3.items():
        try:
            parse_seed_report_v3(read_json_v3(by_name[name]), expected_seed=seed, expected_qualification=qualification, expected_provenance=provenance)
        except AuthorityReportV3Error as error:
            raise AuthorityCheckpointV3Error(str(error)) from error
    state = _state(dict(model.state_dict()))
    destination = Path(path)
    report = Path(report_path)
    write_json_v3(report, qualification_payload_v3(qualification, provenance))
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_V3,
        "architecture_id": ARCHITECTURE_ID_V3,
        "qualified": True,
        "controlled_test_component": False,
        "model": state,
        "provenance": asdict(provenance),
        "metrics": [asdict(metric) for metric in qualification.metrics],
        "fixed_val_sample_ids_sha256": qualification.fixed_val_sample_ids_sha256,
        "train_count": qualification.train_count,
        "val_count": qualification.val_count,
        "test_count": qualification.test_count,
        "qualification_report_sha256": file_sha256(report),
        "seed_report_sha256": seed_hashes,
        "runtime_profile_sha256": provenance.runtime_profile_sha256,
        "h9_source_sha256": provenance.h9_source_sha256,
        "h9_json_sha256": provenance.h9_json_sha256,
    }
    _ = save_safe_checkpoint(destination, payload, architecture_id=ARCHITECTURE_ID_V3, stage_id="audio-authority-v3", source_manifest_sha256=provenance.manifest_sha256, index_file_sha256=provenance.catalog_sha256, model_config_sha256=provenance.config_sha256)
    sidecar_path = destination.with_name(f"{destination.name}.json")
    sidecar = read_json_v3(sidecar_path)
    if not isinstance(sidecar, dict):
        raise AuthorityCheckpointV3Error("authority-v3 sidecar is malformed")
    seed_names_json: dict[str, JsonValue] = {
        str(seed): name for seed, name in SEED_REPORT_NAMES_V3.items()
    }
    seed_hashes_json: dict[str, JsonValue] = dict(seed_hashes)
    additions: dict[str, JsonValue] = {
        "schema_version": CHECKPOINT_SCHEMA_V3,
        "qualification_report": report.name,
        "qualification_report_sha256": file_sha256(report),
        "runtime_profile": runtime_profile.name,
        "seed_reports": seed_names_json,
        "seed_report_sha256": seed_hashes_json,
        "fixed_val_sample_ids_sha256": qualification.fixed_val_sample_ids_sha256,
        "train_count": qualification.train_count,
        "val_count": qualification.val_count,
        "test_count": qualification.test_count,
    }
    additions.update(asdict(provenance))
    sidecar.update(additions)
    write_json_v3(sidecar_path, sidecar)
    return destination


def load_qualified_authority_checkpoint_v3(
    path: str | Path, *, expected_sha256: str
) -> SequenceAuthorityScorerV3:
    checkpoint = Path(path)
    try:
        payload = load_safe_checkpoint(checkpoint, expected_sha256=expected_sha256)
    except SafeCheckpointError as error:
        raise AuthorityCheckpointV3Error(str(error)) from error
    expected_keys = {
        "schema_version", "architecture_id", "qualified", "controlled_test_component",
        "model", "provenance", "metrics", "fixed_val_sample_ids_sha256",
        "train_count", "val_count", "test_count", "qualification_report_sha256",
        "seed_report_sha256", "runtime_profile_sha256", "h9_source_sha256", "h9_json_sha256",
    }
    if set(payload) != expected_keys:
        raise AuthorityCheckpointV3Error("authority-v3 checkpoint fields are incomplete")
    if (
        payload.get("schema_version") != CHECKPOINT_SCHEMA_V3
        or payload.get("architecture_id") != ARCHITECTURE_ID_V3
        or payload.get("qualified") is not True
        or payload.get("controlled_test_component") is not False
    ):
        raise AuthorityCheckpointV3Error("checkpoint is not production-qualified authority-v3")
    try:
        metadata = json.loads(json.dumps({name: value for name, value in payload.items() if name != "model"}, allow_nan=False))
        provenance = _provenance(metadata.get("provenance"))
        qualification = _qualification(metadata, provenance)
    except (TypeError, ValueError) as error:
        raise AuthorityCheckpointV3Error("authority-v3 metadata is malformed") from error
    raw_state = payload.get("model")
    if not isinstance(raw_state, dict) or any(
        not isinstance(name, str) or not isinstance(value, torch.Tensor)
        for name, value in raw_state.items()
    ):
        raise AuthorityCheckpointV3Error("authority-v3 model state is malformed")
    state = _state({name: value for name, value in raw_state.items() if isinstance(value, torch.Tensor)})
    sidecar_path = checkpoint.with_name(f"{checkpoint.name}.json")
    sidecar = read_json_v3(sidecar_path)
    if not isinstance(sidecar, dict):
        raise AuthorityCheckpointV3Error("authority-v3 sidecar is malformed")
    qualification_path = checkpoint.with_name(QUALIFICATION_NAME_V3)
    runtime_path = checkpoint.with_name(RUNTIME_PROFILE_NAME_V3)
    seed_paths = {seed: checkpoint.with_name(name) for seed, name in SEED_REPORT_NAMES_V3.items()}
    bindings = {
        "schema_version": CHECKPOINT_SCHEMA_V3,
        "architecture_id": ARCHITECTURE_ID_V3,
        "bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": file_sha256(checkpoint),
        "index_file_sha256": provenance.catalog_sha256,
        "model_config_sha256": provenance.config_sha256,
        "source_manifest_sha256": provenance.manifest_sha256,
        "stage_id": "audio-authority-v3",
        "qualification_report": QUALIFICATION_NAME_V3,
        "qualification_report_sha256": file_sha256(qualification_path),
        "runtime_profile": RUNTIME_PROFILE_NAME_V3,
        "seed_reports": {str(seed): name for seed, name in SEED_REPORT_NAMES_V3.items()},
        "seed_report_sha256": {str(seed): file_sha256(seed_paths[seed]) for seed in MODEL_SEEDS_V3},
        **asdict(provenance),
        "fixed_val_sample_ids_sha256": qualification.fixed_val_sample_ids_sha256,
        "train_count": qualification.train_count,
        "val_count": qualification.val_count,
        "test_count": qualification.test_count,
    }
    if sidecar != bindings:
        raise AuthorityCheckpointV3Error("authority-v3 checkpoint sidecar binding is stale")
    if payload.get("qualification_report_sha256") != bindings["qualification_report_sha256"]:
        raise AuthorityCheckpointV3Error("authority-v3 qualification report hash is stale")
    if payload.get("seed_report_sha256") != bindings["seed_report_sha256"]:
        raise AuthorityCheckpointV3Error("authority-v3 seed report hash is stale")
    if file_sha256(runtime_path) != provenance.runtime_profile_sha256:
        raise AuthorityCheckpointV3Error("authority-v3 runtime profile hash is stale")
    try:
        parse_qualification_report_v3(read_json_v3(qualification_path), expected_qualification=qualification, expected_provenance=provenance)
        for seed in MODEL_SEEDS_V3:
            parse_seed_report_v3(read_json_v3(seed_paths[seed]), expected_seed=seed, expected_qualification=qualification, expected_provenance=provenance)
    except AuthorityReportV3Error as error:
        raise AuthorityCheckpointV3Error(str(error)) from error
    model = SequenceAuthorityScorerV3()
    _ = model.load_state_dict(state, strict=True)
    return model.eval()


__all__ = [
    "AuthorityCheckpointV3Error", "load_qualified_authority_checkpoint_v3",
    "save_qualified_authority_checkpoint_v3",
]
