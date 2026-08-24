from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Mapping, cast

import torch

from .audio_authority_model_v2 import ARCHITECTURE_ID_V2, SequenceAuthorityScorerV2
from .audio_authority_report_v2 import (
    AuthorityProvenanceV2,
    AuthorityReportV2Error,
    QualificationReportV2,
    parse_metrics_v2,
    parse_qualification_report_v2,
    qualification_payload_v2,
    require_provenance_v2,
    require_qualification_v2,
)
from .checkpoint_lnet_v1 import (
    SafeCheckpointError,
    file_sha256,
    load_safe_checkpoint,
    require_sha256,
    save_safe_checkpoint,
)

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
CheckpointValue = JsonValue | torch.Tensor | dict[str, torch.Tensor]

CHECKPOINT_SCHEMA_V2: Final = "lower_face_audio_authority_checkpoint_v2_safe"
MODEL_SEEDS_V2: Final = frozenset({1701, 2701})


@dataclass(frozen=True, slots=True)
class AuthorityCheckpointV2Error(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


def _atomic_json(path: Path, payload: Mapping[str, JsonValue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_qualified_authority_checkpoint_v2(
    path: str | Path,
    report_path: str | Path,
    *,
    model: SequenceAuthorityScorerV2,
    qualification: QualificationReportV2,
    provenance: AuthorityProvenanceV2,
    seed_report_sha256: tuple[tuple[int, str], ...],
) -> Path:
    if model.architecture_id != ARCHITECTURE_ID_V2:
        raise AuthorityCheckpointV2Error(reason="wrong authority v2 architecture")
    try:
        require_provenance_v2(provenance)
        require_qualification_v2(qualification, provenance)
    except AuthorityReportV2Error as error:
        raise AuthorityCheckpointV2Error(reason=str(error)) from error
    seed_hashes = dict(seed_report_sha256)
    if set(seed_hashes) != MODEL_SEEDS_V2:
        raise AuthorityCheckpointV2Error(reason="both fixed model-seed reports are required")
    for seed, digest in seed_hashes.items():
        try:
            require_sha256(digest, f"seed {seed} report")
        except SafeCheckpointError as error:
            raise AuthorityCheckpointV2Error(reason=str(error)) from error
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    if any(not torch.isfinite(tensor).all() for tensor in state.values()):
        raise AuthorityCheckpointV2Error(reason="nonfinite authority v2 model state")
    destination = Path(path)
    report = Path(report_path)
    _atomic_json(report, qualification_payload_v2(qualification, provenance))
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_V2,
        "architecture_id": ARCHITECTURE_ID_V2,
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
        "seed_report_sha256": {str(seed): digest for seed, digest in seed_hashes.items()},
    }
    save_safe_checkpoint(
        destination, payload, architecture_id=ARCHITECTURE_ID_V2,
        stage_id="audio-authority-v2", source_manifest_sha256=provenance.manifest_sha256,
        index_file_sha256=provenance.catalog_sha256,
        model_config_sha256=provenance.config_sha256,
    )
    sidecar_path = destination.with_name(f"{destination.name}.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar.update({
        "schema_version": CHECKPOINT_SCHEMA_V2,
        "qualification_report": report.name,
        "qualification_report_sha256": file_sha256(report),
        "manifest_sha256": provenance.manifest_sha256,
        "catalog_sha256": provenance.catalog_sha256,
        "preflight_binding_sha256": provenance.preflight_binding_sha256,
        "mapping_contract_sha256": provenance.mapping_contract_sha256,
        "cohort_sha256": provenance.cohort_sha256,
        "config_sha256": provenance.config_sha256,
        "code_sha256": provenance.code_sha256,
        "dependency_sha256": provenance.dependency_sha256,
        "cohort_seed": provenance.cohort_seed,
        "model_seed": provenance.model_seed,
        "fixed_val_sample_ids_sha256": qualification.fixed_val_sample_ids_sha256,
        "train_count": qualification.train_count,
        "val_count": qualification.val_count,
        "test_count": qualification.test_count,
    })
    _atomic_json(sidecar_path, sidecar)
    return destination


def _parse_provenance(raw: JsonValue) -> AuthorityProvenanceV2:
    if not isinstance(raw, dict):
        raise AuthorityCheckpointV2Error(reason="checkpoint provenance is malformed")
    try:
        provenance = AuthorityProvenanceV2(**raw)
    except (TypeError, KeyError) as error:
        raise AuthorityCheckpointV2Error(reason="checkpoint provenance is malformed") from error
    try:
        require_provenance_v2(provenance)
    except AuthorityReportV2Error as error:
        raise AuthorityCheckpointV2Error(reason=str(error)) from error
    return provenance


def _checkpoint_qualification(
    payload: Mapping[str, CheckpointValue], provenance: AuthorityProvenanceV2
) -> QualificationReportV2:
    fixed_val = payload.get("fixed_val_sample_ids_sha256")
    counts = tuple(payload.get(name) for name in ("train_count", "val_count", "test_count"))
    if not isinstance(fixed_val, str) or any(type(value) is not int for value in counts):
        raise AuthorityCheckpointV2Error(reason="checkpoint qualification binding is malformed")
    try:
        metrics = parse_metrics_v2(cast(JsonValue, payload.get("metrics")))
        qualification = QualificationReportV2(
            cohort_seed=provenance.cohort_seed, model_seed=provenance.model_seed,
            cohort_sha256=provenance.cohort_sha256, fixed_val_sample_ids_sha256=fixed_val,
            train_count=cast(int, counts[0]), val_count=cast(int, counts[1]),
            test_count=cast(int, counts[2]), metrics=metrics,
        )
        require_qualification_v2(qualification, provenance)
    except AuthorityReportV2Error as error:
        raise AuthorityCheckpointV2Error(reason=str(error)) from error
    return qualification


def load_qualified_authority_checkpoint_v2(
    path: str | Path, *, expected_sha256: str
) -> SequenceAuthorityScorerV2:
    checkpoint = Path(path)
    try:
        payload = load_safe_checkpoint(checkpoint, expected_sha256=expected_sha256)
    except SafeCheckpointError as error:
        raise AuthorityCheckpointV2Error(reason=str(error)) from error
    if payload.get("schema_version") != CHECKPOINT_SCHEMA_V2:
        raise AuthorityCheckpointV2Error(reason="wrong authority v2 checkpoint schema")
    if payload.get("architecture_id") != ARCHITECTURE_ID_V2:
        raise AuthorityCheckpointV2Error(reason="wrong authority v2 architecture")
    if payload.get("qualified") is not True or payload.get("controlled_test_component") is not False:
        raise AuthorityCheckpointV2Error(reason="checkpoint is unqualified or controlled")
    provenance = _parse_provenance(cast(JsonValue, payload.get("provenance")))
    qualification = _checkpoint_qualification(cast(Mapping[str, CheckpointValue], payload), provenance)
    sidecar_path = checkpoint.with_name(f"{checkpoint.name}.json")
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        report = checkpoint.with_name(str(sidecar["qualification_report"]))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError) as error:
        raise AuthorityCheckpointV2Error(reason="checkpoint sidecar is missing or malformed") from error
    bindings = {
        "schema_version": CHECKPOINT_SCHEMA_V2,
        "architecture_id": ARCHITECTURE_ID_V2,
        "checkpoint_sha256": file_sha256(checkpoint),
        "qualification_report_sha256": payload.get("qualification_report_sha256"),
        "manifest_sha256": provenance.manifest_sha256,
        "catalog_sha256": provenance.catalog_sha256,
        "preflight_binding_sha256": provenance.preflight_binding_sha256,
        "mapping_contract_sha256": provenance.mapping_contract_sha256,
        "cohort_sha256": provenance.cohort_sha256,
        "config_sha256": provenance.config_sha256,
        "code_sha256": provenance.code_sha256,
        "dependency_sha256": provenance.dependency_sha256,
        "cohort_seed": provenance.cohort_seed,
        "model_seed": provenance.model_seed,
        "fixed_val_sample_ids_sha256": qualification.fixed_val_sample_ids_sha256,
        "train_count": qualification.train_count,
        "val_count": qualification.val_count,
        "test_count": qualification.test_count,
    }
    if any(sidecar.get(name) != value for name, value in bindings.items()):
        raise AuthorityCheckpointV2Error(reason="checkpoint sidecar binding is stale")
    try:
        if file_sha256(report) != sidecar["qualification_report_sha256"]:
            raise AuthorityCheckpointV2Error(reason="qualification report hash is stale")
        report_payload = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError) as error:
        raise AuthorityCheckpointV2Error(reason="qualification report is missing or malformed") from error
    try:
        parse_qualification_report_v2(
            cast(JsonValue, report_payload), expected_qualification=qualification,
            expected_provenance=provenance,
        )
    except AuthorityReportV2Error as error:
        raise AuthorityCheckpointV2Error(reason=str(error)) from error
    state = payload.get("model")
    if not isinstance(state, dict) or any(
        not isinstance(value, torch.Tensor) or not torch.isfinite(value).all()
        for value in state.values()
    ):
        raise AuthorityCheckpointV2Error(reason="authority v2 model state is malformed or nonfinite")
    model = SequenceAuthorityScorerV2()
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise AuthorityCheckpointV2Error(reason="authority v2 model tensor shapes are incompatible") from error
    return model.eval()


__all__ = [
    "AuthorityCheckpointV2Error", "AuthorityProvenanceV2", "QualificationReportV2",
    "load_qualified_authority_checkpoint_v2", "save_qualified_authority_checkpoint_v2",
]
