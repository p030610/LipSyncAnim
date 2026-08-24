from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal, Protocol

import torch

from .audio_authority_bundle_v3 import (
    CHECKPOINT_NAME_V3,
    validate_staged_bundle_v3,
    write_staged_bundle_manifest_v3,
)
from .audio_authority_checkpoint_v3 import save_qualified_authority_checkpoint_v3
from .audio_authority_loader_v3 import (
    parse_runtime_profile_v3,
    runtime_profile_sha256_v3,
)
from .audio_authority_metrics_v2 import (
    DomainMetricsV2,
    qualification_passes,
    require_qualified_metrics,
)
from .audio_authority_model_v3 import SequenceAuthorityScorerV3
from .audio_authority_report_v3 import (
    AuthorityProvenanceV3,
    JsonValue,
    QualificationReportV3,
    SeedReportV3,
    seed_report_payload_v3,
    write_json_v3,
)
from .checkpoint_lnet_v1 import file_sha256

MODEL_SEED_ORDER_V3: Final = (1701, 2701)
SELECTED_PROFILE_PAYLOAD_SHA256_V3: Final = "04eaa334753b28aae8dfba94a298fe8e384864c946694d533bba6b60b6e59122"
FailurePointV3 = Literal[
    "after_pilot", "during_seed_1701", "after_seed_1701_gate", "during_seed_2701",
    "after_seed_2701_gate", "after_fixed_repeat", "after_stage_seed_1701",
    "after_stage_seed_2701", "after_stage_runtime_profile", "after_stage_checkpoint",
    "after_stage_sidecar", "after_stage_qualification", "after_stage_bundle", "before_final_rename",
]


@dataclass(frozen=True, slots=True)
class AuthorityTransactionV3Error(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class PublicationRequestV3:
    output_dir: Path
    runtime_profile_path: Path
    manifest_sha256: str
    catalog_sha256: str
    preflight_binding_sha256: str
    mapping_contract_sha256: str
    cohort_sha256: str
    config_sha256: str
    code_sha256: str
    dependency_sha256: str
    h9_source_sha256: str
    h9_json_sha256: str
    cohort_seed: int
    fixed_val_sample_ids_sha256: str
    train_count: int
    val_count: int
    test_count: int


@dataclass(frozen=True, slots=True)
class SeedQualificationV3:
    model_seed: int
    model_state: Mapping[str, torch.Tensor]
    metrics: tuple[DomainMetricsV2, ...]
    history: tuple[float, ...]
    fixed_val_repeat_equal: bool
    selection_score: tuple[float, float]


class SeedRunnerV3(Protocol):
    def __call__(self, model_seed: int) -> SeedQualificationV3: ...


def _profile(request: PublicationRequestV3):
    try:
        raw = json.loads(request.runtime_profile_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise AuthorityTransactionV3Error(reason="runtime profile must be one JSON object")
        profile = parse_runtime_profile_v3(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RuntimeError, TypeError) as error:
        raise AuthorityTransactionV3Error(reason=f"runtime profile is invalid: {error}") from error
    if (
        profile.name != "w2p2"
        or runtime_profile_sha256_v3(profile) != SELECTED_PROFILE_PAYLOAD_SHA256_V3
    ):
        raise AuthorityTransactionV3Error(reason="runtime profile is not selected live-attested w2p2")
    return profile


def _require_request(request: PublicationRequestV3) -> None:
    if request.output_dir.exists():
        raise AuthorityTransactionV3Error(reason="production output path already exists")
    if request.cohort_seed != 523 or request.test_count != 0:
        raise AuthorityTransactionV3Error(reason="cohort seed 523 and zero test access are immutable")
    if (request.train_count, request.val_count) != (8192, 512):
        raise AuthorityTransactionV3Error(reason="production cohort counts are immutable")
    _profile(request)


def _require_integrity(result: SeedQualificationV3, expected_seed: int) -> None:
    if result.model_seed != expected_seed or not result.fixed_val_repeat_equal:
        raise AuthorityTransactionV3Error(reason="seed identity or fixed repeat is invalid")
    if len(result.history) != 8 or not torch.isfinite(torch.tensor(result.history)).all():
        raise AuthorityTransactionV3Error(reason="eight-epoch history is required and finite")
    score = (
        min(metric.win_rate for metric in result.metrics),
        min(metric.aggregate_margin for metric in result.metrics),
    )
    if result.selection_score != score:
        raise AuthorityTransactionV3Error(reason="minimum-domain selector binding is stale")
    model = SequenceAuthorityScorerV3()
    try:
        model.load_state_dict(result.model_state, strict=True)
    except RuntimeError as error:
        raise AuthorityTransactionV3Error(reason="seed-local v3 state is incompatible") from error
    if any(value.dtype != torch.float32 or not torch.isfinite(value).all() for value in result.model_state.values()):
        raise AuthorityTransactionV3Error(reason="seed-local v3 state is nonfinite or non-FP32")


def _require_qualified(result: SeedQualificationV3, expected_seed: int) -> None:
    _require_integrity(result, expected_seed)
    try:
        require_qualified_metrics(result.metrics)
    except RuntimeError as error:
        raise AuthorityTransactionV3Error(reason=str(error)) from error


def _inject(actual: FailurePointV3 | None, expected: str) -> None:
    if actual == expected:
        raise AuthorityTransactionV3Error(reason=f"injected transaction failure: {expected}")


def run_diagnostic_pilot_v3(
    request: PublicationRequestV3,
    *,
    runner: SeedRunnerV3,
    inject_failure: FailurePointV3 | None = None,
) -> Mapping[str, JsonValue]:
    _require_request(request)
    result = runner(1701)
    _require_integrity(result, 1701)
    _inject(inject_failure, "after_pilot")
    return {
        "schema_version": "lower_face_audio_authority_pilot_v3",
        "architecture_id": SequenceAuthorityScorerV3.architecture_id,
        "diagnostic_only": True,
        "production_bundle": False,
        "qualified": qualification_passes(result.metrics),
        "cohort_seed": request.cohort_seed,
        "model_seed": 1701,
        "test_count": request.test_count,
        "fixed_val_repeat_equal": result.fixed_val_repeat_equal,
        "history": list(result.history),
        "metrics": [asdict(metric) for metric in result.metrics],
    }


def _exercise_controlled_test_transaction_v3(
    output_dir: Path, *, runner: SeedRunnerV3, fail_after_stage: bool = False,
) -> Path:
    if output_dir.exists():
        raise AuthorityTransactionV3Error(reason="controlled fixture output already exists")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=output_dir.parent, prefix=".controlled-v3.work-"))
    try:
        result = runner(1701)
        if result.model_seed != 1701 or not torch.isfinite(torch.tensor(result.history)).all():
            raise AuthorityTransactionV3Error(reason="controlled fixture result is invalid")
        stage = work / "controlled-fixture"
        stage.mkdir()
        write_json_v3(stage / "controlled-transaction.json", {
            "schema_version": "lower_face_audio_authority_controlled_test_transaction_v3",
            "controlled_test_only": True, "production_bundle": False,
            "qualified": False, "model_seed": 1701, "history": list(result.history),
        })
        if fail_after_stage:
            raise AuthorityTransactionV3Error(reason="injected controlled fixture failure")
        os.replace(stage, output_dir)
        return output_dir
    except (OSError, RuntimeError, ValueError) as error:
        raise AuthorityTransactionV3Error(reason=str(error)) from error
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _provenance(request: PublicationRequestV3) -> AuthorityProvenanceV3:
    return AuthorityProvenanceV3(
        manifest_sha256=request.manifest_sha256,
        catalog_sha256=request.catalog_sha256,
        preflight_binding_sha256=request.preflight_binding_sha256,
        mapping_contract_sha256=request.mapping_contract_sha256,
        cohort_sha256=request.cohort_sha256, config_sha256=request.config_sha256,
        code_sha256=request.code_sha256, dependency_sha256=request.dependency_sha256,
        runtime_profile_sha256=file_sha256(request.runtime_profile_path),
        h9_source_sha256=request.h9_source_sha256,
        h9_json_sha256=request.h9_json_sha256, cohort_seed=523, model_seed=1701,
    )


def publish_qualified_bundle_v3(
    request: PublicationRequestV3,
    *,
    runner: SeedRunnerV3,
    inject_failure: FailurePointV3 | None = None,
) -> Path:
    _require_request(request)
    request.output_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(
        dir=request.output_dir.parent, prefix=f".{request.output_dir.name}.work-"
    ))
    try:
        results: list[SeedQualificationV3] = []
        for seed in MODEL_SEED_ORDER_V3:
            _inject(inject_failure, f"during_seed_{seed}")
            result = runner(seed)
            _require_qualified(result, seed)
            results.append(result)
            _inject(inject_failure, f"after_seed_{seed}_gate")
        _inject(inject_failure, "after_fixed_repeat")
        first = results[0]
        provenance = _provenance(request)
        qualification = QualificationReportV3(
            cohort_seed=523, model_seed=1701, cohort_sha256=request.cohort_sha256,
            fixed_val_sample_ids_sha256=request.fixed_val_sample_ids_sha256,
            train_count=request.train_count, val_count=request.val_count,
            test_count=0, metrics=first.metrics,
        )
        stage = work / "bundle"
        stage.mkdir()
        seed_paths: list[Path] = []
        for result in results:
            path = stage / f"seed-{result.model_seed}.json"
            write_json_v3(path, seed_report_payload_v3(
                SeedReportV3(result.model_seed, True, result.history, result.metrics),
                qualification, provenance,
            ))
            seed_paths.append(path)
            _inject(inject_failure, f"after_stage_seed_{result.model_seed}")
        runtime_path = stage / "runtime-profile.json"
        shutil.copyfile(request.runtime_profile_path, runtime_path)
        _inject(inject_failure, "after_stage_runtime_profile")
        model = SequenceAuthorityScorerV3()
        model.load_state_dict(first.model_state, strict=True)
        checkpoint = stage / CHECKPOINT_NAME_V3
        save_qualified_authority_checkpoint_v3(
            checkpoint, stage / "qualification.json", model=model,
            qualification=qualification, provenance=provenance,
            runtime_profile_path=runtime_path, seed_report_paths=tuple(seed_paths),
        )
        _inject(inject_failure, "after_stage_checkpoint")
        _inject(inject_failure, "after_stage_sidecar")
        _inject(inject_failure, "after_stage_qualification")
        write_staged_bundle_manifest_v3(stage)
        _inject(inject_failure, "after_stage_bundle")
        validate_staged_bundle_v3(stage)
        _inject(inject_failure, "before_final_rename")
        os.replace(stage, request.output_dir)
        return request.output_dir
    except (OSError, RuntimeError, ValueError) as error:
        raise AuthorityTransactionV3Error(reason=str(error)) from error
    finally:
        shutil.rmtree(work, ignore_errors=True)

