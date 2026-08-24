from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal, Mapping, Protocol

import torch

from .audio_authority_checkpoint_v2 import (
    AuthorityProvenanceV2,
    QualificationReportV2,
    load_qualified_authority_checkpoint_v2,
    save_qualified_authority_checkpoint_v2,
)
from .audio_authority_metrics_v2 import (
    DomainMetricsV2,
    qualification_passes,
    qualification_rank,
    require_qualified_metrics,
)
from .audio_authority_model_v2 import SequenceAuthorityScorerV2
from .checkpoint_lnet_v1 import file_sha256

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]

MODEL_SEED_ORDER_V2: Final = (1701, 2701)
FailurePointV2 = Literal[
    "after_seed_1701",
    "during_seed_2701",
    "after_seed_2701_subgate",
    "before_final_rename",
]


@dataclass(frozen=True, slots=True)
class AuthorityTransactionV2Error(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class PublicationRequestV2:
    output_dir: Path
    manifest_sha256: str
    catalog_sha256: str
    preflight_binding_sha256: str
    mapping_contract_sha256: str
    cohort_sha256: str
    config_sha256: str
    code_sha256: str
    dependency_sha256: str
    cohort_seed: int
    fixed_val_sample_ids_sha256: str
    train_count: int
    val_count: int
    test_count: int


@dataclass(frozen=True, slots=True)
class SeedQualificationV2:
    model_seed: int
    model_state: Mapping[str, torch.Tensor]
    metrics: tuple[DomainMetricsV2, ...]
    history: tuple[float, ...]
    fixed_val_repeat_equal: bool


class SeedRunnerV2(Protocol):
    def __call__(self, model_seed: int) -> SeedQualificationV2: ...


def _atomic_json(path: Path, payload: Mapping[str, JsonValue]) -> None:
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


def _require_request(request: PublicationRequestV2) -> None:
    if request.output_dir.exists():
        raise AuthorityTransactionV2Error(reason="production output path already exists")
    if request.cohort_seed != 523 or request.test_count != 0:
        raise AuthorityTransactionV2Error(reason="cohort seed 523 and zero test access are immutable")
    if request.train_count <= 0 or request.val_count <= 0:
        raise AuthorityTransactionV2Error(reason="train and fixed-val cohorts must be nonempty")


def _require_seed_result(result: SeedQualificationV2, expected_seed: int) -> None:
    if result.model_seed != expected_seed or not result.fixed_val_repeat_equal:
        raise AuthorityTransactionV2Error(reason="seed result or deterministic fixed-val repeat is invalid")
    require_qualified_metrics(result.metrics)
    if not result.history or not all(torch.isfinite(torch.tensor(result.history))):
        raise AuthorityTransactionV2Error(reason="seed training history is empty or nonfinite")
    model = SequenceAuthorityScorerV2()
    try:
        model.load_state_dict(result.model_state, strict=True)
    except RuntimeError as error:
        raise AuthorityTransactionV2Error(reason="seed-local model state is incompatible") from error
    if any(not torch.isfinite(value).all() for value in result.model_state.values()):
        raise AuthorityTransactionV2Error(reason="seed-local model state is nonfinite")


def _seed_report(result: SeedQualificationV2, request: PublicationRequestV2) -> Mapping[str, JsonValue]:
    return {
        "schema_version": "lower_face_audio_authority_seed_report_v2",
        "qualified": True,
        "controlled_test_component": False,
        "cohort_seed": request.cohort_seed,
        "cohort_sha256": request.cohort_sha256,
        "model_seed": result.model_seed,
        "fixed_val_repeat_equal": result.fixed_val_repeat_equal,
        "history": list(result.history),
        "metrics": [asdict(metric) for metric in result.metrics],
        "test_count": request.test_count,
    }


def _write_diagnostic(
    request: PublicationRequestV2,
    reason: str,
    candidate: SeedQualificationV2 | None,
) -> None:
    diagnostic = request.output_dir.with_name(f"{request.output_dir.name}.diagnostic.json")
    candidate_payload = None if candidate is None else {
        "model_seed": candidate.model_seed,
        "fixed_val_repeat_equal": candidate.fixed_val_repeat_equal,
        "history": list(candidate.history),
        "metrics": [asdict(metric) for metric in candidate.metrics],
        "candidate_qualified": qualification_passes(candidate.metrics),
    }
    _atomic_json(diagnostic, {
        "schema_version": "lower_face_audio_authority_diagnostic_v2",
        "qualified": False,
        "production_bundle": False,
        "reason": reason,
        "cohort_seed": request.cohort_seed,
        "test_count": request.test_count,
        "candidate": candidate_payload,
    })


def _inject(actual: FailurePointV2 | None, expected: FailurePointV2) -> None:
    if actual == expected:
        raise AuthorityTransactionV2Error(reason=f"injected transaction failure: {expected}")


def publish_qualified_bundle_v2(
    request: PublicationRequestV2,
    *,
    runner: SeedRunnerV2,
    inject_failure: FailurePointV2 | None = None,
) -> Path:
    _require_request(request)
    request.output_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(
        dir=request.output_dir.parent, prefix=f".{request.output_dir.name}.work-"
    ))
    diagnostic_candidate: SeedQualificationV2 | None = None
    try:
        results: list[SeedQualificationV2] = []
        first = runner(1701)
        diagnostic_candidate = first
        _require_seed_result(first, 1701)
        results.append(first)
        torch.save(dict(first.model_state), work / "seed-1701.state.pth")
        _inject(inject_failure, "after_seed_1701")
        _inject(inject_failure, "during_seed_2701")
        second = runner(2701)
        diagnostic_candidate = second
        _require_seed_result(second, 2701)
        results.append(second)
        torch.save(dict(second.model_state), work / "seed-2701.state.pth")
        _inject(inject_failure, "after_seed_2701_subgate")

        stage = work / "bundle"
        stage.mkdir()
        seed_hashes: list[tuple[int, str]] = []
        for result in results:
            report_path = stage / f"seed-{result.model_seed}.json"
            _atomic_json(report_path, _seed_report(result, request))
            seed_hashes.append((result.model_seed, file_sha256(report_path)))
        model = SequenceAuthorityScorerV2()
        model.load_state_dict(first.model_state, strict=True)
        provenance = AuthorityProvenanceV2(
            manifest_sha256=request.manifest_sha256,
            catalog_sha256=request.catalog_sha256,
            preflight_binding_sha256=request.preflight_binding_sha256,
            mapping_contract_sha256=request.mapping_contract_sha256,
            cohort_sha256=request.cohort_sha256,
            config_sha256=request.config_sha256,
            code_sha256=request.code_sha256,
            dependency_sha256=request.dependency_sha256,
            cohort_seed=request.cohort_seed,
            model_seed=1701,
        )
        qualification = QualificationReportV2(
            cohort_seed=request.cohort_seed,
            model_seed=1701,
            cohort_sha256=request.cohort_sha256,
            fixed_val_sample_ids_sha256=request.fixed_val_sample_ids_sha256,
            train_count=request.train_count,
            val_count=request.val_count,
            test_count=request.test_count,
            metrics=first.metrics,
        )
        checkpoint = stage / "lower_face_audio_authority_scorer_v2.pth"
        save_qualified_authority_checkpoint_v2(
            checkpoint, stage / "qualification.json", model=model,
            qualification=qualification, provenance=provenance,
            seed_report_sha256=tuple(seed_hashes),
        )
        checkpoint_sha = file_sha256(checkpoint)
        load_qualified_authority_checkpoint_v2(checkpoint, expected_sha256=checkpoint_sha)
        ranked = sorted(
            results, key=lambda result: (qualification_rank(result.metrics), -result.model_seed),
            reverse=True,
        )
        artifact_names = (
            "lower_face_audio_authority_scorer_v2.pth",
            "lower_face_audio_authority_scorer_v2.pth.json",
            "qualification.json", "seed-1701.json", "seed-2701.json",
        )
        _atomic_json(stage / "bundle.json", {
            "schema_version": "lower_face_audio_authority_bundle_v2",
            "qualified": True,
            "cohort_seed": request.cohort_seed,
            "cohort_sha256": request.cohort_sha256,
            "model_seeds": list(MODEL_SEED_ORDER_V2),
            "ranked_model_seeds": [result.model_seed for result in ranked],
            "published_model_seed": 1701,
            "test_count": request.test_count,
            "artifacts": {name: file_sha256(stage / name) for name in artifact_names},
        })
        _inject(inject_failure, "before_final_rename")
        os.replace(stage, request.output_dir)
        return request.output_dir
    except (RuntimeError, OSError, ValueError) as error:
        reason = str(error)
        _write_diagnostic(request, reason, diagnostic_candidate)
        raise AuthorityTransactionV2Error(reason=reason) from error
    finally:
        shutil.rmtree(work, ignore_errors=True)


__all__ = [
    "AuthorityTransactionV2Error", "FailurePointV2", "PublicationRequestV2",
    "SeedQualificationV2", "publish_qualified_bundle_v2",
]
