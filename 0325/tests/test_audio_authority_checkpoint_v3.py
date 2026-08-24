from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import pytest
import torch
from lower_face_generator_v2.audio_authority_metrics_v2 import DomainMetricsV2
from lower_face_generator_v2.audio_authority_model_v3 import SequenceAuthorityScorerV3

if TYPE_CHECKING:
    from lower_face_generator_v2.audio_authority_report_v3 import JsonValue


def _module(name: str) -> ModuleType:
    qualified = f"lower_face_generator_v2.{name}"
    assert importlib.util.find_spec(qualified) is not None, (
        f"missing Task 8i authority-v3 trust module: {qualified}"
    )
    return importlib.import_module(qualified)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _metric(domain: str) -> DomainMetricsV2:
    return DomainMetricsV2(
        domain=domain, pair_count=4, win_count=3, matched_mean=0.1,
        temporal_mean=0.18, cross_mean=0.18, order_mean=0.16, swap_mean=0.17,
        win_rate=0.75, aggregate_margin=0.08,
    )


def _write_json(path: Path, payload: JsonValue) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, allow_nan=False), encoding="utf-8")


def _stage(tmp_path: Path) -> tuple[Path, Path]:
    report = _module("audio_authority_report_v3")
    checkpoint = _module("audio_authority_checkpoint_v3")
    bundle = _module("audio_authority_bundle_v3")
    stage = tmp_path / "isolated-schema-fixture"
    stage.mkdir()
    runtime_profile = stage / "runtime-profile.json"
    _write_json(runtime_profile, {"schema_version": "runtime-v3", "device": "cpu"})
    provenance = report.AuthorityProvenanceV3(
        manifest_sha256=_sha("manifest"), catalog_sha256=_sha("catalog"),
        preflight_binding_sha256=_sha("preflight"), mapping_contract_sha256=_sha("mapping"),
        cohort_sha256=_sha("cohort"), config_sha256=_sha("config"),
        code_sha256=_sha("code"), dependency_sha256=_sha("dependency"),
        runtime_profile_sha256=hashlib.sha256(runtime_profile.read_bytes()).hexdigest(),
        h9_source_sha256=_sha("h9-source"), h9_json_sha256=_sha("h9-json"),
        cohort_seed=523, model_seed=1701,
    )
    qualification = report.QualificationReportV3(
        cohort_seed=523, model_seed=1701, cohort_sha256=_sha("cohort"),
        fixed_val_sample_ids_sha256=_sha("fixed-val"), train_count=16,
        val_count=8, test_count=0, metrics=(_metric("hdtf"), _metric("voxceleb2")),
    )
    seed_paths: list[Path] = []
    for seed in (1701, 2701):
        seed_report = report.SeedReportV3(
            model_seed=seed, fixed_val_repeat_equal=True, history=(0.3, 0.2),
            metrics=(_metric("hdtf"), _metric("voxceleb2")),
        )
        seed_path = stage / f"seed-{seed}.json"
        _write_json(seed_path, report.seed_report_payload_v3(seed_report, qualification, provenance))
        seed_paths.append(seed_path)
    model_path = stage / "lower_face_audio_authority_scorer_v3.pth"
    torch.manual_seed(1701)
    checkpoint.save_qualified_authority_checkpoint_v3(
        model_path,
        stage / "qualification.json",
        model=SequenceAuthorityScorerV3(),
        qualification=qualification,
        provenance=provenance,
        runtime_profile_path=runtime_profile,
        seed_report_paths=tuple(seed_paths),
    )
    bundle.write_staged_bundle_manifest_v3(stage)
    return stage, model_path


def test_safe_v3_round_trip_and_complete_staged_bundle(tmp_path: Path) -> None:
    checkpoint = _module("audio_authority_checkpoint_v3")
    bundle = _module("audio_authority_bundle_v3")
    stage, model_path = _stage(tmp_path)
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()

    loaded = checkpoint.load_qualified_authority_checkpoint_v3(
        model_path, expected_sha256=digest
    )
    manifest = bundle.validate_staged_bundle_v3(stage)

    assert loaded.architecture_id.endswith("token_local_alignment17")
    assert manifest.published_model_seed == 1701
    assert manifest.model_seeds == (1701, 2701)
    assert {path.name for path in stage.iterdir()} == {
        "lower_face_audio_authority_scorer_v3.pth",
        "lower_face_audio_authority_scorer_v3.pth.json",
        "qualification.json", "seed-1701.json", "seed-2701.json",
        "runtime-profile.json", "bundle.json",
    }


@pytest.mark.parametrize(
    ("field", "replacement"),
    (
        ("schema_version", "lower_face_audio_authority_checkpoint_v2_safe"),
        ("architecture_id", "lower_face_audio_authority_scorer_v2_geometry17_wav2vec17"),
        ("qualified", False),
        ("controlled_test_component", True),
        ("h9_source_sha256", _sha("stale-h9")),
        ("runtime_profile_sha256", _sha("stale-runtime")),
        ("test_count", 1),
    ),
)
def test_hash_consistent_checkpoint_attacks_fail_closed(
    tmp_path: Path, field: str, replacement: str | int | bool
) -> None:
    checkpoint = _module("audio_authority_checkpoint_v3")
    _, model_path = _stage(tmp_path)
    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    payload[field] = replacement
    torch.save(payload, model_path)
    sidecar_path = model_path.with_name(f"{model_path.name}.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["checkpoint_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    _write_json(sidecar_path, sidecar)

    with pytest.raises(checkpoint.AuthorityCheckpointV3Error):
        checkpoint.load_qualified_authority_checkpoint_v3(
            model_path, expected_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest()
        )


@pytest.mark.parametrize("attack", ("unknown_state", "wrong_shape", "nonfinite"))
def test_exact_finite_v3_state_is_required(tmp_path: Path, attack: str) -> None:
    checkpoint = _module("audio_authority_checkpoint_v3")
    _, model_path = _stage(tmp_path)
    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    state = payload["model"]
    assert isinstance(state, dict)
    if attack == "unknown_state":
        state["v2.pooling"] = torch.zeros(1)
    elif attack == "wrong_shape":
        state["shift_logits"] = torch.zeros(4)
    else:
        state["shift_logits"][0] = float("nan")
    torch.save(payload, model_path)

    with pytest.raises(checkpoint.AuthorityCheckpointV3Error):
        checkpoint.load_qualified_authority_checkpoint_v3(
            model_path, expected_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest()
        )


@pytest.mark.parametrize("attack_dtype", (torch.int64, torch.bool, torch.float64))
def test_non_fp32_state_is_rejected_before_model_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attack_dtype: torch.dtype
) -> None:
    checkpoint = _module("audio_authority_checkpoint_v3")
    _, model_path = _stage(tmp_path)
    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    state = payload["model"]
    assert isinstance(state, dict)
    state["shift_logits"] = torch.zeros(3, dtype=attack_dtype)
    torch.save(payload, model_path)
    sidecar_path = model_path.with_name(f"{model_path.name}.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["checkpoint_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    sidecar["bytes"] = model_path.stat().st_size
    _write_json(sidecar_path, sidecar)
    constructor_calls: list[bool] = []

    def constructor_sentinel() -> SequenceAuthorityScorerV3:
        constructor_calls.append(True)
        raise AssertionError("model constructed before dtype rejection")

    monkeypatch.setattr(checkpoint, "SequenceAuthorityScorerV3", constructor_sentinel)
    with pytest.raises(checkpoint.AuthorityCheckpointV3Error):
        checkpoint.load_qualified_authority_checkpoint_v3(
            model_path, expected_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest()
        )
    assert constructor_calls == []


@pytest.mark.parametrize(
    "member",
    (
        "lower_face_audio_authority_scorer_v3.pth",
        "lower_face_audio_authority_scorer_v3.pth.json",
        "qualification.json", "seed-1701.json", "seed-2701.json",
        "runtime-profile.json", "bundle.json",
    ),
)
@pytest.mark.parametrize("operation", ("remove", "mutate"))
def test_missing_or_mutated_staged_member_fails_closed(
    tmp_path: Path, member: str, operation: str
) -> None:
    bundle = _module("audio_authority_bundle_v3")
    stage, _ = _stage(tmp_path)
    target = stage / member
    if operation == "remove":
        target.unlink()
    else:
        target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(bundle.AuthorityBundleV3Error):
        bundle.validate_staged_bundle_v3(stage)


def test_v2_h9_unsafe_and_partial_payloads_fail_closed(tmp_path: Path) -> None:
    checkpoint = _module("audio_authority_checkpoint_v3")
    model_path = tmp_path / "attack.pth"
    for payload in (
        {"schema_version": "lower_face_audio_authority_checkpoint_v2_safe"},
        {"architecture_id": "h9-token-local-alignment-probe"},
        {"schema_version": "v3", "model": {"unsafe": Path("object")}},
    ):
        torch.save(payload, model_path)
        with pytest.raises(checkpoint.AuthorityCheckpointV3Error):
            checkpoint.load_qualified_authority_checkpoint_v3(
                model_path,
                expected_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
            )
