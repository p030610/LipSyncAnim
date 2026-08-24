from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch


def _module(name: str):
    qualified = f"lower_face_generator_v2.{name}"
    assert importlib.util.find_spec(qualified) is not None, f"missing Task 8e module: {qualified}"
    return importlib.import_module(qualified)


def _metrics(domain: str, *, win: float = 0.75, margin: float = 0.08):
    module = _module("audio_authority_metrics_v2")
    return module.DomainMetricsV2(
        domain=domain,
        pair_count=4,
        win_count=3,
        matched_mean=0.10,
        temporal_mean=0.18,
        cross_mean=0.18,
        order_mean=0.16,
        swap_mean=0.17,
        win_rate=win,
        aggregate_margin=margin,
    )


def _provenance():
    module = _module("audio_authority_checkpoint_v2")
    sha = lambda value: hashlib.sha256(value.encode()).hexdigest()
    return module.AuthorityProvenanceV2(
        manifest_sha256=sha("manifest"),
        catalog_sha256=sha("catalog"),
        preflight_binding_sha256=sha("preflight"),
        mapping_contract_sha256=sha("mapping"),
        cohort_sha256=sha("cohort"),
        config_sha256=sha("config"),
        code_sha256=sha("code"),
        dependency_sha256=sha("dependency"),
        cohort_seed=523,
        model_seed=1701,
    )


def _report():
    module = _module("audio_authority_checkpoint_v2")
    return module.QualificationReportV2(
        cohort_seed=523,
        model_seed=1701,
        cohort_sha256=_provenance().cohort_sha256,
        fixed_val_sample_ids_sha256=hashlib.sha256(b"val").hexdigest(),
        train_count=16,
        val_count=8,
        test_count=0,
        metrics=(_metrics("hdtf"), _metrics("voxceleb2")),
    )


def test_exact_sequence_architecture_is_order_sensitive_and_bounded() -> None:
    module = _module("audio_authority_model_v2")
    torch.manual_seed(523)
    model = module.SequenceAuthorityScorerV2()
    audio = torch.randn(3, 17, 768, requires_grad=True)
    geometry = torch.randn(3, 17, 80, requires_grad=True)

    distance = model(audio, geometry, diagnostic_geometry81=torch.randn(3, 81))
    reversed_distance = model(audio.flip(1), geometry)
    distance.sum().backward()

    assert model.architecture_id == "lower_face_audio_authority_scorer_v2_geometry17_wav2vec17"
    assert distance.shape == (3,)
    assert not torch.allclose(distance, reversed_distance, rtol=1e-5, atol=1e-6)
    assert audio.grad is not None and torch.isfinite(audio.grad).all()
    assert geometry.grad is not None and torch.isfinite(geometry.grad).all()
    assert sum(parameter.numel() for parameter in model.parameters()) <= 200_000
    assert sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()) < 1024 * 1024


@pytest.mark.parametrize(
    ("audio_shape", "geometry_shape", "diagnostic_shape"),
    (((2, 16, 768), (2, 17, 80), None), ((2, 17, 768), (2, 17, 81), None),
     ((2, 17, 768), (2, 17, 80), (2, 80))),
)
def test_sequence_architecture_rejects_every_wrong_shape(
    audio_shape: tuple[int, ...], geometry_shape: tuple[int, ...],
    diagnostic_shape: tuple[int, ...] | None,
) -> None:
    module = _module("audio_authority_model_v2")
    diagnostic = None if diagnostic_shape is None else torch.randn(diagnostic_shape)
    with pytest.raises(module.AuthorityInputErrorV2):
        module.SequenceAuthorityScorerV2()(
            torch.randn(audio_shape), torch.randn(geometry_shape), diagnostic_geometry81=diagnostic
        )


def test_ranking_loss_has_exact_weights_and_is_deterministic() -> None:
    module = _module("audio_authority_model_v2")
    distances = module.AuthorityDistancesV2(
        matched=torch.tensor([0.1, 0.2]), temporal=torch.tensor([0.3, 0.1]),
        cross=torch.tensor([0.4, 0.2]), order=torch.tensor([0.2, 0.3]),
        swap=torch.tensor([0.5, 0.1]),
    )
    first = module.authority_ranking_loss(distances)
    second = module.authority_ranking_loss(distances)
    expected = sum(
        weight * torch.relu(torch.tensor(0.15) + distances.matched - negative).mean()
        for weight, negative in ((1.0, distances.temporal), (1.0, distances.cross),
                                 (0.25, distances.order), (0.25, distances.swap))
    )
    assert torch.equal(first, second)
    assert torch.allclose(first, expected)


@pytest.mark.parametrize(("win", "margin"), ((0.7, 0.05), (0.699999, 0.05), (0.7, 0.049999)))
def test_both_domain_predicate_preserves_exact_boundaries(win: float, margin: float) -> None:
    module = _module("audio_authority_metrics_v2")
    metrics = (_metrics("hdtf", win=win, margin=margin), _metrics("voxceleb2"))
    assert module.qualification_passes(metrics) is (win >= 0.7 and margin >= 0.05)


def test_metrics_reject_one_domain_nonfinite_and_controlled() -> None:
    module = _module("audio_authority_metrics_v2")
    with pytest.raises(module.QualificationErrorV2):
        module.require_qualified_metrics((_metrics("hdtf"),))
    with pytest.raises(module.QualificationErrorV2):
        module.require_qualified_metrics(
            (replace(_metrics("hdtf"), matched_mean=float("nan")), _metrics("voxceleb2"))
        )
    with pytest.raises(module.QualificationErrorV2):
        module.require_qualified_metrics(
            (_metrics("hdtf"), _metrics("voxceleb2")), controlled_test_component=True
        )


def test_safe_checkpoint_round_trip_binds_report_sidecar_and_seed(tmp_path: Path) -> None:
    model_module = _module("audio_authority_model_v2")
    checkpoint_module = _module("audio_authority_checkpoint_v2")
    checkpoint = tmp_path / "authority-v2.pth"
    report = tmp_path / "qualification.json"
    checkpoint_module.save_qualified_authority_checkpoint_v2(
        checkpoint, report, model=model_module.SequenceAuthorityScorerV2(),
        qualification=_report(), provenance=_provenance(),
        seed_report_sha256=((1701, hashlib.sha256(b"seed-1701").hexdigest()),
                            (2701, hashlib.sha256(b"seed-2701").hexdigest())),
    )
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    loaded = checkpoint_module.load_qualified_authority_checkpoint_v2(
        checkpoint, expected_sha256=digest
    )

    assert loaded.architecture_id == model_module.ARCHITECTURE_ID_V2
    assert json.loads(report.read_text(encoding="utf-8"))["test_count"] == 0
    assert checkpoint.with_name(f"{checkpoint.name}.json").is_file()


@pytest.mark.parametrize(
    "attack", ("schema", "architecture", "qualified", "controlled", "state_nonfinite", "state_shape")
)
def test_checkpoint_payload_attacks_fail_closed(tmp_path: Path, attack: str) -> None:
    model_module = _module("audio_authority_model_v2")
    checkpoint_module = _module("audio_authority_checkpoint_v2")
    checkpoint = tmp_path / "authority-v2.pth"
    report = tmp_path / "qualification.json"
    checkpoint_module.save_qualified_authority_checkpoint_v2(
        checkpoint, report, model=model_module.SequenceAuthorityScorerV2(),
        qualification=_report(), provenance=_provenance(),
        seed_report_sha256=((1701, hashlib.sha256(b"one").hexdigest()),
                            (2701, hashlib.sha256(b"two").hexdigest())),
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if attack == "state_nonfinite":
        key = next(iter(payload["model"]))
        payload["model"][key].flatten()[0] = float("nan")
    elif attack == "state_shape":
        key = next(iter(payload["model"]))
        payload["model"][key] = payload["model"][key].flatten()[:1]
    else:
        field = {"schema": "schema_version", "architecture": "architecture_id",
                 "qualified": "qualified", "controlled": "controlled_test_component"}[attack]
        payload[field] = False if attack == "qualified" else True if attack == "controlled" else "wrong"
    torch.save(payload, checkpoint)
    with pytest.raises(checkpoint_module.AuthorityCheckpointV2Error):
        checkpoint_module.load_qualified_authority_checkpoint_v2(
            checkpoint, expected_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        )


def test_checkpoint_rejects_stale_or_missing_report_and_v1(tmp_path: Path) -> None:
    checkpoint_module = _module("audio_authority_checkpoint_v2")
    v1 = tmp_path / "v1.pth"
    torch.save({"architecture_id": "lower_face_audio_authority_scorer_v1"}, v1)
    with pytest.raises(checkpoint_module.AuthorityCheckpointV2Error):
        checkpoint_module.load_qualified_authority_checkpoint_v2(
            v1, expected_sha256=hashlib.sha256(v1.read_bytes()).hexdigest()
        )


@pytest.mark.parametrize("attack", ("missing_report", "stale_report", "stale_sidecar"))
def test_checkpoint_report_and_sidecar_attacks_fail_closed(tmp_path: Path, attack: str) -> None:
    model_module = _module("audio_authority_model_v2")
    checkpoint_module = _module("audio_authority_checkpoint_v2")
    checkpoint = tmp_path / "authority-v2.pth"
    report = tmp_path / "qualification.json"
    checkpoint_module.save_qualified_authority_checkpoint_v2(
        checkpoint, report, model=model_module.SequenceAuthorityScorerV2(),
        qualification=_report(), provenance=_provenance(),
        seed_report_sha256=((1701, hashlib.sha256(b"one").hexdigest()),
                            (2701, hashlib.sha256(b"two").hexdigest())),
    )
    sidecar = checkpoint.with_name(f"{checkpoint.name}.json")
    if attack == "missing_report":
        report.unlink()
    elif attack == "stale_report":
        report.write_text("{}\n", encoding="utf-8")
    else:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        payload["cohort_sha256"] = "0" * 64
        sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(checkpoint_module.AuthorityCheckpointV2Error):
        checkpoint_module.load_qualified_authority_checkpoint_v2(
            checkpoint, expected_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        )


@pytest.mark.parametrize(
    "field", ("manifest_sha256", "catalog_sha256", "cohort_sha256", "config_sha256",
              "code_sha256", "dependency_sha256")
)
def test_checkpoint_rejects_each_stale_provenance_binding(tmp_path: Path, field: str) -> None:
    model_module = _module("audio_authority_model_v2")
    checkpoint_module = _module("audio_authority_checkpoint_v2")
    checkpoint = tmp_path / "authority-v2.pth"
    report = tmp_path / "qualification.json"
    checkpoint_module.save_qualified_authority_checkpoint_v2(
        checkpoint, report, model=model_module.SequenceAuthorityScorerV2(),
        qualification=_report(), provenance=_provenance(),
        seed_report_sha256=((1701, hashlib.sha256(b"one").hexdigest()),
                            (2701, hashlib.sha256(b"two").hexdigest())),
    )
    sidecar = checkpoint.with_name(f"{checkpoint.name}.json")
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload[field] = "0" * 64
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(checkpoint_module.AuthorityCheckpointV2Error):
        checkpoint_module.load_qualified_authority_checkpoint_v2(
            checkpoint, expected_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        )


def test_checkpoint_rejects_unsafe_pickle_payload(tmp_path: Path) -> None:
    checkpoint_module = _module("audio_authority_checkpoint_v2")
    checkpoint = tmp_path / "unsafe.pth"
    torch.save({"unsafe": _report()}, checkpoint)
    with pytest.raises(checkpoint_module.AuthorityCheckpointV2Error):
        checkpoint_module.load_qualified_authority_checkpoint_v2(
            checkpoint, expected_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        )
