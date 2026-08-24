from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from lower_face_generator_v2.checkpoint_lnet_v1 import (
    file_sha256,
    load_safe_checkpoint,
    save_safe_checkpoint,
)
from lower_face_generator_v2.contract_lnet_v1 import ARCHITECTURE_ID
from lower_face_generator_v2.training_lifecycle_lnet_v1 import (
    ArtifactContractError,
    TrainingArtifactStore,
    TrainingSchedule,
    ValidationProvenance,
    ValidationReport,
    fixed_validation_sample_ids,
)
from test_lower_face_lnet_v1_training import _checkpoint_sampler, batch, trainer


def _report(
    step: int,
    checkpoint_sha256: str = "a" * 64,
    *,
    protocol_sha256: str = "d" * 64,
) -> ValidationReport:
    return ValidationReport(
        schema_version="lower_face_lnet_v1_fixed_validation_v1",
        status="complete",
        source="fixed_validation",
        split="val",
        stage_id="M0",
        optimizer_step=step,
        checkpoint_sha256=checkpoint_sha256,
        catalog_sha256="b" * 64,
        cohort_sha256="c" * 64,
        protocol_sha256=protocol_sha256,
        quality_surface="completed_lower_face",
        support_surface="edit_union_mask",
        provenance=ValidationProvenance(
            producer="fixed_validation_loader",
            stage_id="M0",
            optimizer_step=step,
            checkpoint_sha256=checkpoint_sha256,
            catalog_sha256="b" * 64,
            cohort_sha256="c" * 64,
            protocol_sha256=protocol_sha256,
        ),
        expected_sample_ids=("sample-a", "sample-b"),
        observed_sample_ids=("sample-a", "sample-b"),
        ranking_metric="score",
        ranking_value=1.0 / (step + 1),
        gate_passed=True,
        metrics={"score": 1.0 / (step + 1)},
    )


def _promotion_metrics() -> dict[str, float]:
    return {
        "reconstruction_support": 0.01,
        "ownership_overlap": 0.0,
        "ownership_unassigned": 0.0,
        "nose_error": 0.0,
        "exterior_error": 0.0,
    }


def test_fixed_validation_ids_are_deterministic_and_val_only(tmp_path: Path) -> None:
    sampler = _checkpoint_sampler(tmp_path / "catalog")
    catalog = sampler.catalog.model_copy(update={
        "clips": tuple(row.model_copy(update={"split": "val"}) for row in sampler.catalog.clips)
    })
    first = fixed_validation_sample_ids(catalog, stage_id="M0", seed=1701, count=2)
    second = fixed_validation_sample_ids(catalog, stage_id="M0", seed=1701, count=2)
    assert first == second
    assert len(first) == 2


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("status", "partial", "complete"),
        ("source", "training_batch", "fixed validation"),
        ("split", "test", "val"),
        ("observed_sample_ids", ("sample-a",), "sample IDs"),
    ],
)
def test_best_rejects_incomplete_training_test_and_partial_reports(
    tmp_path: Path, field: str, value: str | tuple[str, ...], pattern: str
) -> None:
    payload = _report(1000).model_dump(mode="python")
    payload[field] = value
    invalid = ValidationReport.model_construct(**payload)
    trained = trainer(tmp_path)
    trained.global_step = 1000
    store = TrainingArtifactStore(
        tmp_path, TrainingSchedule(), fixed_cohort_sha256="c" * 64
    )
    with pytest.raises(ArtifactContractError, match=pattern):
        store.save_best(trained, invalid)


def test_best_rejects_stale_checkpoint_report(tmp_path: Path) -> None:
    trained = trainer(tmp_path)
    checkpoint = trained.save_checkpoint(tmp_path / "candidate.pth", metrics={})
    store = TrainingArtifactStore(
        tmp_path, TrainingSchedule(), fixed_cohort_sha256="c" * 64
    )
    with pytest.raises(ArtifactContractError, match="stale"):
        store.save_best(
            trained,
            _report(0, "0" * 64, protocol_sha256=trained.loss_config_sha256),
        )
    assert not (tmp_path / "checkpoint_best.pth").exists()
    assert file_sha256(checkpoint) != "0" * 64


def test_best_is_atomic_hash_identical_copy_of_complete_validated_last(tmp_path: Path) -> None:
    trained = trainer(tmp_path)
    last = trained.save_checkpoint(tmp_path / "checkpoint_last.pth", metrics={})
    store = TrainingArtifactStore(
        tmp_path, TrainingSchedule(), fixed_cohort_sha256="c" * 64
    )
    best = store.save_best(
        trained,
        _report(0, file_sha256(last), protocol_sha256=trained.loss_config_sha256),
    )
    assert file_sha256(best) == file_sha256(last)
    assert json.loads(best.with_name(best.name + ".json").read_text())[
        "checkpoint_sha256"
    ] == file_sha256(best)
    assert not list(tmp_path.glob("*.tmp"))


def test_best_rejects_wrong_stage_and_protocol_binding_before_side_effects(
    tmp_path: Path,
) -> None:
    trained = trainer(tmp_path)
    original_best = trained.save_checkpoint(tmp_path / "checkpoint_best.pth", metrics={})
    original_best_bytes = original_best.read_bytes()
    original_sidecar_bytes = original_best.with_name(original_best.name + ".json").read_bytes()
    trained.train_step(batch(rows=1, valid=(True,)))
    candidate = trained.save_checkpoint(tmp_path / "checkpoint_last.pth", metrics={})
    invalid = _report(trained.global_step, file_sha256(candidate)).model_copy(update={
        "stage_id": "M1",
        "catalog_sha256": "0" * 64,
        "cohort_sha256": "1" * 64,
        "protocol_sha256": "2" * 64,
    })
    lifecycle_before = (
        trained.best_ranking_value,
        trained.validations_without_improvement,
        trained.epoch,
        trained.global_step,
    )

    with pytest.raises(ArtifactContractError, match="stage|catalog|cohort|protocol"):
        TrainingArtifactStore(
            tmp_path, TrainingSchedule(), fixed_cohort_sha256="c" * 64
        ).save_best(trained, invalid)

    assert original_best.read_bytes() == original_best_bytes
    assert original_best.with_name(original_best.name + ".json").read_bytes() == original_sidecar_bytes
    assert not (tmp_path / "history.jsonl").exists()
    assert lifecycle_before == (
        trained.best_ranking_value,
        trained.validations_without_improvement,
        trained.epoch,
        trained.global_step,
    )


def test_best_rejects_bad_nested_checkpoint_provenance_before_side_effects(
    tmp_path: Path,
) -> None:
    trained = trainer(tmp_path)
    candidate = trained.save_checkpoint(tmp_path / "checkpoint_last.pth", metrics={})
    report = _report(
        0, file_sha256(candidate), protocol_sha256=trained.loss_config_sha256
    )
    invalid = report.model_copy(update={
        "provenance": report.provenance.model_copy(
            update={"checkpoint_sha256": "0" * 64}
        )
    })
    best = tmp_path / "checkpoint_best.pth"
    sidecar = tmp_path / "checkpoint_best.pth.json"
    best.write_bytes(b"verifier-sentinel-best")
    sidecar.write_bytes(b"verifier-sentinel-sidecar")
    lifecycle_before = (
        trained.best_ranking_value,
        trained.validations_without_improvement,
        trained.epoch,
        trained.global_step,
    )

    with pytest.raises(ArtifactContractError, match="provenance"):
        TrainingArtifactStore(
            tmp_path, TrainingSchedule(), fixed_cohort_sha256="c" * 64
        ).save_best(trained, invalid)

    assert best.read_bytes() == b"verifier-sentinel-best"
    assert sidecar.read_bytes() == b"verifier-sentinel-sidecar"
    assert not (tmp_path / "history.jsonl").exists()
    assert lifecycle_before == (
        trained.best_ranking_value,
        trained.validations_without_improvement,
        trained.epoch,
        trained.global_step,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("producer", "untrusted_loader"),
        ("stage_id", "M1"),
        ("optimizer_step", 1),
        ("checkpoint_sha256", "0" * 64),
        ("catalog_sha256", "0" * 64),
        ("cohort_sha256", "1" * 64),
        ("protocol_sha256", "2" * 64),
    ],
)
def test_best_rejects_each_nested_provenance_field_before_side_effects(
    tmp_path: Path, field: str, value: str | int
) -> None:
    trained = trainer(tmp_path)
    candidate = trained.save_checkpoint(tmp_path / "checkpoint_last.pth", metrics={})
    report = _report(
        0, file_sha256(candidate), protocol_sha256=trained.loss_config_sha256
    )
    invalid = report.model_copy(update={
        "provenance": report.provenance.model_copy(update={field: value})
    })
    best = tmp_path / "checkpoint_best.pth"
    sidecar = tmp_path / "checkpoint_best.pth.json"
    best.write_bytes(b"verifier-sentinel-best")
    sidecar.write_bytes(b"verifier-sentinel-sidecar")
    lifecycle_before = (
        trained.best_ranking_value,
        trained.validations_without_improvement,
        trained.epoch,
        trained.global_step,
    )

    with pytest.raises(ArtifactContractError, match="provenance"):
        TrainingArtifactStore(
            tmp_path, TrainingSchedule(), fixed_cohort_sha256="c" * 64
        ).save_best(trained, invalid)

    assert best.read_bytes() == b"verifier-sentinel-best"
    assert sidecar.read_bytes() == b"verifier-sentinel-sidecar"
    assert not (tmp_path / "history.jsonl").exists()
    assert lifecycle_before == (
        trained.best_ranking_value,
        trained.validations_without_improvement,
        trained.epoch,
        trained.global_step,
    )


@pytest.mark.parametrize("shape", ["missing", "duplicate"])
def test_best_rejects_malformed_provenance_shape_before_side_effects(
    tmp_path: Path, shape: str
) -> None:
    trained = trainer(tmp_path)
    candidate = trained.save_checkpoint(tmp_path / "checkpoint_last.pth", metrics={})
    report = _report(
        0, file_sha256(candidate), protocol_sha256=trained.loss_config_sha256
    )
    if shape == "missing":
        payload = report.provenance.model_dump(mode="python")
        del payload["checkpoint_sha256"]
        provenance = ValidationProvenance.model_construct(**payload)
    else:
        provenance = report.provenance.model_copy(
            update={"duplicate_checkpoint_sha256": report.checkpoint_sha256}
        )
    invalid = report.model_copy(update={"provenance": provenance})
    best = tmp_path / "checkpoint_best.pth"
    sidecar = tmp_path / "checkpoint_best.pth.json"
    best.write_bytes(b"verifier-sentinel-best")
    sidecar.write_bytes(b"verifier-sentinel-sidecar")

    with pytest.raises(ArtifactContractError, match="provenance.*malformed"):
        TrainingArtifactStore(
            tmp_path, TrainingSchedule(), fixed_cohort_sha256="c" * 64
        ).save_best(trained, invalid)

    assert best.read_bytes() == b"verifier-sentinel-best"
    assert sidecar.read_bytes() == b"verifier-sentinel-sidecar"
    assert not (tmp_path / "history.jsonl").exists()


@pytest.mark.parametrize(
    ("surface", "field", "value"),
    [
        ("metadata", "architecture_id", "wrong"),
        ("metadata", "stage_id", "M1"),
        ("metadata", "model_config_sha256", "0" * 64),
        ("metadata", "source_manifest_sha256", "0" * 64),
        ("metadata", "index_file_sha256", "0" * 64),
        ("metadata", "loss_config_sha256", "0" * 64),
        ("metadata", "audio_authority_scorer_id", "wrong"),
        ("sidecar", "architecture_id", "wrong"),
        ("sidecar", "stage_id", "M1"),
        ("sidecar", "model_config_sha256", "0" * 64),
        ("sidecar", "source_manifest_sha256", "0" * 64),
        ("sidecar", "index_file_sha256", "0" * 64),
        ("sidecar", "schema_version", "wrong"),
        ("sidecar", "bytes", 0),
        ("sidecar", "checkpoint_sha256", "0" * 64),
        ("duplicate_sidecar", "checkpoint_sha256", "0" * 64),
    ],
)
def test_best_rejects_each_trusted_checkpoint_binding_before_side_effects(
    tmp_path: Path, surface: str, field: str, value: str | int
) -> None:
    trained = trainer(tmp_path)
    candidate = trained.save_checkpoint(tmp_path / "checkpoint_last.pth", metrics={})
    if surface == "metadata":
        payload = load_safe_checkpoint(candidate, expected_sha256=file_sha256(candidate))
        metadata = payload["metadata"]
        assert isinstance(metadata, dict)
        metadata[field] = value
        save_safe_checkpoint(
            candidate,
            payload,
            architecture_id=ARCHITECTURE_ID,
            stage_id=trained.config.stage_id,
            source_manifest_sha256=trained.config.source_manifest_sha256,
            index_file_sha256=trained.config.index_file_sha256,
            model_config_sha256=trained.model_config_sha256,
        )
    else:
        sidecar_path = candidate.with_name(candidate.name + ".json")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if surface == "sidecar":
            sidecar[field] = value
            sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
        else:
            encoded = json.dumps(sidecar)
            sidecar_path.write_text(
                "{\"checkpoint_sha256\":\"" + str(value) + "\"," + encoded[1:],
                encoding="utf-8",
            )
    report = _report(
        0, file_sha256(candidate), protocol_sha256=trained.loss_config_sha256
    )
    best = tmp_path / "checkpoint_best.pth"
    best_sidecar = tmp_path / "checkpoint_best.pth.json"
    best.write_bytes(b"verifier-sentinel-best")
    best_sidecar.write_bytes(b"verifier-sentinel-sidecar")

    with pytest.raises(ArtifactContractError, match="checkpoint"):
        TrainingArtifactStore(
            tmp_path, TrainingSchedule(), fixed_cohort_sha256="c" * 64
        ).save_best(trained, report)

    assert best.read_bytes() == b"verifier-sentinel-best"
    assert best_sidecar.read_bytes() == b"verifier-sentinel-sidecar"
    assert not (tmp_path / "history.jsonl").exists()


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("stage_id", "M1", "stage"),
        ("catalog_sha256", "0" * 64, "catalog"),
        ("cohort_sha256", "1" * 64, "cohort"),
        ("protocol_sha256", "2" * 64, "protocol"),
        ("quality_surface", "final_output", "quality surface"),
        ("support_surface", "alpha_target_mask", "support surface"),
        ("provenance", "wrong", "provenance"),
    ],
)
def test_best_rejects_each_run_binding_before_any_artifact_write(
    tmp_path: Path, field: str, value: str, pattern: str
) -> None:
    trained = trainer(tmp_path)
    candidate = trained.save_checkpoint(tmp_path / "checkpoint_last.pth", metrics={})
    report = _report(
        0, file_sha256(candidate), protocol_sha256=trained.loss_config_sha256
    )
    if field == "provenance":
        report = report.model_copy(update={
            "provenance": report.provenance.model_copy(update={"producer": value})
        })
    else:
        report = report.model_copy(update={field: value})
    best = tmp_path / "checkpoint_best.pth"
    sidecar = tmp_path / "checkpoint_best.pth.json"
    best.write_bytes(b"verifier-sentinel-best")
    sidecar.write_bytes(b"verifier-sentinel-sidecar")

    with pytest.raises(ArtifactContractError, match=pattern):
        TrainingArtifactStore(
            tmp_path, TrainingSchedule(), fixed_cohort_sha256="c" * 64
        ).save_best(trained, report)

    assert best.read_bytes() == b"verifier-sentinel-best"
    assert sidecar.read_bytes() == b"verifier-sentinel-sidecar"
    assert not (tmp_path / "history.jsonl").exists()


def test_history_checkpoints_sidecars_cadence_and_retention_are_exact(tmp_path: Path) -> None:
    trained = trainer(tmp_path)
    schedule = TrainingSchedule(validate_every=1000, checkpoint_every=500)
    store = TrainingArtifactStore(tmp_path, schedule)
    assert [step for step in range(1, 2001) if schedule.validation_due(step)] == [1000, 2000]
    assert [step for step in range(1, 1501) if schedule.checkpoint_due(step)] == [500, 1000, 1500]
    for step in (500, 1000, 1500):
        trained.global_step = step
        store.append_history({"event": "checkpoint", "optimizer_step": step})
        store.save_periodic(trained, {"total": float(step)})
    assert [json.loads(line)["optimizer_step"] for line in (tmp_path / "history.jsonl").read_text().splitlines()] == [500, 1000, 1500]
    assert sorted(path.name for path in tmp_path.glob("checkpoint_step_*.pth")) == [
        "checkpoint_step_001000.pth", "checkpoint_step_001500.pth"
    ]
    for checkpoint in [tmp_path / "checkpoint_last.pth", *tmp_path.glob("checkpoint_step_*.pth")]:
        sidecar = json.loads(checkpoint.with_name(checkpoint.name + ".json").read_text())
        assert sidecar["checkpoint_sha256"] == file_sha256(checkpoint)
    assert not list(tmp_path.glob("*.tmp"))


def test_checkpoint_save_rejects_mid_accumulation(tmp_path: Path) -> None:
    trained = trainer(tmp_path)
    trained.config = replace(trained.config, gradient_accumulation_steps=2)
    trained.train_step(__import__("test_lower_face_lnet_v1_training").batch(rows=1, valid=(True,)))
    with pytest.raises(Exception, match="optimizer boundary"):
        trained.save_checkpoint(tmp_path / "forbidden.pth", metrics={})
    assert not (tmp_path / "forbidden.pth").exists()


def test_valid_parent_promotion_is_model_only_and_resets_stage_state(tmp_path: Path) -> None:
    source = trainer(tmp_path / "M0", stage="M0")
    source.train_step(__import__("test_lower_face_lnet_v1_training").batch(rows=1, valid=(True,)))
    best = source.save_checkpoint(
        tmp_path / "M0" / "checkpoint_best.pth", metrics=_promotion_metrics()
    )
    expected = copy.deepcopy(source.model.state_dict())
    gate = tmp_path / "M0" / "stage_gate.json"
    gate.write_text(json.dumps({
        "schema_version": "lower_face_lnet_v1_promotion_gate_v1", "decision": True,
        "stage_id": "M0", "checkpoint_sha256": file_sha256(best),
        "architecture_id": source.model.architecture_id,
        "model_config_sha256": source.model_config_sha256,
    }) + "\n")
    target = trainer(tmp_path / "M1", stage="M1")
    target.global_step = 9
    target.epoch = 2
    target.promote_from_previous_stage(
        best, expected_sha256=file_sha256(best), gate_path=gate,
        expected_gate_sha256=file_sha256(gate),
    )
    for name, tensor in expected.items():
        torch.testing.assert_close(target.model.state_dict()[name], tensor, rtol=0, atol=0)
    assert (target.epoch, target.global_step, target._accumulation_step) == (0, 0, 0)
    assert target.optimizer.state_dict()["state"] == {}


@pytest.mark.parametrize("source_stage,target_stage", [("M0", "M0"), ("M0", "M2")])
def test_promotion_rejects_non_parent_before_model_mutation(
    tmp_path: Path, source_stage: str, target_stage: str
) -> None:
    source = trainer(tmp_path / source_stage, stage=source_stage)
    best = source.save_checkpoint(
        tmp_path / source_stage / "checkpoint_best.pth", metrics=_promotion_metrics()
    )
    gate = tmp_path / source_stage / "gate.json"
    gate.write_text(json.dumps({
        "schema_version": "lower_face_lnet_v1_promotion_gate_v1", "decision": True,
        "stage_id": source_stage, "checkpoint_sha256": file_sha256(best),
        "architecture_id": source.model.architecture_id,
        "model_config_sha256": source.model_config_sha256,
    }))
    target = trainer(tmp_path / "target", stage="M1")
    target.config = replace(target.config, stage_id=target_stage)
    before = copy.deepcopy(target.model.state_dict())
    with pytest.raises(Exception, match="previous stage"):
        target.promote_from_previous_stage(
            best, expected_sha256=file_sha256(best), gate_path=gate,
            expected_gate_sha256=file_sha256(gate),
        )
    for name, tensor in before.items():
        torch.testing.assert_close(target.model.state_dict()[name], tensor, rtol=0, atol=0)


@pytest.mark.parametrize(
    "mutation", ["checkpoint_sha", "gate_sha", "config", "architecture", "candidate_gate"]
)
def test_promotion_rejects_hash_config_and_architecture_drift_before_mutation(
    tmp_path: Path, mutation: str
) -> None:
    source = trainer(tmp_path / "M0", stage="M0")
    best = source.save_checkpoint(
        tmp_path / "M0" / "checkpoint_best.pth",
        metrics={} if mutation == "candidate_gate" else _promotion_metrics(),
    )
    gate_payload = {
        "schema_version": "lower_face_lnet_v1_promotion_gate_v1", "decision": True,
        "stage_id": "M0", "checkpoint_sha256": file_sha256(best),
        "architecture_id": source.model.architecture_id,
        "model_config_sha256": source.model_config_sha256,
    }
    if mutation == "config":
        gate_payload["model_config_sha256"] = "0" * 64
    if mutation == "architecture":
        gate_payload["architecture_id"] = "wrong"
    gate = tmp_path / "M0" / "gate.json"
    gate.write_text(json.dumps(gate_payload))
    target = trainer(tmp_path / "M1", stage="M1")
    before = copy.deepcopy(target.model.state_dict())
    checkpoint_sha = "0" * 64 if mutation == "checkpoint_sha" else file_sha256(best)
    gate_sha = "0" * 64 if mutation == "gate_sha" else file_sha256(gate)
    with pytest.raises(Exception):
        target.promote_from_previous_stage(
            best, expected_sha256=checkpoint_sha, gate_path=gate,
            expected_gate_sha256=gate_sha,
        )
    for name, tensor in before.items():
        torch.testing.assert_close(target.model.state_dict()[name], tensor, rtol=0, atol=0)


def test_same_stage_resume_reproduces_next_three_steps_ids_lr_scheduler_scaler_rng(
    tmp_path: Path,
) -> None:
    sampler = _checkpoint_sampler(tmp_path / "sampler")
    source = trainer(
        tmp_path / "source", sampler_resume=__import__(
            "test_lower_face_lnet_v1_training"
        ).TrainerSamplerResume(sampler=sampler, cursor=1)
    )
    source.scheduler = torch.optim.lr_scheduler.StepLR(source.optimizer, step_size=1, gamma=0.9)
    source._initial_scheduler_state = copy.deepcopy(source.scheduler.state_dict())
    source.train_step(batch(rows=1, valid=(True,)))
    saved = source.save_checkpoint(tmp_path / "source" / "checkpoint_last.pth", metrics={})
    expected = []
    for cursor in range(1, 4):
        source.sampler_resume = __import__("test_lower_face_lnet_v1_training").TrainerSamplerResume(
            sampler=sampler, cursor=cursor + 1
        )
        metrics = source.train_step(batch(rows=1, valid=(True,)))
        expected.append((sampler.token_at(cursor).sample_id, metrics["total"], source.optimizer.param_groups[0]["lr"], copy.deepcopy(source.scheduler.state_dict())))
    expected_rng = torch.rand(4)

    resumed = trainer(
        tmp_path / "resumed", sampler_resume=__import__(
            "test_lower_face_lnet_v1_training"
        ).TrainerSamplerResume(sampler=sampler, cursor=0)
    )
    resumed.scheduler = torch.optim.lr_scheduler.StepLR(resumed.optimizer, step_size=1, gamma=0.9)
    resumed.load_checkpoint(saved, expected_sha256=file_sha256(saved))
    observed = []
    assert resumed.sampler_resume is not None
    for cursor in range(resumed.sampler_resume.cursor, resumed.sampler_resume.cursor + 3):
        resumed.sampler_resume = __import__("test_lower_face_lnet_v1_training").TrainerSamplerResume(
            sampler=sampler, cursor=cursor + 1
        )
        metrics = resumed.train_step(batch(rows=1, valid=(True,)))
        observed.append((sampler.token_at(cursor).sample_id, metrics["total"], resumed.optimizer.param_groups[0]["lr"], copy.deepcopy(resumed.scheduler.state_dict())))
    assert observed == expected
    torch.testing.assert_close(torch.rand(4), expected_rng, rtol=0, atol=0)
    assert resumed.scaler.state_dict() == source.scaler.state_dict()
