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
    assert importlib.util.find_spec(qualified) is not None, (
        f"missing Task 8k v3 transaction contract: {qualified}"
    )
    return importlib.import_module(qualified)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _profile_path() -> Path:
    return Path(__file__).parents[2] / ".omo/evidence/ulw/lower-face-lnet-v1-training-20260822/G003/a1/task-8j-utilization/selected-profile.json"


def _metrics(domain: str, win: float = 0.75, margin: float = 0.08):
    metrics = _module("audio_authority_metrics_v2")
    return metrics.DomainMetricsV2(
        domain=domain, pair_count=4, win_count=3, matched_mean=0.10,
        temporal_mean=0.18, cross_mean=0.18, order_mean=0.16,
        swap_mean=0.17, win_rate=win, aggregate_margin=margin,
    )


def _request(output: Path):
    transaction = _module("audio_authority_transaction_v3")
    return transaction.PublicationRequestV3(
        output_dir=output, runtime_profile_path=_profile_path(),
        manifest_sha256=_sha("manifest"), catalog_sha256=_sha("catalog"),
        preflight_binding_sha256=_sha("preflight"),
        mapping_contract_sha256=_sha("mapping"), cohort_sha256=_sha("cohort"),
        config_sha256=_sha("config"), code_sha256=_sha("code"),
        dependency_sha256=_sha("dependency"), h9_source_sha256=_sha("h9-source"),
        h9_json_sha256=_sha("h9-json"), cohort_seed=523,
        fixed_val_sample_ids_sha256=_sha("fixed-val"), train_count=8192,
        val_count=512, test_count=0,
    )


class _Runner:
    def __init__(self, output: Path, *, weak_seed: int | None = None) -> None:
        self.output = output
        self.weak_seed = weak_seed
        self.calls: list[int] = []

    def __call__(self, model_seed: int):
        assert not self.output.exists()
        self.calls.append(model_seed)
        model_module = _module("audio_authority_model_v3")
        transaction = _module("audio_authority_transaction_v3")
        torch.manual_seed(model_seed)
        state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model_module.SequenceAuthorityScorerV3().state_dict().items()
        }
        weak = self.weak_seed == model_seed
        return transaction.SeedQualificationV3(
            model_seed=model_seed, model_state=state,
            metrics=(_metrics("hdtf", 0.69 if weak else 0.75), _metrics("voxceleb2")),
            history=(0.3, 0.2, 0.15, 0.12, 0.10, 0.09, 0.08, 0.07),
            fixed_val_repeat_equal=True,
            selection_score=(0.69 if weak else 0.75, 0.08),
        )


def test_v2_transaction_rejects_v3_state_before_task8k_publication(tmp_path: Path) -> None:
    v2 = _module("audio_authority_transaction_v2")
    v3_model = _module("audio_authority_model_v3")
    torch.manual_seed(1701)
    state = dict(v3_model.SequenceAuthorityScorerV3().state_dict())
    result = v2.SeedQualificationV2(
        model_seed=1701, model_state=state,
        metrics=(_metrics("hdtf"), _metrics("voxceleb2")),
        history=(0.2,), fixed_val_repeat_equal=True,
    )
    with pytest.raises(v2.AuthorityTransactionV2Error):
        v2.publish_qualified_bundle_v2(
            v2.PublicationRequestV2(
                output_dir=tmp_path / "v2", manifest_sha256=_sha("m"),
                catalog_sha256=_sha("c"), preflight_binding_sha256=_sha("p"),
                mapping_contract_sha256=_sha("map"), cohort_sha256=_sha("cohort"),
                config_sha256=_sha("config"), code_sha256=_sha("code"),
                dependency_sha256=_sha("dep"), cohort_seed=523,
                fixed_val_sample_ids_sha256=_sha("val"), train_count=16,
                val_count=8, test_count=0,
            ), runner=lambda _seed: result,
        )


def test_pilot_is_json_only_and_never_serializes_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transaction = _module("audio_authority_transaction_v3")
    output = tmp_path / "production"
    runner = _Runner(output)

    def forbidden_save(*_args, **_kwargs):
        raise AssertionError("pilot attempted model-state serialization")

    monkeypatch.setattr(torch, "save", forbidden_save)
    report = transaction.run_diagnostic_pilot_v3(_request(output), runner=runner)

    assert json.loads(json.dumps(report, allow_nan=False))["model_seed"] == 1701
    assert runner.calls == [1701]
    assert not output.exists()
    assert not list(tmp_path.rglob("*.pth"))


def test_success_publishes_one_strict_v3_bundle_after_fresh_seed_order(tmp_path: Path) -> None:
    transaction = _module("audio_authority_transaction_v3")
    v3_checkpoint = _module("audio_authority_checkpoint_v3")
    v2_checkpoint = _module("audio_authority_checkpoint_v2")
    output = tmp_path / "production"
    runner = _Runner(output)

    bundle = transaction.publish_qualified_bundle_v3(_request(output), runner=runner)

    assert bundle == output
    assert runner.calls == [1701, 2701]
    assert {path.name for path in output.iterdir()} == {
        "lower_face_audio_authority_scorer_v3.pth",
        "lower_face_audio_authority_scorer_v3.pth.json", "qualification.json",
        "seed-1701.json", "seed-2701.json", "runtime-profile.json", "bundle.json",
    }
    checkpoint = output / "lower_face_audio_authority_scorer_v3.pth"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert v3_checkpoint.load_qualified_authority_checkpoint_v3(
        checkpoint, expected_sha256=digest
    ).architecture_id.endswith("token_local_alignment17")
    with pytest.raises(RuntimeError):
        v2_checkpoint.load_qualified_authority_checkpoint_v2(
            checkpoint, expected_sha256=digest
        )


def test_reduced_public_production_counts_reject_before_runner_or_output(tmp_path: Path) -> None:
    transaction = _module("audio_authority_transaction_v3")
    output = tmp_path / "production"

    def forbidden_runner(_seed: int):
        raise AssertionError("runner reached for reduced production cohort")

    with pytest.raises(transaction.AuthorityTransactionV3Error, match="counts are immutable"):
        transaction.publish_qualified_bundle_v3(
            replace(_request(output), train_count=16, val_count=8),
            runner=forbidden_runner,
        )
    assert not output.exists() and not list(tmp_path.glob(".*.work-*"))


def test_controlled_reduced_fixture_is_atomic_and_unmistakably_nonproduction(
    tmp_path: Path,
) -> None:
    transaction = _module("audio_authority_transaction_v3")
    output = tmp_path / "controlled"
    runner = _Runner(output)
    path = transaction._exercise_controlled_test_transaction_v3(output, runner=runner)
    members = list(path.iterdir())
    payload = json.loads(members[0].read_text(encoding="utf-8"))
    assert [member.name for member in members] == ["controlled-transaction.json"]
    assert payload["controlled_test_only"] is True
    assert payload["production_bundle"] is False and payload["qualified"] is False
    assert not list(path.rglob("*.pth"))


@pytest.mark.parametrize("failure", (
    "during_seed_1701", "after_seed_1701_gate", "during_seed_2701",
    "after_seed_2701_gate", "after_fixed_repeat", "after_stage_seed_1701",
    "after_stage_seed_2701", "after_stage_runtime_profile",
    "after_stage_checkpoint", "after_stage_sidecar", "after_stage_qualification",
    "after_stage_bundle", "before_final_rename",
))
def test_every_injected_failure_removes_private_stage_and_publication(
    tmp_path: Path, failure: str
) -> None:
    transaction = _module("audio_authority_transaction_v3")
    output = tmp_path / "production"
    with pytest.raises(transaction.AuthorityTransactionV3Error):
        transaction.publish_qualified_bundle_v3(
            _request(output), runner=_Runner(output), inject_failure=failure
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".*.work-*"))
    assert not list(tmp_path.rglob("*.pth"))


@pytest.mark.parametrize("attack", (
    "weak", "one-domain", "wrong-seed", "repeat", "nonfinite-history",
    "wrong-state", "nonfinite-state", "test", "profile", "preexisting",
))
def test_gate_profile_state_and_preexisting_output_attacks_fail_closed(
    tmp_path: Path, attack: str
) -> None:
    transaction = _module("audio_authority_transaction_v3")
    output = tmp_path / "production"
    request = _request(output)
    runner = _Runner(output, weak_seed=2701 if attack == "weak" else None)
    if attack == "one-domain":
        base = runner
        runner = lambda seed: replace(base(seed), metrics=(_metrics("hdtf"),))
    elif attack == "wrong-seed":
        base = runner
        runner = lambda seed: replace(base(seed), model_seed=2701 if seed == 1701 else 1701)
    elif attack == "repeat":
        base = runner
        runner = lambda seed: replace(base(seed), fixed_val_repeat_equal=False)
    elif attack == "nonfinite-history":
        base = runner
        runner = lambda seed: replace(base(seed), history=(float("nan"),))
    elif attack == "wrong-state":
        base = runner
        runner = lambda seed: replace(base(seed), model_state={})
    elif attack == "nonfinite-state":
        base = runner
        def nonfinite_state(seed: int):
            result = base(seed)
            state = dict(result.model_state)
            state["shift_logits"] = torch.full((3,), float("nan"))
            return replace(result, model_state=state)
        runner = nonfinite_state
    elif attack == "test":
        request = replace(request, test_count=1)
    elif attack == "profile":
        altered = tmp_path / "profile.json"
        altered.write_text(_profile_path().read_text().replace('"w2p2"', '"w4p2"'))
        request = replace(request, runtime_profile_path=altered)
    elif attack == "preexisting":
        output.mkdir()
    with pytest.raises(transaction.AuthorityTransactionV3Error):
        transaction.publish_qualified_bundle_v3(request, runner=runner)
    assert not list(tmp_path.glob(".*.work-*"))


@pytest.mark.parametrize("target", (
    "write_json_v3", "copyfile", "save_checkpoint", "write_manifest", "rename",
))
def test_each_staged_write_or_rename_error_cleans_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    transaction = _module("audio_authority_transaction_v3")
    output = tmp_path / "production"

    def fail(*_args, **_kwargs):
        raise OSError(f"injected {target} failure")

    owner, name = {
        "write_json_v3": (transaction, "write_json_v3"),
        "copyfile": (transaction.shutil, "copyfile"),
        "save_checkpoint": (transaction, "save_qualified_authority_checkpoint_v3"),
        "write_manifest": (transaction, "write_staged_bundle_manifest_v3"),
        "rename": (transaction.os, "replace"),
    }[target]
    monkeypatch.setattr(owner, name, fail)
    with pytest.raises(transaction.AuthorityTransactionV3Error):
        transaction.publish_qualified_bundle_v3(_request(output), runner=_Runner(output))
    assert not output.exists()
    assert not list(tmp_path.glob(".*.work-*"))
