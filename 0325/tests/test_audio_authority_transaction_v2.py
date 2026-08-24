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


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _metrics(domain: str, win: float = 0.75, margin: float = 0.08):
    module = _module("audio_authority_metrics_v2")
    return module.DomainMetricsV2(
        domain=domain, pair_count=4, win_count=3, matched_mean=0.1,
        temporal_mean=0.18, cross_mean=0.18, order_mean=0.16, swap_mean=0.17,
        win_rate=win, aggregate_margin=margin,
    )


def _request(output_dir: Path):
    module = _module("audio_authority_transaction_v2")
    return module.PublicationRequestV2(
        output_dir=output_dir,
        manifest_sha256=_sha("manifest"), catalog_sha256=_sha("catalog"),
        preflight_binding_sha256=_sha("preflight"), mapping_contract_sha256=_sha("mapping"),
        cohort_sha256=_sha("cohort"), config_sha256=_sha("config"),
        code_sha256=_sha("code"), dependency_sha256=_sha("dependency"),
        cohort_seed=523, fixed_val_sample_ids_sha256=_sha("fixed-val"),
        train_count=16, val_count=8, test_count=0,
    )


class _Runner:
    def __init__(self, output_dir: Path, *, fail_seed: int | None = None) -> None:
        self.output_dir = output_dir
        self.fail_seed = fail_seed
        self.calls: list[int] = []

    def __call__(self, model_seed: int):
        assert not self.output_dir.exists()
        self.calls.append(model_seed)
        if self.fail_seed == model_seed:
            transaction_module = _module("audio_authority_transaction_v2")
            raise transaction_module.AuthorityTransactionV2Error(
                reason="injected seed runner failure"
            )
        model_module = _module("audio_authority_model_v2")
        transaction_module = _module("audio_authority_transaction_v2")
        torch.manual_seed(model_seed)
        state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model_module.SequenceAuthorityScorerV2().state_dict().items()
        }
        return transaction_module.SeedQualificationV2(
            model_seed=model_seed, model_state=state,
            metrics=(_metrics("hdtf"), _metrics("voxceleb2")),
            history=(0.3, 0.2), fixed_val_repeat_equal=True,
        )


def test_success_publishes_one_complete_atomic_bundle_after_both_seeds(tmp_path: Path) -> None:
    transaction = _module("audio_authority_transaction_v2")
    checkpoint = _module("audio_authority_checkpoint_v2")
    output = tmp_path / "production"
    runner = _Runner(output)

    bundle = transaction.publish_qualified_bundle_v2(_request(output), runner=runner)

    assert bundle == output
    assert runner.calls == [1701, 2701]
    expected = {
        "lower_face_audio_authority_scorer_v2.pth",
        "lower_face_audio_authority_scorer_v2.pth.json",
        "qualification.json", "seed-1701.json", "seed-2701.json", "bundle.json",
    }
    assert {path.name for path in output.iterdir()} == expected
    model_path = output / "lower_face_audio_authority_scorer_v2.pth"
    loaded = checkpoint.load_qualified_authority_checkpoint_v2(
        model_path, expected_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest()
    )
    assert loaded.architecture_id.endswith("geometry17_wav2vec17")
    manifest = json.loads((output / "bundle.json").read_text(encoding="utf-8"))
    assert manifest["cohort_seed"] == 523
    assert manifest["model_seeds"] == [1701, 2701]
    assert manifest["test_count"] == 0


@pytest.mark.parametrize(
    "failure",
    ("after_seed_1701", "during_seed_2701", "after_seed_2701_subgate", "before_final_rename"),
)
def test_injected_transaction_failures_leave_no_production_or_partial(
    tmp_path: Path, failure: str
) -> None:
    transaction = _module("audio_authority_transaction_v2")
    output = tmp_path / "production"
    with pytest.raises(transaction.AuthorityTransactionV2Error):
        transaction.publish_qualified_bundle_v2(
            _request(output), runner=_Runner(output), inject_failure=failure
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".*.work-*"))
    diagnostic = tmp_path / "production.diagnostic.json"
    assert json.loads(diagnostic.read_text(encoding="utf-8"))["qualified"] is False


def test_seed_2701_runner_failure_and_subgate_failure_publish_nothing(tmp_path: Path) -> None:
    transaction = _module("audio_authority_transaction_v2")
    output = tmp_path / "production"
    with pytest.raises(transaction.AuthorityTransactionV2Error):
        transaction.publish_qualified_bundle_v2(_request(output), runner=_Runner(output, fail_seed=2701))
    assert not output.exists()

    weak = _Runner(output)
    original = weak.__call__

    def weak_runner(seed: int):
        result = original(seed)
        return replace(result, metrics=(_metrics("hdtf", win=0.699999), _metrics("voxceleb2")))

    with pytest.raises(transaction.AuthorityTransactionV2Error):
        transaction.publish_qualified_bundle_v2(_request(output), runner=weak_runner)
    assert not output.exists()


@pytest.mark.parametrize(
    "request_factory",
    (
        lambda output: replace(_request(output), cohort_seed=524),
        lambda output: replace(_request(output), test_count=1),
    ),
)
def test_publication_rejects_wrong_cohort_seed_or_test_access(
    tmp_path: Path, request_factory
) -> None:
    transaction = _module("audio_authority_transaction_v2")
    output = tmp_path / "production"
    with pytest.raises(transaction.AuthorityTransactionV2Error):
        transaction.publish_qualified_bundle_v2(request_factory(output), runner=_Runner(output))
    assert not output.exists()
