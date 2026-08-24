from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import pytest
import torch

from lower_face_generator_v2.audio_authority_metrics_v2 import DomainMetricsV2


JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


def _module(name: str):
    return importlib.import_module(f"lower_face_generator_v2.{name}")


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _metric(domain: str) -> DomainMetricsV2:
    metrics = _module("audio_authority_metrics_v2")
    return metrics.DomainMetricsV2(
        domain=domain, pair_count=4, win_count=3, matched_mean=0.1,
        temporal_mean=0.18, cross_mean=0.18, order_mean=0.16, swap_mean=0.17,
        win_rate=0.75, aggregate_margin=0.08,
    )


def _valid_bundle(tmp_path: Path) -> tuple[Path, Path]:
    checkpoint_module = _module("audio_authority_checkpoint_v2")
    model_module = _module("audio_authority_model_v2")
    checkpoint = tmp_path / "authority-v2.pth"
    report = tmp_path / "qualification.json"
    provenance = checkpoint_module.AuthorityProvenanceV2(
        manifest_sha256=_sha("manifest"), catalog_sha256=_sha("catalog"),
        preflight_binding_sha256=_sha("preflight"), mapping_contract_sha256=_sha("mapping"),
        cohort_sha256=_sha("cohort"), config_sha256=_sha("config"),
        code_sha256=_sha("code"), dependency_sha256=_sha("dependency"),
        cohort_seed=523, model_seed=1701,
    )
    qualification = checkpoint_module.QualificationReportV2(
        cohort_seed=523, model_seed=1701, cohort_sha256=_sha("cohort"),
        fixed_val_sample_ids_sha256=_sha("fixed-val"), train_count=16,
        val_count=8, test_count=0, metrics=(_metric("hdtf"), _metric("voxceleb2")),
    )
    checkpoint_module.save_qualified_authority_checkpoint_v2(
        checkpoint, report, model=model_module.SequenceAuthorityScorerV2(),
        qualification=qualification, provenance=provenance,
        seed_report_sha256=((1701, _sha("seed-1701")), (2701, _sha("seed-2701"))),
    )
    return checkpoint, report


def _rebind_report(checkpoint: Path, report: Path, mutated: dict[str, JsonValue]) -> None:
    report.write_text(json.dumps(mutated, sort_keys=True), encoding="utf-8")
    report_sha = hashlib.sha256(report.read_bytes()).hexdigest()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["qualification_report_sha256"] = report_sha
    torch.save(payload, checkpoint)
    sidecar_path = checkpoint.with_name(f"{checkpoint.name}.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    sidecar["qualification_report_sha256"] = report_sha
    sidecar_path.write_text(json.dumps(sidecar, sort_keys=True), encoding="utf-8")


def _attack(report: dict[str, JsonValue], name: str) -> None:
    if name == "controlled":
        report["controlled_test_component"] = True
    elif name == "qualified":
        report["qualified"] = False
    elif name == "architecture":
        report["architecture_id"] = "wrong"
    elif name == "schema":
        report["schema_version"] = "wrong"
    elif name == "one_domain":
        raw_metrics = report.get("metrics")
        assert isinstance(raw_metrics, list)
        report["metrics"] = raw_metrics[:1]
    elif name in {"win_rate", "aggregate_margin", "nonfinite_metric"}:
        raw_metrics = report.get("metrics")
        assert isinstance(raw_metrics, list) and isinstance(raw_metrics[0], dict)
        field = "matched_mean" if name == "nonfinite_metric" else name
        raw_metrics[0][field] = {
            "win_rate": 0.699999,
            "aggregate_margin": 0.049999,
            "nonfinite_metric": float("nan"),
        }[name]
    elif name in {"cohort_seed", "model_seed", "train_count", "val_count", "test_count"}:
        report[name] = {"cohort_seed": 999, "model_seed": 2701, "train_count": 0,
                        "val_count": 0, "test_count": 42}[name]
    elif name == "fixed_val_sample_ids_sha256":
        report[name] = _sha("stale-fixed-val")
    elif name == "cohort_sha256":
        report[name] = _sha("stale-cohort")
    else:
        report[name] = _sha(f"stale-{name}")


REPORT_ATTACKS = (
    "schema", "architecture", "qualified", "controlled", "one_domain", "win_rate",
    "aggregate_margin", "nonfinite_metric", "cohort_seed", "model_seed", "train_count",
    "val_count", "test_count", "fixed_val_sample_ids_sha256", "cohort_sha256",
    "manifest_sha256", "catalog_sha256", "preflight_binding_sha256",
    "mapping_contract_sha256", "config_sha256", "code_sha256", "dependency_sha256",
)


@pytest.mark.parametrize("attack", REPORT_ATTACKS)
def test_hash_consistent_one_field_report_attacks_fail_closed(
    tmp_path: Path, attack: str
) -> None:
    checkpoint_module = _module("audio_authority_checkpoint_v2")
    checkpoint, report = _valid_bundle(tmp_path)
    report_payload = json.loads(report.read_text(encoding="utf-8"))
    _attack(report_payload, attack)
    _rebind_report(checkpoint, report, report_payload)
    with pytest.raises(checkpoint_module.AuthorityCheckpointV2Error):
        checkpoint_module.load_qualified_authority_checkpoint_v2(
            checkpoint, expected_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        )


def test_hash_consistent_compound_controlled_stale_report_fails_closed(tmp_path: Path) -> None:
    checkpoint_module = _module("audio_authority_checkpoint_v2")
    checkpoint, report = _valid_bundle(tmp_path)
    payload = json.loads(report.read_text(encoding="utf-8"))
    for attack in ("controlled", "one_domain", "cohort_seed", "test_count"):
        _attack(payload, attack)
    _rebind_report(checkpoint, report, payload)
    with pytest.raises(checkpoint_module.AuthorityCheckpointV2Error):
        checkpoint_module.load_qualified_authority_checkpoint_v2(
            checkpoint, expected_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        )
