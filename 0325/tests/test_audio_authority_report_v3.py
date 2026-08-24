from __future__ import annotations

import hashlib
import importlib
import importlib.util
from dataclasses import replace
from types import ModuleType
from typing import TYPE_CHECKING

import pytest
from lower_face_generator_v2.audio_authority_metrics_v2 import DomainMetricsV2

if TYPE_CHECKING:
    from lower_face_generator_v2.audio_authority_report_v3 import (
        AuthorityProvenanceV3,
        QualificationReportV3,
    )


def _module() -> ModuleType:
    qualified = "lower_face_generator_v2.audio_authority_report_v3"
    assert importlib.util.find_spec(qualified) is not None, (
        "missing Task 8i authority-v3 qualification report schema"
    )
    return importlib.import_module(qualified)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _metric(domain: str) -> DomainMetricsV2:
    return DomainMetricsV2(
        domain=domain,
        pair_count=4,
        win_count=3,
        matched_mean=0.10,
        temporal_mean=0.18,
        cross_mean=0.18,
        order_mean=0.16,
        swap_mean=0.17,
        win_rate=0.75,
        aggregate_margin=0.08,
    )


def _contracts() -> tuple[ModuleType, AuthorityProvenanceV3, QualificationReportV3]:
    module = _module()
    provenance = module.AuthorityProvenanceV3(
        manifest_sha256=_sha("manifest"),
        catalog_sha256=_sha("catalog"),
        preflight_binding_sha256=_sha("preflight"),
        mapping_contract_sha256=_sha("mapping"),
        cohort_sha256=_sha("cohort"),
        config_sha256=_sha("config"),
        code_sha256=_sha("code"),
        dependency_sha256=_sha("dependency"),
        runtime_profile_sha256=_sha("runtime"),
        h9_source_sha256=_sha("h9-source"),
        h9_json_sha256=_sha("h9-json"),
        cohort_seed=523,
        model_seed=1701,
    )
    qualification = module.QualificationReportV3(
        cohort_seed=523,
        model_seed=1701,
        cohort_sha256=_sha("cohort"),
        fixed_val_sample_ids_sha256=_sha("fixed-val"),
        train_count=16,
        val_count=8,
        test_count=0,
        metrics=(_metric("hdtf"), _metric("voxceleb2")),
    )
    return module, provenance, qualification


def test_exact_v3_qualification_and_two_seed_reports_round_trip() -> None:
    module, provenance, qualification = _contracts()
    qualification_payload = module.qualification_payload_v3(qualification, provenance)

    module.parse_qualification_report_v3(
        qualification_payload,
        expected_qualification=qualification,
        expected_provenance=provenance,
    )
    for seed in (1701, 2701):
        seed_report = module.SeedReportV3(
            model_seed=seed,
            fixed_val_repeat_equal=True,
            history=(0.3, 0.2),
            metrics=(_metric("hdtf"), _metric("voxceleb2")),
        )
        payload = module.seed_report_payload_v3(seed_report, qualification, provenance)
        module.parse_seed_report_v3(
            payload,
            expected_seed=seed,
            expected_qualification=qualification,
            expected_provenance=provenance,
        )


@pytest.mark.parametrize(
    ("field", "replacement"),
    (
        ("schema_version", "lower_face_audio_authority_qualification_v2"),
        ("architecture_id", "lower_face_audio_authority_scorer_v2_geometry17_wav2vec17"),
        ("qualified", False),
        ("controlled_test_component", True),
        ("runtime_profile_sha256", _sha("stale-runtime")),
        ("h9_source_sha256", _sha("stale-h9-source")),
        ("h9_json_sha256", _sha("stale-h9-json")),
        ("fixed_val_sample_ids_sha256", _sha("stale-fixed-val")),
        ("model_seed", 2701),
        ("test_count", 1),
    ),
)
def test_one_field_qualification_attacks_fail_closed(
    field: str, replacement: str | int | bool
) -> None:
    module, provenance, qualification = _contracts()
    payload = dict(module.qualification_payload_v3(qualification, provenance))
    payload[field] = replacement

    with pytest.raises(module.AuthorityReportV3Error):
        module.parse_qualification_report_v3(
            payload,
            expected_qualification=qualification,
            expected_provenance=provenance,
        )


def test_missing_unknown_subgate_and_seed_report_attacks_fail_closed() -> None:
    module, provenance, qualification = _contracts()
    payload = dict(module.qualification_payload_v3(qualification, provenance))
    payload.pop("catalog_sha256")
    payload["unknown"] = "field"
    with pytest.raises(module.AuthorityReportV3Error):
        module.parse_qualification_report_v3(
            payload,
            expected_qualification=qualification,
            expected_provenance=provenance,
        )

    weak = replace(qualification, metrics=(_metric("hdtf"),))
    with pytest.raises(module.AuthorityReportV3Error):
        module.qualification_payload_v3(weak, provenance)

    seed_report = module.SeedReportV3(
        model_seed=1701,
        fixed_val_repeat_equal=True,
        history=(0.3, 0.2),
        metrics=(_metric("hdtf"), _metric("voxceleb2")),
    )
    seed_payload = dict(module.seed_report_payload_v3(seed_report, qualification, provenance))
    seed_payload["model_seed"] = 2701
    with pytest.raises(module.AuthorityReportV3Error):
        module.parse_seed_report_v3(
            seed_payload,
            expected_seed=1701,
            expected_qualification=qualification,
            expected_provenance=provenance,
        )
