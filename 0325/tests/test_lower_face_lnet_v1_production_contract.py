from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from lower_face_generator_v2.production_contract_lnet_v1 import (
    CapacityProfileContract,
    ClipCatalogContract,
    ExactResumeContract,
    FixedCohortContract,
    ModelPromotionContract,
    ProductionContractError,
    StageGateExpectations,
    parse_stage_gate_json,
    safe_contract_json,
)
from lower_face_generator_v2.trainer_lnet_v1 import CandidateGateConfig, candidate_eligibility


def _sha(character: str) -> str:
    return character * 64


def _gate_json(stage_id: str, *, pairing: str = "paired_reconstruction") -> str:
    report_metrics = ["psnr"] if pairing == "paired_reconstruction" else ["geometry_error"]
    identity_macro = {name: 1.0 for name in report_metrics}
    gate_metrics = {
        "reconstruction_support": 0.01,
        "ownership_overlap": 0.0,
        "ownership_unassigned": 0.0,
        "nose_error": 0.0,
        "exterior_error": 0.0,
    }
    if stage_id in {"M2", "M3", "M4", "M5"}:
        gate_metrics.update(geometry_authority_margin=0.2, reference_invariance=0.0, reference_counterfactual_delta=0.2)
    if stage_id in {"M3", "M4", "M5"}:
        gate_metrics.update(audio_authority_margin=0.2, audio_response_delta=0.2)
    if stage_id in {"M4", "M5"}:
        gate_metrics.update(syncnet_similarity=0.2, temporal_error=0.01)
    return json.dumps(
        {
            "schema_version": "lower_face_lnet_v1_stage_gate_v1",
            "architecture_id": "lower_face_lnet_v1_wav2vec_exclusive",
            "stage_id": stage_id,
            "checkpoint_sha256": _sha("a"),
            "model_config_sha256": _sha("1"),
            "loss_config_sha256": _sha("2"),
            "catalog_sha256": _sha("3"),
            "cohort_sha256": _sha("b"),
            "report_sha256": _sha("c"),
            "gate_config_sha256": _sha("d"),
            "split": "val",
            "decision": True,
            "metrics": gate_metrics,
            "report": {
                "schema_version": "lower_face_lnet_v1_generated_region_metrics_v1",
                "report_sha256": _sha("c"),
                "checkpoint_sha256": _sha("a"),
                "cohort_sha256": _sha("b"),
                "protocol_sha256": _sha("e"),
                "dependency_sha256": _sha("f"),
                "code_sha256": _sha("0"),
                "split": "val",
                "pairing": pairing,
                "quality_surface": "completed_lower_face",
                "support_surface": "alpha_target_mask",
                "metrics": report_metrics,
                "domains": {
                    "hdtf": {"identity_count": 2, "identity_macro": identity_macro},
                    "voxceleb2": {"identity_count": 2, "identity_macro": identity_macro},
                },
            },
        },
        sort_keys=True,
    )


def _expectations(stage_id: str) -> StageGateExpectations:
    return StageGateExpectations(
        stage_id=stage_id,
        checkpoint_sha256=_sha("a"),
        model_config_sha256=_sha("1"),
        loss_config_sha256=_sha("2"),
        catalog_sha256=_sha("3"),
        cohort_sha256=_sha("b"),
        report_sha256=_sha("c"),
        protocol_sha256=_sha("e"),
        gate_config_sha256=_sha("d"),
        dependency_sha256=_sha("f"),
        code_sha256=_sha("0"),
    )


def test_candidate_gate_accepts_m0_without_later_authority_metrics() -> None:
    # Given
    metrics = {
        "reconstruction_support": 0.01,
        "ownership_overlap": 0.0,
        "ownership_unassigned": 0.0,
        "nose_error": 0.0,
        "exterior_error": 0.0,
    }

    # When
    eligible, reasons = candidate_eligibility(metrics, CandidateGateConfig(), stage_id="M0")

    # Then
    assert eligible, reasons


@pytest.mark.parametrize("stage_id", ["M0", "M5"])
def test_valid_stage_specific_production_gate_passes(stage_id: str) -> None:
    gate = parse_stage_gate_json(_gate_json(stage_id), _expectations(stage_id))
    assert gate.stage_id == stage_id
    assert json.loads(safe_contract_json(gate))["decision"] is True


@pytest.mark.parametrize(
    ("field", "expected_reason"),
    [
        ("stage_id", "stage drift"),
        ("checkpoint_sha256", "stale checkpoint hash"),
        ("model_config_sha256", "model config drift"),
        ("gate_config_sha256", "gate config drift"),
    ],
)
def test_gate_rejects_stage_config_and_hash_drift(field: str, expected_reason: str) -> None:
    payload = json.loads(_gate_json("M0"))
    payload[field] = _sha("9") if field != "stage_id" else "M1"
    with pytest.raises(ProductionContractError, match=expected_reason):
        parse_stage_gate_json(json.dumps(payload), _expectations("M0"))


def test_gate_rejects_unsafe_or_malformed_payload_before_use() -> None:
    with pytest.raises(ProductionContractError):
        parse_stage_gate_json(b"\x80\x04unsafe-pickle", _expectations("M0"))


@pytest.mark.parametrize("mutation", ["wrong_type", "missing_key"])
def test_gate_rejects_wrong_types_and_missing_keys(mutation: str) -> None:
    payload = json.loads(_gate_json("M0"))
    if mutation == "wrong_type":
        payload["decision"] = 1
    else:
        del payload["metrics"]
    with pytest.raises(ProductionContractError):
        parse_stage_gate_json(json.dumps(payload), _expectations("M0"))


def test_gate_rejects_test_split_for_checkpoint_selection() -> None:
    payload = json.loads(_gate_json("M0"))
    payload["split"] = "test"
    payload["report"]["split"] = "test"
    with pytest.raises(ProductionContractError, match="split"):
        parse_stage_gate_json(json.dumps(payload), _expectations("M0"))


def test_gate_rejects_final_output_as_quality_ranking_surface() -> None:
    payload = json.loads(_gate_json("M0"))
    payload["report"]["quality_surface"] = "final_output"
    with pytest.raises(ProductionContractError, match="completed_lower_face"):
        parse_stage_gate_json(json.dumps(payload), _expectations("M0"))


def test_gate_rejects_stale_evaluation_report() -> None:
    payload = json.loads(_gate_json("M0"))
    payload["report"]["checkpoint_sha256"] = _sha("9")
    with pytest.raises(ProductionContractError, match="stale checkpoint hash"):
        parse_stage_gate_json(json.dumps(payload), _expectations("M0"))


def test_report_rejects_absent_per_domain_identity_macro_metrics() -> None:
    payload = json.loads(_gate_json("M0"))
    del payload["report"]["domains"]["voxceleb2"]
    with pytest.raises(ProductionContractError, match="both domains"):
        parse_stage_gate_json(json.dumps(payload), _expectations("M0"))


def test_report_rejects_empty_metrics_and_identity_macro_mappings() -> None:
    payload = json.loads(_gate_json("M0"))
    payload["report"]["metrics"] = []
    for summary in payload["report"]["domains"].values():
        summary["identity_macro"] = {}
    with pytest.raises(ProductionContractError, match="non-empty"):
        parse_stage_gate_json(json.dumps(payload), _expectations("M0"))


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "non_finite"])
def test_report_rejects_incomplete_or_invalid_identity_macro_values(mutation: str) -> None:
    payload = json.loads(_gate_json("M0"))
    if mutation == "duplicate":
        payload["report"]["metrics"] = ["psnr", "psnr"]
    elif mutation == "missing":
        payload["report"]["metrics"] = ["psnr", "ssim"]
    else:
        payload["report"]["domains"]["hdtf"]["identity_macro"]["psnr"] = float("nan")
    with pytest.raises(ProductionContractError):
        parse_stage_gate_json(json.dumps(payload), _expectations("M0"))


@pytest.mark.parametrize("metric", ["psnr", "ssim", "lpips"])
def test_report_rejects_pixel_metrics_on_unpaired_cross_drive(metric: str) -> None:
    payload = json.loads(_gate_json("M0", pairing="unpaired_cross_drive"))
    payload["report"]["metrics"] = [metric]
    for summary in payload["report"]["domains"].values():
        summary["identity_macro"] = {metric: 1.0}
    with pytest.raises(ProductionContractError, match="forbidden on unpaired cross-drive"):
        parse_stage_gate_json(json.dumps(payload), _expectations("M0"))


def test_versioned_catalog_cohort_and_capacity_contracts_pass() -> None:
    catalog = ClipCatalogContract(
        schema_version="lower_face_lnet_v1_clip_catalog_v1",
        catalog_sha256=_sha("1"),
        source_manifest_sha256=_sha("2"),
        index_sha256=_sha("3"),
        clip_count=3,
        frame_count=12,
        splits={"train": 1, "val": 1, "test": 1},
        domains=("hdtf", "voxceleb2"),
    )
    cohort = FixedCohortContract(
        schema_version="lower_face_lnet_v1_fixed_cohort_v1",
        cohort_sha256=_sha("4"),
        catalog_sha256=catalog.catalog_sha256,
        split="val",
        identity_balanced=True,
        frame_count=4,
        sequence_count=2,
        domains=("hdtf", "voxceleb2"),
    )
    capacity = CapacityProfileContract(
        schema_version="lower_face_lnet_v1_capacity_profile_v1",
        architecture_id="lower_face_lnet_v1_wav2vec_exclusive",
        model_config_sha256=_sha("5"),
        dependency_sha256=_sha("6"),
        stage_id="M5",
        device_name="RTX 4070",
        base_channels=36,
        image_height=256,
        image_width=320,
        sequence_length=16,
        all_declared_losses_enabled=True,
        peak_allocated_bytes=1,
    )
    assert cohort.catalog_sha256 == catalog.catalog_sha256
    assert capacity.stage_id == "M5"


def test_exact_resume_rejects_stage_drift_and_promotion_is_model_only() -> None:
    with pytest.raises(ValidationError, match="same stage"):
        ExactResumeContract(
            schema_version="lower_face_lnet_v1_exact_resume_v1",
            mode="exact_same_stage_resume",
            stage_id="M1",
            checkpoint_stage_id="M0",
            checkpoint_sha256=_sha("1"),
            model_config_sha256=_sha("2"),
            loss_config_sha256=_sha("3"),
            catalog_sha256=_sha("4"),
            sampler_state_sha256=_sha("5"),
            has_model=True,
            has_optimizer=True,
            has_scaler=True,
            has_rng=True,
        )
    promotion = ModelPromotionContract(
        schema_version="lower_face_lnet_v1_model_promotion_v1",
        mode="previous_stage_model_only",
        source_stage_id="M4",
        target_stage_id="M5",
        source_checkpoint_sha256=_sha("6"),
        source_gate_sha256=_sha("7"),
        model_config_sha256=_sha("8"),
        imported_state="model",
    )
    assert promotion.imported_state == "model"


def test_promotion_rejects_non_parent_stage() -> None:
    with pytest.raises(ValidationError, match="immediate previous"):
        ModelPromotionContract(
            schema_version="lower_face_lnet_v1_model_promotion_v1",
            mode="previous_stage_model_only",
            source_stage_id="M2",
            target_stage_id="M5",
            source_checkpoint_sha256=_sha("6"),
            source_gate_sha256=_sha("7"),
            model_config_sha256=_sha("8"),
            imported_state="model",
        )
