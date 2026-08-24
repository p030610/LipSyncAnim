from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from lower_face_generator_v2.geometry_probe import LowerFaceGeometryProbeV2
from lower_face_generator_v2.geometry_probe_checkpoint import (
    GeometryProbeCheckpointError,
    load_geometry_probe_checkpoint,
    save_geometry_probe_checkpoint,
)
from lower_face_generator_v2.geometry_probe_qualification import (
    GeometryDomainMetrics,
    qualify_geometry_probe,
)
from lower_face_generator_v2.losses_lnet_v1 import LNetV1Loss, LNetV1LossConfig, LossContractError


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _metrics(domain: str, point: float, teeth: float) -> GeometryDomainMetrics:
    return GeometryDomainMetrics(
        domain=domain,
        samples=8,
        mean_point_error_px=point,
        mean_point_baseline_error_px=10.0,
        teeth_mae=teeth,
        mean_teeth_baseline_mae=0.5,
    )


def _trusted_provenance(hashes: dict[str, str]) -> dict[str, str]:
    return {
        "expected_architecture_id": "lower_face_geometry_probe_v2",
        "expected_manifest_sha256": hashes["manifest"],
        "expected_catalog_sha256": hashes["catalog"],
        "expected_cohort_sha256": hashes["cohort"],
        "expected_config_sha256": hashes["config"],
        "expected_code_sha256": hashes["code"],
    }


def _geometry_loss_config(checkpoint: Path, checkpoint_sha256: str, hashes: dict[str, str]) -> LNetV1LossConfig:
    return LNetV1LossConfig(
        stage_id="M2",
        geometry_probe_enabled=True,
        geometry_probe_checkpoint=str(checkpoint),
        geometry_probe_checkpoint_sha256=checkpoint_sha256,
        geometry_probe_architecture_id="lower_face_geometry_probe_v2",
        geometry_probe_manifest_sha256=hashes["manifest"],
        geometry_probe_catalog_sha256=hashes["catalog"],
        geometry_probe_cohort_sha256=hashes["cohort"],
        geometry_probe_config_sha256=hashes["config"],
        geometry_probe_code_sha256=hashes["code"],
    )


@pytest.mark.parametrize(
    "field",
    ["source_manifest_sha256", "catalog_sha256", "cohort_sha256", "code_sha256"],
)
def test_checkpoint_rejects_mutated_provenance_with_recomputed_outer_hash(tmp_path: Path, field: str) -> None:
    # Given
    hashes = {name: _sha(name) for name in ("manifest", "catalog", "cohort", "config", "code")}
    checkpoint = tmp_path / "probe.pth"
    save_geometry_probe_checkpoint(
        checkpoint,
        model=LowerFaceGeometryProbeV2(base_channels=4),
        epoch=1,
        metrics=(_metrics("hdtf", 6.0, 0.3), _metrics("voxceleb2", 6.0, 0.3)),
        manifest_sha256=hashes["manifest"],
        catalog_sha256=hashes["catalog"],
        cohort_sha256=hashes["cohort"],
        config_sha256=hashes["config"],
        code_sha256=hashes["code"],
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload[field] = _sha(f"mutated-{field}")
    torch.save(payload, checkpoint)
    recomputed_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    # When / Then
    with pytest.raises(GeometryProbeCheckpointError):
        load_geometry_probe_checkpoint(
            checkpoint,
            expected_sha256=recomputed_sha256,
            **_trusted_provenance(hashes),
        )


@pytest.mark.parametrize(
    "field",
    ["source_manifest_sha256", "catalog_sha256", "cohort_sha256", "code_sha256"],
)
def test_lnet_consumer_rejects_mutated_provenance_with_recomputed_outer_hash(tmp_path: Path, field: str) -> None:
    # Given
    hashes = {name: _sha(name) for name in ("manifest", "catalog", "cohort", "config", "code")}
    checkpoint = tmp_path / "probe.pth"
    save_geometry_probe_checkpoint(
        checkpoint,
        model=LowerFaceGeometryProbeV2(base_channels=4),
        epoch=1,
        metrics=(_metrics("hdtf", 6.0, 0.3), _metrics("voxceleb2", 6.0, 0.3)),
        manifest_sha256=hashes["manifest"],
        catalog_sha256=hashes["catalog"],
        cohort_sha256=hashes["cohort"],
        config_sha256=hashes["config"],
        code_sha256=hashes["code"],
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload[field] = _sha(f"mutated-{field}")
    torch.save(payload, checkpoint)
    recomputed_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    # When / Then
    with pytest.raises(LossContractError):
        LNetV1Loss(_geometry_loss_config(checkpoint, recomputed_sha256, hashes))


def test_lnet_consumer_rejects_missing_trusted_provenance_for_geometry_stage(tmp_path: Path) -> None:
    # Given
    hashes = {name: _sha(name) for name in ("manifest", "catalog", "cohort", "config", "code")}
    checkpoint = tmp_path / "probe.pth"
    saved = save_geometry_probe_checkpoint(
        checkpoint,
        model=LowerFaceGeometryProbeV2(base_channels=4),
        epoch=1,
        metrics=(_metrics("hdtf", 6.0, 0.3), _metrics("voxceleb2", 6.0, 0.3)),
        manifest_sha256=hashes["manifest"],
        catalog_sha256=hashes["catalog"],
        cohort_sha256=hashes["cohort"],
        config_sha256=hashes["config"],
        code_sha256=hashes["code"],
    )

    # When / Then
    with pytest.raises(LossContractError):
        LNetV1Loss(LNetV1LossConfig(
            stage_id="M2",
            geometry_probe_enabled=True,
            geometry_probe_checkpoint=str(checkpoint),
            geometry_probe_checkpoint_sha256=saved.checkpoint_sha256,
        ))


def test_lnet_consumer_loads_qualified_probe_when_trusted_provenance_matches(tmp_path: Path) -> None:
    # Given
    hashes = {name: _sha(name) for name in ("manifest", "catalog", "cohort", "config", "code")}
    checkpoint = tmp_path / "probe.pth"
    saved = save_geometry_probe_checkpoint(
        checkpoint,
        model=LowerFaceGeometryProbeV2(base_channels=4),
        epoch=1,
        metrics=(_metrics("hdtf", 6.0, 0.3), _metrics("voxceleb2", 6.0, 0.3)),
        manifest_sha256=hashes["manifest"],
        catalog_sha256=hashes["catalog"],
        cohort_sha256=hashes["cohort"],
        config_sha256=hashes["config"],
        code_sha256=hashes["code"],
    )

    # When
    loss = LNetV1Loss(_geometry_loss_config(checkpoint, saved.checkpoint_sha256, hashes))

    # Then
    assert loss.geometry_probe is not None
    assert loss.geometry_probe.training is False


@pytest.mark.parametrize("stage_id", ["M0", "M1"])
def test_lnet_consumer_does_not_require_geometry_provenance_before_geometry_stages(stage_id: str) -> None:
    # Given / When
    loss = LNetV1Loss(LNetV1LossConfig(stage_id=stage_id))

    # Then
    assert loss.geometry_probe is None


def test_safe_checkpoint_round_trip_when_contract_matches(tmp_path: Path) -> None:
    # Given
    model = LowerFaceGeometryProbeV2(base_channels=4)
    checkpoint = tmp_path / "probe.pth"
    hashes = {name: _sha(name) for name in ("manifest", "catalog", "cohort", "config", "code")}

    # When
    saved = save_geometry_probe_checkpoint(
        checkpoint, model=model, epoch=2, metrics=(_metrics("hdtf", 6.0, 0.3), _metrics("voxceleb2", 6.5, 0.35)),
        manifest_sha256=hashes["manifest"], catalog_sha256=hashes["catalog"],
        cohort_sha256=hashes["cohort"], config_sha256=hashes["config"], code_sha256=hashes["code"],
    )
    loaded = load_geometry_probe_checkpoint(
        checkpoint,
        expected_sha256=saved.checkpoint_sha256,
        **_trusted_provenance(hashes),
    )

    # Then
    assert loaded.architecture_version == "lower_face_geometry_probe_v2"
    assert torch.load(checkpoint, map_location="cpu", weights_only=True)["schema_version"] == "lower_face_geometry_probe_v2_checkpoint_v1_safe"
    assert json.loads(saved.sidecar.read_text(encoding="utf-8"))["checkpoint_sha256"] == saved.checkpoint_sha256


@pytest.mark.parametrize("mutation", ["hash", "architecture", "schema", "config"])
def test_checkpoint_rejects_mismatched_contract_when_loading(tmp_path: Path, mutation: str) -> None:
    # Given
    model = LowerFaceGeometryProbeV2(base_channels=4)
    checkpoint = tmp_path / "probe.pth"
    hashes = {name: _sha(name) for name in ("manifest", "catalog", "cohort", "config", "code")}
    saved = save_geometry_probe_checkpoint(
        checkpoint, model=model, epoch=1, metrics=(_metrics("hdtf", 6.0, 0.3), _metrics("voxceleb2", 6.0, 0.3)),
        manifest_sha256=hashes["manifest"], catalog_sha256=hashes["catalog"], cohort_sha256=hashes["cohort"],
        config_sha256=hashes["config"], code_sha256=hashes["code"],
    )
    if mutation in {"architecture", "schema"}:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        payload["architecture_id" if mutation == "architecture" else "schema_version"] = "wrong"
        torch.save(payload, checkpoint)

    # When / Then
    with pytest.raises(GeometryProbeCheckpointError):
        expected = _trusted_provenance(hashes)
        if mutation == "config":
            expected["expected_config_sha256"] = _sha("wrong")
        load_geometry_probe_checkpoint(
            checkpoint,
            expected_sha256=_sha("wrong") if mutation == "hash" else hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            **expected,
        )


def test_checkpoint_rejects_unsafe_object_when_loading(tmp_path: Path) -> None:
    # Given
    checkpoint = tmp_path / "unsafe.pth"
    torch.save({"unsafe": Path("payload")}, checkpoint)

    # When / Then
    with pytest.raises(GeometryProbeCheckpointError):
        load_geometry_probe_checkpoint(
            checkpoint,
            expected_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            **_trusted_provenance({name: _sha(name) for name in ("manifest", "catalog", "cohort", "config", "code")}),
        )


def test_qualification_requires_both_domains_and_baseline_improvements() -> None:
    # Given
    passing = (_metrics("hdtf", 6.9, 0.39), _metrics("voxceleb2", 6.0, 0.3))

    # When
    result = qualify_geometry_probe(passing)

    # Then
    assert result.qualified is True
    assert all(row.landmark_improvement_fraction >= 0.30 for row in result.domains)
    assert all(row.teeth_improvement_fraction >= 0.20 for row in result.domains)


@pytest.mark.parametrize(
    "metrics",
    [
        (_metrics("hdtf", 6.0, 0.3),),
        (_metrics("hdtf", 7.1, 0.3), _metrics("voxceleb2", 6.0, 0.3)),
        (_metrics("hdtf", 6.0, 0.41), _metrics("voxceleb2", 6.0, 0.3)),
        (_metrics("hdtf", float("nan"), 0.3), _metrics("voxceleb2", 6.0, 0.3)),
    ],
)
def test_qualification_fails_closed_when_domain_or_baseline_gate_fails(metrics: tuple[GeometryDomainMetrics, ...]) -> None:
    # Given / When
    result = qualify_geometry_probe(metrics)

    # Then
    assert result.qualified is False
