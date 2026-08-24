from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from lower_face_generator_v2.evaluation_lnet_v1 import (
    EvaluationContractError,
    ClipMetric,
    aggregate_reconstruction,
    evaluate_reconstruction_arrays,
    validate_metric_mode,
    verify_artifact,
)
from lower_face_generator_v2.protocol_lnet_v1 import (
    ProtocolContractError,
    build_protocol,
    load_protocol,
)


def test_cross_drive_rejects_pixel_reference_metrics() -> None:
    # Given / When / Then
    with pytest.raises(EvaluationContractError, match="unpaired"):
        validate_metric_mode("cross_drive", ("psnr",))


def test_reconstruction_uses_fixed_support_pixel_normalization() -> None:
    # Given
    target = np.zeros((1, 3, 2, 3), dtype=np.float32)
    output = target.copy()
    output[:, :, 0, :2] = 1
    editable = np.zeros((1, 1, 2, 3), dtype=np.float32)
    editable[:, :, 0, :] = 1
    mouth = np.zeros_like(editable)
    mouth[:, :, 0, :2] = 1

    # When
    metric = evaluate_reconstruction_arrays(output, target, editable, mouth)

    # Then
    assert metric.editable_pixels == 3
    assert metric.mouth_pixels == 2
    assert metric.editable_mse == pytest.approx(2 / 3)
    assert metric.mouth_mse == pytest.approx(1.0)


def test_identity_macro_differs_from_frame_micro_for_imbalanced_clips() -> None:
    # Given
    clips = (
        ClipMetric("a-long", "a", 100, 100, 0.01, 0.01, 0.9, 0.9),
        ClipMetric("b-short", "b", 1, 1, 1.0, 1.0, 0.1, 0.1),
    )

    # When
    summary = aggregate_reconstruction(clips)

    # Then
    assert summary["frame_micro"]["editable_mse"] == pytest.approx(2 / 101)
    assert summary["identity_macro"]["editable_mse"] == pytest.approx(0.505)


def test_missing_variant_is_unavailable_and_never_substituted(tmp_path: Path) -> None:
    # Given / When
    protocol = build_protocol(
        output=tmp_path / "protocol.json",
        pairs=(
            {
                "pair_id": "recon-a",
                "mode": "reconstruction",
                "source_identity": "a",
                "source_clip": "a0",
                "driver_identity": "a",
                "driver_clip": "a0",
            },
        ),
        variants={"B-L96": None},
        source_manifest_sha256="a" * 64,
        index_file_sha256="b" * 64,
    )

    # Then
    variant = protocol["variants"]["B-L96"]
    assert variant["status"] == "unavailable"
    assert variant["artifact"] is None
    assert variant["reason"]


def test_protocol_rejects_duplicate_pairs_and_mixed_hash(tmp_path: Path) -> None:
    # Given
    pair = {
        "pair_id": "same",
        "mode": "reconstruction",
        "source_identity": "a",
        "source_clip": "a0",
        "driver_identity": "a",
        "driver_clip": "a0",
    }

    # When / Then
    with pytest.raises(ProtocolContractError, match="duplicate"):
        build_protocol(tmp_path / "bad.json", pairs=(pair, pair), variants={}, source_manifest_sha256="a" * 64, index_file_sha256="b" * 64)
    build_protocol(tmp_path / "good.json", pairs=(pair,), variants={}, source_manifest_sha256="a" * 64, index_file_sha256="b" * 64)
    data = (tmp_path / "good.json").read_text().replace("a0", "stale", 1)
    (tmp_path / "good.json").write_text(data)
    with pytest.raises(ProtocolContractError, match="hash"):
        load_protocol(tmp_path / "good.json")


def test_artifact_hash_is_reproducible_and_stale_files_fail(tmp_path: Path) -> None:
    # Given
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"stable")
    expected = hashlib.sha256(b"stable").hexdigest()

    # When / Then
    assert verify_artifact(artifact, expected) == expected
    artifact.write_bytes(b"changed")
    with pytest.raises(EvaluationContractError, match="stale"):
        verify_artifact(artifact, expected)


def test_protocol_rejects_path_traversal_identifiers(tmp_path: Path) -> None:
    # Given
    pair = {
        "pair_id": "../escape",
        "mode": "reconstruction",
        "source_identity": "a",
        "source_clip": "a0",
        "driver_identity": "a",
        "driver_clip": "a0",
    }

    # When / Then
    with pytest.raises(ProtocolContractError, match="malformed pair_id"):
        build_protocol(tmp_path / "protocol.json", pairs=(pair,), variants={}, source_manifest_sha256="a" * 64, index_file_sha256="b" * 64)
