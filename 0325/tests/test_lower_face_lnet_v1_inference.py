from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

import lower_face_generator_v2.inference_lnet_v1 as inference
from lower_face_generator_v2.contract_lnet_v1 import ARCHITECTURE_ID
from lower_face_generator_v2.inference_lnet_v1 import (
    InferenceContractError,
    build_ffmpeg_command,
    deterministic_frame_mapping,
    load_strict_checkpoint,
    ownership_checks,
)
from lower_face_generator_v2.lnet_v1 import LowerFaceLNetV1, LowerFaceLNetV1Config
from lower_face_generator_v2.losses_lnet_v1 import STAGE_TERMS
from lower_face_generator_v2.trainer_lnet_v1 import (
    CANDIDATE_GATE_SCHEMA,
    CHECKPOINT_SCHEMA,
    CandidateGateConfig,
)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _checkpoint(
    path: Path,
    manifest_hash: str,
    index_hash: str,
    stage_id: str = "M0",
    *,
    base_channels: int = 4,
    global_step: int = 1,
) -> None:
    config = {"base_channels": base_channels, "raster_sigma": 2.5}
    config_hash = _sha(json.dumps(config, sort_keys=True, separators=(",", ":")).encode())
    torch.save(
        {
            "schema_version": CHECKPOINT_SCHEMA,
            "metadata": {
                "architecture_id": ARCHITECTURE_ID,
                "stage_id": stage_id,
                "model_config_sha256": config_hash,
                "source_manifest_sha256": manifest_hash,
                "index_file_sha256": index_hash,
                "loss_config_sha256": "c" * 64,
            },
            "model_config": config,
            "model": LowerFaceLNetV1(LowerFaceLNetV1Config(**config)).state_dict(),
            "global_step": global_step,
        },
        path,
    )


def test_strict_checkpoint_load_rejects_wrong_provenance_without_scratch_fallback(
    tmp_path: Path,
) -> None:
    # Given
    manifest = tmp_path / "manifest.jsonl"
    index = tmp_path / "index.json"
    manifest.write_bytes(b"manifest\n")
    index.write_bytes(b"index\n")
    checkpoint = tmp_path / "model.pth"
    _checkpoint(checkpoint, _sha(manifest.read_bytes()), "0" * 64)

    # When / Then
    with pytest.raises(InferenceContractError, match="index file hash"):
        load_strict_checkpoint(
            checkpoint,
            manifest,
            index,
            index,
            torch.device("cpu"),
            expected_checkpoint_sha256=_sha(checkpoint.read_bytes()),
        )


def test_strict_checkpoint_rejects_mutated_active_index_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "manifest.jsonl"
    training_index = tmp_path / "index.json"
    active_index = tmp_path / "index-mutated.json"
    manifest.write_bytes(b"manifest\n")
    training_index.write_text('{"records":[]}\n', encoding="utf-8")
    active_index.write_text('{ "records": [] }\n', encoding="utf-8")
    checkpoint = tmp_path / "model.pth"
    _checkpoint(
        checkpoint,
        _sha(manifest.read_bytes()),
        _sha(training_index.read_bytes()),
    )
    monkeypatch.setattr(
        LowerFaceLNetV1,
        "load_state_dict",
        lambda *_args, **_kwargs: pytest.fail("model state loaded for stale index"),
    )

    with pytest.raises(InferenceContractError, match="active inference index file SHA-256"):
        load_strict_checkpoint(
            checkpoint,
            manifest,
            training_index,
            active_index,
            torch.device("cpu"),
            expected_checkpoint_sha256=_sha(checkpoint.read_bytes()),
        )


def test_strict_inference_checkpoint_requires_digest_before_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"not-deserialized")
    manifest = tmp_path / "manifest.jsonl"
    index = tmp_path / "index.json"
    manifest.write_bytes(b"manifest\n")
    index.write_bytes(b"index\n")
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("deserializer called"))

    with pytest.raises(InferenceContractError, match="expected SHA-256 is required"):
        load_strict_checkpoint(
            checkpoint,
            manifest,
            index,
            index,
            torch.device("cpu"),
        )


@pytest.mark.parametrize("stage_id", sorted(STAGE_TERMS))
def test_strict_checkpoint_load_accepts_each_canonical_stage(tmp_path: Path, stage_id: str) -> None:
    # Given
    manifest = tmp_path / "manifest.jsonl"
    index = tmp_path / "index.json"
    manifest.write_bytes(b"manifest\n")
    index.write_bytes(b"index\n")
    checkpoint = tmp_path / "model.pth"
    _checkpoint(checkpoint, _sha(manifest.read_bytes()), _sha(index.read_bytes()), stage_id)

    # When
    loaded = load_strict_checkpoint(
        checkpoint,
        manifest,
        index,
        index,
        torch.device("cpu"),
        expected_checkpoint_sha256=_sha(checkpoint.read_bytes()),
    )

    # Then
    assert loaded.metadata["stage_id"] == stage_id


def test_strict_checkpoint_missing_candidate_gate_provenance_never_claims_trained(
    tmp_path: Path,
) -> None:
    # Given
    manifest = tmp_path / "manifest.jsonl"
    index = tmp_path / "index.json"
    manifest.write_bytes(b"manifest\n")
    index.write_bytes(b"index\n")
    checkpoint = tmp_path / "checkpoint_best.pth"
    _checkpoint(
        checkpoint,
        _sha(manifest.read_bytes()),
        _sha(index.read_bytes()),
        base_channels=36,
        global_step=100,
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert isinstance(payload, dict)
    payload["metrics"] = {
        "reconstruction_support": 0.0,
        "geometry_authority_margin": 1.0,
        "audio_authority_margin": 1.0,
        "audio_response_delta": 1.0,
        "reference_invariance": 0.0,
        "reference_counterfactual_delta": 1.0,
        "ownership_overlap": 0.0,
        "ownership_unassigned": 0.0,
        "nose_error": 0.0,
        "exterior_error": 0.0,
    }
    torch.save(payload, checkpoint)

    # When
    loaded = load_strict_checkpoint(
        checkpoint,
        manifest,
        index,
        index,
        torch.device("cpu"),
        expected_checkpoint_sha256=_sha(checkpoint.read_bytes()),
    )

    # Then
    assert loaded.status == "controlled_smoke_untrained"


def test_strict_checkpoint_verified_eligible_candidate_gate_claims_trained(
    tmp_path: Path,
) -> None:
    # Given
    manifest = tmp_path / "manifest.jsonl"
    index = tmp_path / "index.json"
    manifest.write_bytes(b"manifest\n")
    index.write_bytes(b"index\n")
    checkpoint = tmp_path / "model.pth"
    _checkpoint(
        checkpoint,
        _sha(manifest.read_bytes()),
        _sha(index.read_bytes()),
        base_channels=36,
        global_step=100,
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert isinstance(payload, dict)
    gate_config = asdict(CandidateGateConfig())
    gate_metrics = {
        "reconstruction_support": 0.0,
        "geometry_authority_margin": 1.0,
        "audio_authority_margin": 1.0,
        "audio_response_delta": 1.0,
        "reference_invariance": 0.0,
        "reference_counterfactual_delta": 1.0,
        "ownership_overlap": 0.0,
        "ownership_unassigned": 0.0,
        "nose_error": 0.0,
        "exterior_error": 0.0,
    }
    payload["candidate_gate"] = {
        "schema_version": CANDIDATE_GATE_SCHEMA,
        "decision": True,
        "metrics": gate_metrics,
        "config": gate_config,
        "config_sha256": _sha(
            json.dumps(gate_config, sort_keys=True, separators=(",", ":")).encode()
        ),
    }
    torch.save(payload, checkpoint)

    # When
    loaded = load_strict_checkpoint(
        checkpoint,
        manifest,
        index,
        index,
        torch.device("cpu"),
        expected_checkpoint_sha256=_sha(checkpoint.read_bytes()),
    )

    # Then
    assert loaded.status == "trained"


@pytest.mark.parametrize(
    ("mutation", "expected", "observed"),
    (
        ("WRONG_STAGE", "one of M0, M1, M2, M3, M4, M5", "'WRONG_STAGE'"),
        (None, "one of M0, M1, M2, M3, M4, M5", "<missing>"),
        (7, "one of M0, M1, M2, M3, M4, M5", "<int>"),
    ),
)
def test_strict_checkpoint_load_rejects_invalid_stage_before_state_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str | int | None,
    expected: str,
    observed: str,
) -> None:
    # Given
    manifest = tmp_path / "manifest.jsonl"
    index = tmp_path / "index.json"
    manifest.write_bytes(b"manifest\n")
    index.write_bytes(b"index\n")
    checkpoint = tmp_path / "model.pth"
    _checkpoint(checkpoint, _sha(manifest.read_bytes()), _sha(index.read_bytes()))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert isinstance(payload, dict)
    metadata = payload["metadata"]
    assert isinstance(metadata, dict)
    if mutation is None:
        del metadata["stage_id"]
    else:
        metadata["stage_id"] = mutation
    torch.save(payload, checkpoint)
    monkeypatch.setattr(
        LowerFaceLNetV1,
        "load_state_dict",
        lambda *_args, **_kwargs: pytest.fail("stage validation occurred after state loading"),
    )

    # When / Then
    with pytest.raises(InferenceContractError) as error:
        load_strict_checkpoint(
            checkpoint,
            manifest,
            index,
            index,
            torch.device("cpu"),
            expected_checkpoint_sha256=_sha(checkpoint.read_bytes()),
        )
    assert str(checkpoint) in str(error.value)
    assert f"expected={expected}" in str(error.value)
    assert f"observed={observed}" in str(error.value)


def test_strict_checkpoint_load_rejects_expected_stage_mismatch_before_state_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    manifest = tmp_path / "manifest.jsonl"
    index = tmp_path / "index.json"
    manifest.write_bytes(b"manifest\n")
    index.write_bytes(b"index\n")
    checkpoint = tmp_path / "model.pth"
    _checkpoint(checkpoint, _sha(manifest.read_bytes()), _sha(index.read_bytes()), "M0")
    monkeypatch.setattr(
        LowerFaceLNetV1,
        "load_state_dict",
        lambda *_args, **_kwargs: pytest.fail("stage validation occurred after state loading"),
    )

    # When / Then
    with pytest.raises(InferenceContractError) as error:
        load_strict_checkpoint(
            checkpoint,
            manifest,
            index,
            index,
            torch.device("cpu"),
            expected_checkpoint_sha256=_sha(checkpoint.read_bytes()),
            expected_stage="M1",
        )
    assert str(checkpoint) in str(error.value)
    assert "expected=M1" in str(error.value)
    assert "observed='M0'" in str(error.value)


def test_frame_mapping_is_deterministic_at_different_length_boundaries() -> None:
    # Given / When
    mapping = deterministic_frame_mapping(
        source_frames=3,
        driver_frames=6,
        driver_start=0,
        driver_end=6,
        source_fps=2.0,
        driver_fps=4.0,
    )

    # Then
    assert [(item.source_frame, item.driver_frame) for item in mapping] == [
        (0, 0),
        (0, 1),
        (1, 2),
        (2, 3),
        (2, 4),
        (2, 5),
    ]
    assert [item.timestamp_seconds for item in mapping] == pytest.approx(
        [0, 0.25, 0.5, 0.75, 1.0, 1.25]
    )


def test_ownership_checks_require_exact_source_preservation() -> None:
    # Given
    source = np.zeros((2, 3, 4, 5), dtype=np.float32)
    final = source.copy()
    final[:, :, 1:3, 1:4] = 0.5
    alpha = np.zeros((2, 1, 4, 5), dtype=np.float32)
    alpha[:, :, 1:3, 1:4] = 1
    ownership = np.repeat(alpha, 3, axis=1) / 3
    nose = np.zeros_like(alpha)

    # When
    checks = ownership_checks(source, final, alpha, ownership, nose)

    # Then
    assert checks == {
        "ownership_overlap_pixels": 0,
        "ownership_unassigned_pixels": 0,
        "nose_max_abs": 0.0,
        "exterior_max_abs": 0.0,
        "source_preserved_bit_exact": True,
    }


def test_media_command_maps_h264_and_synchronized_audio(tmp_path: Path) -> None:
    # Given / When
    command = build_ffmpeg_command(
        frame_pattern=tmp_path / "frames" / "%06d.png",
        output=tmp_path / "out.mp4",
        fps=25.0,
        audio=tmp_path / "driver.wav",
        audio_start_seconds=1.2,
        frame_count=10,
    )

    # Then
    assert command[0] == "ffmpeg"
    assert command[command.index("-c:v") + 1] == "libx264"
    assert command[command.index("-c:a") + 1] == "aac"
    assert command[command.index("-map") + 1] == "0:v:0"
    assert "1:a:0" in command
    assert command[command.index("-t") + 1] == "0.400000000"


def test_missing_ffmpeg_is_normalized_at_media_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given
    monkeypatch.setattr(inference.shutil, "which", lambda _name: None)

    # When / Then
    with pytest.raises(InferenceContractError, match="media binary"):
        inference._run(["ffmpeg", "-version"])
