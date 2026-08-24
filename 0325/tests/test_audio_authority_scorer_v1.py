from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from lower_face_generator_v2.audio_authority_checkpoint_v1 import (
    AuthorityCheckpointError,
    QualificationMetrics,
    load_qualified_authority_checkpoint,
    save_qualified_authority_checkpoint,
)
from lower_face_generator_v2.audio_authority_data_v1 import (
    AuthorityDataError,
    AuthorityPairSpec,
    validate_pair_spec,
)
from lower_face_generator_v2.losses_lnet_v1 import AudioAuthorityScorerV1, LNetV1Loss


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _valid_spec() -> AuthorityPairSpec:
    return AuthorityPairSpec(
        sample_id=_sha("sample"), split="val", domain="hdtf", identity="speaker-a",
        clip_id="clip-a", frame_index=30, temporal_frame_index=45, temporal_offset=15,
        cross_identity="speaker-b", cross_clip_id="clip-b", cross_frame_index=20,
        matched_audio_padded=False, temporal_audio_padded=False,
        cross_audio_padded=False, matched_audio_sha256=_sha("matched"),
        temporal_audio_sha256=_sha("temporal"), cross_audio_sha256=_sha("cross"),
    )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("matched_audio_padded", True),
        ("temporal_audio_padded", True),
        ("cross_audio_padded", True),
        ("temporal_offset", 0),
        ("cross_identity", "speaker-a"),
        ("cross_clip_id", "clip-a"),
        ("temporal_audio_sha256", _sha("matched")),
        ("cross_audio_sha256", _sha("matched")),
    ),
)
def test_pair_contract_rejects_padding_silence_and_accidental_matches(
    field: str, value: str | int | bool
) -> None:
    with pytest.raises(AuthorityDataError):
        validate_pair_spec(replace(_valid_spec(), **{field: value}))


def test_pair_contract_accepts_declared_same_clip_temporal_and_cross_identity() -> None:
    spec = _valid_spec()

    validate_pair_spec(spec)

    assert spec.temporal_frame_index == spec.frame_index + spec.temporal_offset
    assert spec.cross_identity != spec.identity


def _metrics(domain: str, win_rate: float = 0.8, margin: float = 0.1) -> QualificationMetrics:
    return QualificationMetrics(
        domain=domain, pair_count=10, win_count=8,
        matched_mean=0.2, temporal_mean=0.35, cross_mean=0.4,
        win_rate=win_rate, aggregate_margin=margin,
    )


def _save(tmp_path: Path, metrics: tuple[QualificationMetrics, ...]) -> tuple[Path, str]:
    path = tmp_path / "authority.pth"
    model = AudioAuthorityScorerV1(embedding_dim=8)
    save_qualified_authority_checkpoint(
        path, model=model, metrics=metrics,
        provenance={
            "manifest_sha256": _sha("manifest"), "catalog_sha256": _sha("catalog"),
            "cohort_sha256": _sha("cohort"), "config_sha256": _sha("config"),
            "code_sha256": _sha("code"), "dependency_sha256": _sha("dependency"),
        },
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, digest


def test_safe_checkpoint_round_trip_passes_existing_strict_loader(tmp_path: Path) -> None:
    path, digest = _save(tmp_path, (_metrics("hdtf"), _metrics("voxceleb2")))

    payload = load_qualified_authority_checkpoint(path, expected_sha256=digest)
    scorer = LNetV1Loss._load_authority_scorer(path, digest)

    assert payload["qualified"] is True
    assert scorer.architecture_id == "lower_face_audio_authority_scorer_v1"
    assert json.loads(path.with_suffix(".pth.json").read_text())["checkpoint_sha256"] == digest


@pytest.mark.parametrize(
    ("metrics", "expected"),
    (
        ((_metrics("hdtf"),), "both production domains"),
        ((_metrics("hdtf", win_rate=0.69), _metrics("voxceleb2")), "win rate"),
        ((_metrics("hdtf", margin=0.049), _metrics("voxceleb2")), "margin"),
    ),
)
def test_checkpoint_fails_closed_when_domain_gate_is_incomplete(
    tmp_path: Path, metrics: tuple[QualificationMetrics, ...], expected: str
) -> None:
    with pytest.raises(AuthorityCheckpointError, match=expected):
        _save(tmp_path, metrics)


def test_checkpoint_rejects_wrong_hash_architecture_schema_and_unsafe_payload(tmp_path: Path) -> None:
    path, digest = _save(tmp_path, (_metrics("hdtf"), _metrics("voxceleb2")))
    with pytest.raises(AuthorityCheckpointError):
        load_qualified_authority_checkpoint(path, expected_sha256="0" * 64)

    payload = torch.load(path, map_location="cpu", weights_only=True)
    for field, value in (("architecture_id", "wrong"), ("schema_version", "wrong")):
        malformed = tmp_path / f"{field}.pth"
        torch.save(payload | {field: value}, malformed)
        with pytest.raises(AuthorityCheckpointError):
            load_qualified_authority_checkpoint(
                malformed, expected_sha256=hashlib.sha256(malformed.read_bytes()).hexdigest()
            )

    unsafe = tmp_path / "unsafe.pth"
    torch.save({"unsafe": Path("payload")}, unsafe)
    with pytest.raises(AuthorityCheckpointError):
        load_qualified_authority_checkpoint(
            unsafe, expected_sha256=hashlib.sha256(unsafe.read_bytes()).hexdigest()
        )


def test_checkpoint_rejects_wrong_config_binding(tmp_path: Path) -> None:
    path, digest = _save(tmp_path, (_metrics("hdtf"), _metrics("voxceleb2")))
    sidecar = path.with_name(f"{path.name}.json")
    identity = json.loads(sidecar.read_text(encoding="utf-8"))
    identity["model_config_sha256"] = "0" * 64
    sidecar.write_text(json.dumps(identity), encoding="utf-8")

    with pytest.raises(AuthorityCheckpointError, match="provenance binding"):
        load_qualified_authority_checkpoint(path, expected_sha256=digest)
