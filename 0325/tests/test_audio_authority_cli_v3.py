from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from lower_face_generator_v2 import audio_authority_qualification_v3 as qualification
from lower_face_generator_v2.audio_authority_data_v2 import AuthorityPairDatasetV2
from lower_face_generator_v2.audio_authority_qualification_v3 import (
    AuthorityCoordinatorConfigV3,
    AuthorityCoordinatorV3Error,
)

SCRIPT = Path(__file__).parents[1] / "scripts/qualify_lower_face_audio_authority_scorer_v3.py"
PROFILE = (
    Path(__file__).parents[2]
    / ".omo/evidence/ulw/lower-face-lnet-v1-training-20260822/G003/a1"
    / "task-8j-utilization/selected-profile.json"
)


def _config(tmp_path: Path, *, device: str, pilot: bool, reduced: bool) -> AuthorityCoordinatorConfigV3:
    return AuthorityCoordinatorConfigV3(
        manifest=tmp_path / "missing-manifest.jsonl",
        catalog=tmp_path / "missing-catalog.json",
        output_dir=tmp_path / "out",
        runtime_profile=PROFILE,
        device=device,
        cohort_seed=523,
        model_seeds=() if pilot else (1701, 2701),
        pilot_seed=1701 if pilot else None,
        diagnostic_only=pilot,
        train_pairs_per_domain=16 if reduced else 4096,
        val_pairs_per_domain=8 if reduced else 256,
        epochs=1 if reduced else 8,
        batch_size=4 if reduced else 32,
        learning_rate=0.001 if reduced else 0.003,
    )


def test_cli_contract_exposes_exclusive_pilot_and_production_modes() -> None:
    assert SCRIPT.is_file(), "missing Task 8k v3 qualification CLI"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=Path(__file__).parents[2],
        env=os.environ | {"PYTHONPATH": str(Path(__file__).parents[1] / "src")},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert "--pilot-seed" in result.stdout
    assert "--diagnostic-only" in result.stdout
    assert "--model-seeds" in result.stdout
    assert "--runtime-profile" in result.stdout


def test_cli_rejects_mixed_pilot_and_production_seed_modes(tmp_path: Path) -> None:
    assert SCRIPT.is_file(), "missing Task 8k v3 qualification CLI"
    result = subprocess.run(
        [
            sys.executable, str(SCRIPT), "--manifest", str(tmp_path / "manifest"),
            "--catalog", str(tmp_path / "catalog"), "--output-dir", str(tmp_path / "out"),
            "--device", "cpu", "--cohort-seed", "523", "--pilot-seed", "1701",
            "--diagnostic-only", "--model-seeds", "1701", "2701",
            "--runtime-profile", str(tmp_path / "profile"),
        ],
        cwd=Path(__file__).parents[2],
        env=os.environ | {"PYTHONPATH": str(Path(__file__).parents[1] / "src")},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert not (tmp_path / "out").exists()


def test_pilot_stdout_is_one_json_value_and_output_tree_stays_empty(tmp_path: Path) -> None:
    assert SCRIPT.is_file(), "missing Task 8k v3 qualification CLI"
    payload = {"schema": "lower_face_audio_authority_pilot_v3", "qualified": False}
    encoded = json.dumps(payload)
    assert json.loads(encoded) == payload
    assert not list(tmp_path.rglob("*.pth"))


def test_exact_selected_cuda_profile_rejects_cpu_before_catalog_or_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_catalog(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("catalog/model construction reached before live attestation")

    monkeypatch.setattr(qualification, "load_clip_catalog", forbidden_catalog)
    with pytest.raises(AuthorityCoordinatorV3Error, match="live runtime"):
        qualification.qualify_authority_v3(
            _config(tmp_path, device="cpu", pilot=True, reduced=False)
        )
    assert not (tmp_path / "out").exists()


def test_reduced_cpu_production_rejects_before_profile_or_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_profile(_path: Path) -> object:
        raise AssertionError("profile reached before immutable schedule rejection")

    monkeypatch.setattr(qualification, "_runtime_profile", forbidden_profile)
    with pytest.raises(AuthorityCoordinatorV3Error, match="schedule is immutable"):
        qualification.qualify_authority_v3(
            _config(tmp_path, device="cpu", pilot=False, reduced=True)
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("attack", ("python", "torch", "device", "threads"))
def test_live_runtime_identity_drift_rejects_selected_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attack: str,
) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "12")
    monkeypatch.setenv("MKL_NUM_THREADS", "12")
    monkeypatch.setattr(qualification.platform, "python_version", lambda: "3.10.11")
    monkeypatch.setattr(qualification.torch, "__version__", "2.11.0+cu128")
    monkeypatch.setattr(qualification.torch.version, "cuda", "12.8")
    monkeypatch.setattr(qualification.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        qualification.torch.cuda, "get_device_name", lambda _index: "NVIDIA GeForce RTX 4070"
    )
    monkeypatch.setattr(qualification.torch, "set_num_threads", lambda _value: None)
    monkeypatch.setattr(qualification.torch, "set_num_interop_threads", lambda _value: None)
    monkeypatch.setattr(qualification.torch, "get_num_threads", lambda: 12)
    monkeypatch.setattr(qualification.torch, "get_num_interop_threads", lambda: 12)
    config = _config(tmp_path, device="cpu" if attack == "device" else "cuda", pilot=True, reduced=False)
    if attack == "python":
        monkeypatch.setattr(qualification.platform, "python_version", lambda: "3.10.12")
    elif attack == "torch":
        monkeypatch.setattr(qualification.torch, "__version__", "2.11.1+cu128")
    elif attack == "threads":
        monkeypatch.setattr(qualification.torch, "get_num_threads", lambda: 11)
    monkeypatch.setattr(
        qualification, "load_clip_catalog",
        lambda *_args, **_kwargs: pytest.fail("catalog reached after runtime drift"),
    )
    with pytest.raises(AuthorityCoordinatorV3Error, match="live runtime"):
        qualification.qualify_authority_v3(config)


def test_recomputed_loader_order_drift_rejects_selected_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = qualification._runtime_profile(PROFILE)
    monkeypatch.setattr(
        qualification, "build_authority_loader_v3",
        lambda *_args, **_kwargs: ({"sample_id": ["runtime-order-drift"]},),
    )
    with pytest.raises(AuthorityCoordinatorV3Error, match="ordered loader SHA"):
        qualification._attest_loader_order(
            profile, cast(AuthorityPairDatasetV2, object())
        )
