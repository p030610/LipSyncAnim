from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "0325" / "scripts" / "smoke_lower_face_lnet_v1.py"


def _module():
    spec = importlib.util.spec_from_file_location("smoke_lower_face_lnet_v1", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _capacity() -> dict:
    return {
        "status": "pass",
        "native_default": True,
        "base_channels": 36,
        "input_shapes": {
            "source_rgb": [1, 3, 256, 320],
            "references_rgb": [1, 5, 3, 256, 320],
            "audio_window": [1, 17, 768],
        },
        "total_parameters": 25_416_651,
        "trainable_parameters": 25_416_651,
        "device": "NVIDIA GeForce RTX 4070",
        "total_vram_gib": 12.0,
        "torch_version": "2.11.0+cu128",
        "cuda_version": "12.8",
        "amp": True,
        "forward_finite": True,
        "backward_finite": True,
        "optimizer_step_finite": True,
        "peak_allocated_gib": 4.0,
        "peak_reserved_gib": 5.0,
        "allocated_below_11_gib": True,
        "reserved_below_11_gib": True,
        "elapsed_seconds": 1.0,
        "stage": "M0",
    }


def test_help_exposes_foreground_capacity_and_report_contract() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "--output-dir" in completed.stdout
    assert "--evidence-dir" in completed.stdout
    assert "--capacity-only" in completed.stdout


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("base_channels", 24, "native default"),
        ("native_default", False, "native default"),
        ("backward_finite", False, "backward"),
        ("optimizer_step_finite", False, "optimizer"),
        ("peak_reserved_gib", 11.01, "reserved"),
    ],
)
def test_capacity_parser_rejects_reduced_or_incomplete_measurement(
    field: str, value: int | float | bool, pattern: str
) -> None:
    capacity = _capacity()
    capacity[field] = value
    with pytest.raises(ValueError, match=pattern):
        _module().validate_capacity_report(capacity)


def test_report_parser_checks_hashes_labels_ownership_and_domain_truth(tmp_path: Path) -> None:
    artifact = tmp_path / "controlled_smoke_untrained.mp4"
    artifact.write_bytes(b"bounded-media")
    report = {
        "schema_version": "lower_face_lnet_v1_t6_report_v1",
        "status": "pass",
        "checkpoint_label": "controlled_smoke_untrained",
        "capacity": _capacity(),
        "domains": {
            "hdtf": {
                "status": "pass",
                "actually_usable": True,
                "clips": [
                    {"clip_id": "a", "status": "pass"},
                    {"clip_id": "b", "status": "pass"},
                ],
            },
            "voxceleb2": {
                "status": "fallback",
                "actually_usable": False,
                "missing_artifacts": ["mask_cache_v5"],
                "fallback": {"name": "legacy_v2_contract_probe", "status": "pass"},
                "clips": [],
            },
        },
        "ownership": {
            "overlap_pixels": 0,
            "unassigned_pixels": 0,
            "nose_max_abs": 0.0,
            "exterior_max_abs": 0.0,
        },
        "m4_real_mel": {"status": "pass", "loss_finite": True, "syncnet_loss_finite": True},
        "artifacts": [
            {
                "path": str(artifact.relative_to(tmp_path)),
                "sha256": _sha(artifact),
                "bytes": artifact.stat().st_size,
                "label": "controlled_smoke_untrained",
            }
        ],
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    _module().validate_report(report_path)

    report["artifacts"][0]["sha256"] = "0" * 64
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        _module().validate_report(report_path)


def test_report_parser_rejects_false_domain_success_and_double_lip(tmp_path: Path) -> None:
    artifact = tmp_path / "controlled_smoke_untrained.npz"
    artifact.write_bytes(b"arrays")
    report = {
        "schema_version": "lower_face_lnet_v1_t6_report_v1",
        "status": "pass",
        "checkpoint_label": "controlled_smoke_untrained",
        "capacity": _capacity(),
        "domains": {
            "voxceleb2": {
                "status": "pass",
                "actually_usable": False,
                "missing_artifacts": ["mask_cache_v5"],
                "clips": [{"clip_id": "fabricated", "status": "pass"}],
            }
        },
        "ownership": {
            "overlap_pixels": 1,
            "unassigned_pixels": 0,
            "nose_max_abs": 0.0,
            "exterior_max_abs": 0.0,
        },
        "m4_real_mel": {"status": "pass", "loss_finite": True, "syncnet_loss_finite": True},
        "artifacts": [
            {
                "path": artifact.name,
                "sha256": _sha(artifact),
                "bytes": artifact.stat().st_size,
                "label": "trained",
            }
        ],
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="unavailable domain|ownership|label"):
        _module().validate_report(path)
