from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lower_face_generator_v2.catalog_lnet_v1 import CatalogBuildConfig, build_clip_catalog


SCRIPT = Path(__file__).parents[1] / "scripts/qualify_lower_face_audio_authority_scorer_v2.py"


@pytest.fixture
def authority_files(tmp_path: Path) -> tuple[Path, Path]:
    rows: list[dict[str, str | int | float]] = []
    for split_index, split in enumerate(("train", "val")):
        for domain_index, domain in enumerate(("hdtf", "voxceleb2")):
            for identity_index in range(2):
                clip_id = f"{split}-{domain}-{identity_index}"
                root = tmp_path / clip_id
                root.mkdir()
                identity_phase = domain_index * 0.03 + identity_index * 1.4
                frames = np.arange(96, dtype=np.float32)[:, None]
                channels = np.linspace(0.2, 1.3, 81, dtype=np.float32)[None, :]
                geometry = np.sin(frames * 0.31 + identity_phase) * channels
                tokens = np.arange(192, dtype=np.float32)[:, None]
                mapped_frames = np.floor(tokens * 0.5 + 0.5).astype(np.int64).clip(0, 95)
                mapped_geometry = geometry[mapped_frames[:, 0], :80]
                audio = np.tile(mapped_geometry, (1, 10))[:, :768].copy()
                audio_path = root / "audio.npy"
                geometry_path = root / "geometry81.npy"
                np.save(audio_path, audio)
                np.save(geometry_path, geometry.astype(np.float32))
                rows.append({
                    "version": "lower_face_completion_dataset_v2",
                    "version_v5": "lower_face_mask_cache_v5_2",
                    "mask_cache_format_v5": "fixture",
                    "domain": domain,
                    "identity": f"{split}-{domain}-speaker-{identity_index}",
                    "clip_id": clip_id,
                    "split": split,
                    "frame_count": 96,
                    "fps": 25.0,
                    "root": str(root),
                    "lower_face_points": str(root / "points.npy"),
                    "geometry81": str(geometry_path),
                    "audio_features": str(audio_path),
                    "mask_cache_v5": str(root / "masks"),
                })
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    catalog = tmp_path / "catalog.json"
    build_clip_catalog(CatalogBuildConfig(manifest=manifest, output=catalog))
    return manifest, catalog


def _run(authority_files: tuple[Path, Path], output: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    manifest, catalog = authority_files
    root = Path(__file__).parents[2]
    return subprocess.run(
        [
            sys.executable, str(SCRIPT), "--manifest", str(manifest), "--catalog", str(catalog),
            "--output-dir", str(output), "--device", "cpu", "--cohort-seed", "523",
            "--model-seeds", "1701", "2701", "--train-pairs-per-domain", "8",
            "--val-pairs-per-domain", "4", "--epochs", "1", "--batch-size", "4",
            "--learning-rate", "0.003", *extra,
        ],
        cwd=root, env=os.environ | {"PYTHONPATH": str(root / "0325/src")},
        capture_output=True, text=True, check=False,
    )


def test_cpu_cli_undertrained_candidate_is_finite_deterministic_and_fail_closed(
    authority_files: tuple[Path, Path], tmp_path: Path
) -> None:
    assert SCRIPT.is_file(), "missing Task 8e qualification CLI"
    output = tmp_path / "production"
    result = _run(authority_files, output)
    assert result.returncode != 0
    assert not output.exists()
    diagnostic = json.loads((tmp_path / "production.diagnostic.json").read_text())
    assert diagnostic["qualified"] is False
    assert diagnostic["production_bundle"] is False
    assert diagnostic["candidate"]["model_seed"] == 1701
    assert diagnostic["candidate"]["fixed_val_repeat_equal"] is True
    assert len(diagnostic["candidate"]["history"]) == 1
    assert {metric["domain"] for metric in diagnostic["candidate"]["metrics"]} == {
        "hdtf", "voxceleb2",
    }
    assert diagnostic["candidate"]["candidate_qualified"] is False


def test_cpu_cli_interruption_emits_only_nonqualified_diagnostic(
    authority_files: tuple[Path, Path], tmp_path: Path
) -> None:
    assert SCRIPT.is_file(), "missing Task 8e qualification CLI"
    output = tmp_path / "production"
    result = _run(authority_files, output, "--inject-failure", "after_seed_1701")
    assert result.returncode != 0
    assert not output.exists()
    assert json.loads((tmp_path / "production.diagnostic.json").read_text())["qualified"] is False
