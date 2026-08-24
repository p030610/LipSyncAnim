from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Literal

from typing_extensions import assert_never

import numpy as np
import pytest
import torch

from lower_face_generator_v2.audio_authority_data_v2 import (
    AuthorityDataV2Error,
    AuthorityCohortBuildV2,
    AuthorityPairDatasetV2,
    build_authority_cohort_v2,
    build_mapped_window_v2,
    half_up_audio_token_to_video_frame,
    validate_authority_pair_spec_v2,
)
from lower_face_generator_v2.catalog_lnet_v1 import CatalogBuildConfig, ClipCatalog, build_clip_catalog


Attack = Literal[
    "test_split", "same_identity", "temporal_offset", "padding", "underflow",
    "overflow", "deduplicated", "order_alias", "geometry_swap_alias", "mapping_stale",
]
CohortAttack = Literal[
    "cohort_sha", "version", "seed", "catalog", "preflight", "mapping",
    "sample_ids", "train_count", "test_count",
]
_AUDIT_SCRIPT = Path(__file__).parents[1] / "scripts/audit_lower_face_audio_authority_mapping_v2.py"
_AUDIT_SPEC = importlib.util.spec_from_file_location("authority_audit_v2", _AUDIT_SCRIPT)
assert _AUDIT_SPEC is not None and _AUDIT_SPEC.loader is not None
_AUDIT_MODULE = importlib.util.module_from_spec(_AUDIT_SPEC)
_AUDIT_SPEC.loader.exec_module(_AUDIT_MODULE)


def _run_audit(
    catalog: ClipCatalog, output: Path, workers: int = 0
) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).parents[2]
    return subprocess.run(
        [
            sys.executable, str(root / "0325/scripts/audit_lower_face_audio_authority_mapping_v2.py"),
            "--manifest", catalog.manifest_path, "--catalog", str(Path(catalog.manifest_path).parent / "catalog.json"),
            "--output", str(output), "--train-pairs-per-domain", "2",
            "--val-pairs-per-domain", "1", "--cohort-seed", "523", "--workers", str(workers),
        ],
        cwd=root,
        env=os.environ | {"PYTHONPATH": str(root / "0325/src")},
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def authority_catalog(tmp_path: Path):
    rows: list[dict[str, str | int | float]] = []
    for split_index, split in enumerate(("train", "val")):
        for domain_index, domain in enumerate(("hdtf", "voxceleb2")):
            for identity_index in range(2):
                clip_id = f"{split}-{domain}-{identity_index}"
                root = tmp_path / clip_id
                root.mkdir()
                phase = float(split_index * 4 + domain_index * 2 + identity_index)
                time = np.arange(128, dtype=np.float32)[:, None]
                channels = np.linspace(-0.4, 0.4, 768, dtype=np.float32)[None, :]
                audio = np.sin(time * 0.19 + phase) + channels
                geometry_time = np.arange(64, dtype=np.float32)[:, None]
                geometry_channels = np.linspace(-0.3, 0.3, 81, dtype=np.float32)[None, :]
                geometry = np.cos(geometry_time * 0.13 + phase) + geometry_channels
                audio_path = root / "audio.npy"
                geometry_path = root / "geometry81.npy"
                np.save(audio_path, audio.astype(np.float32))
                np.save(geometry_path, geometry.astype(np.float32))
                rows.append({
                    "version": "lower_face_completion_dataset_v2",
                    "version_v5": "lower_face_mask_cache_v5_2",
                    "mask_cache_format_v5": "fixture",
                    "domain": domain,
                    "identity": f"{split}-{domain}-speaker-{identity_index}",
                    "clip_id": clip_id,
                    "split": split,
                    "frame_count": 64,
                    "fps": 25.0,
                    "root": str(root),
                    "lower_face_points": str(root / "points.npy"),
                    "geometry81": str(geometry_path),
                    "audio_features": str(audio_path),
                    "mask_cache_v5": str(root / "masks"),
                })
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    catalog_path = tmp_path / "catalog.json"
    return build_clip_catalog(CatalogBuildConfig(manifest=manifest, output=catalog_path))


def test_half_up_mapping_preserves_repeats_and_bankers_divergence() -> None:
    mapped = tuple(
        half_up_audio_token_to_video_frame(index, fps=25.0, feature_stride_seconds=0.02)
        for index in range(17)
    )

    assert mapped == (0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8)
    assert mapped[1] == 1
    assert round(0.5) == 0
    assert len(mapped) - len(set(mapped)) == 8


def test_cohort_is_split_safe_deterministic_and_model_seed_independent(authority_catalog) -> None:
    torch.manual_seed(1701)
    build = AuthorityCohortBuildV2(2, 1, 523)
    first = build_authority_cohort_v2(authority_catalog, build)
    torch.manual_seed(2701)
    second = build_authority_cohort_v2(authority_catalog, build)

    assert len(first.train_specs) == 4
    assert len(first.val_specs) == 2
    assert first.test_count == 0
    assert first.cohort_seed == 523
    assert first.cohort_sha256 == second.cohort_sha256
    assert first.sample_ids_sha256 == second.sample_ids_sha256
    assert tuple(spec.sample_id for spec in first.specs) == tuple(spec.sample_id for spec in second.specs)
    for spec in first.specs:
        assert spec.split in {"train", "val"}
        assert spec.cross_identity != spec.identity
        assert spec.cross_clip_id != spec.clip_id
        assert spec.matched.repeat_count > 0
        assert len(spec.matched.token_indices) == len(spec.matched.mapped_video_indices) == 17
        assert spec.order_audio_sha256 != spec.matched.audio_sha256
        assert spec.geometry_swap_sha256 != spec.matched.geometry_sha256


def test_dataset_materializes_exact_tensors_and_bound_hashes(authority_catalog) -> None:
    cohort = build_authority_cohort_v2(authority_catalog, AuthorityCohortBuildV2(1, 1, 523))
    dataset = AuthorityPairDatasetV2(authority_catalog, cohort.train_specs)

    sample = dataset[0]

    assert sample["matched_audio"].shape == (17, 768)
    assert sample["matched_geometry_sequence"].shape == (17, 80)
    assert sample["center_geometry81"].shape == (81,)
    assert sample["temporal_audio"].shape == sample["cross_audio"].shape == (17, 768)
    assert sample["order_audio"].shape == (17, 768)
    assert sample["geometry_swap_sequence"].shape == (17, 80)
    assert hashlib.sha256(sample["matched_audio"].numpy().tobytes()).hexdigest() == cohort.train_specs[0].matched.audio_sha256
    assert sample["sample_id"] == cohort.train_specs[0].sample_id


@pytest.mark.parametrize(
    "attack",
    (
        "cohort_sha", "version", "seed", "catalog", "preflight", "mapping",
        "sample_ids", "train_count", "test_count",
    ),
)
def test_audit_rejects_stale_cohort_bindings(
    authority_catalog, attack: CohortAttack
) -> None:
    cohort = build_authority_cohort_v2(
        authority_catalog, AuthorityCohortBuildV2(1, 1, 523)
    )
    match attack:
        case "cohort_sha":
            attacked = replace(cohort, cohort_sha256="0" * 64)
        case "version":
            attacked = replace(cohort, version="stale")
        case "seed":
            attacked = replace(cohort, cohort_seed=524)
        case "catalog":
            attacked = replace(cohort, catalog_sha256="0" * 64)
        case "preflight":
            attacked = replace(cohort, preflight_binding_sha256="0" * 64)
        case "mapping":
            attacked = replace(cohort, mapping_contract_sha256="0" * 64)
        case "sample_ids":
            attacked = replace(cohort, sample_ids_sha256="0" * 64)
        case "train_count":
            attacked = replace(cohort, train_specs=cohort.train_specs[:-1])
        case "test_count":
            attacked = replace(cohort, test_count=1)
        case unreachable:
            assert_never(unreachable)
    with pytest.raises(AuthorityDataV2Error):
        _AUDIT_MODULE._audit_dataset(attacked, authority_catalog, 0)


@pytest.mark.parametrize(
    "attack",
    (
        "test_split", "same_identity", "temporal_offset", "padding", "underflow",
        "overflow", "deduplicated", "order_alias", "geometry_swap_alias", "mapping_stale",
    ),
)
def test_pair_contract_rejects_mapping_and_negative_attacks(authority_catalog, attack: Attack) -> None:
    cohort = build_authority_cohort_v2(authority_catalog, AuthorityCohortBuildV2(1, 1, 523))
    spec = cohort.train_specs[0]
    attacked = spec
    match attack:
        case "test_split":
            attacked = replace(spec, split="test")
        case "same_identity":
            attacked = replace(spec, cross_identity=spec.identity)
        case "temporal_offset":
            attacked = replace(spec, temporal_offset=0)
        case "padding":
            attacked = replace(spec, matched=replace(spec.matched, padded=True))
        case "underflow":
            attacked = replace(spec, matched=replace(spec.matched, token_indices=(-1,) + spec.matched.token_indices[1:]))
        case "overflow":
            attacked = replace(spec, matched=replace(spec.matched, mapped_video_indices=spec.matched.mapped_video_indices[:-1] + (999,)))
        case "deduplicated":
            attacked = replace(spec, matched=replace(spec.matched, mapped_video_indices=tuple(sorted(set(spec.matched.mapped_video_indices)))))
        case "order_alias":
            attacked = replace(spec, order_audio_sha256=spec.matched.audio_sha256)
        case "geometry_swap_alias":
            attacked = replace(spec, geometry_swap_sha256=spec.matched.geometry_sha256)
        case "mapping_stale":
            attacked = replace(spec, mapping_contract_sha256="0" * 64)
        case unreachable:
            assert_never(unreachable)

    with pytest.raises(AuthorityDataV2Error):
        validate_authority_pair_spec_v2(attacked, catalog=authority_catalog)


def test_window_rejects_short_row_boundaries_nan_and_padding(authority_catalog) -> None:
    row = authority_catalog.clips[0]
    start = row.audio_authority_window_valid_frames.start
    stop = row.audio_authority_window_valid_frames.stop

    valid = build_mapped_window_v2(authority_catalog, row, start)

    assert valid.padded is False
    assert valid.repeat_count > 0
    with pytest.raises(AuthorityDataV2Error, match="capability"):
        build_mapped_window_v2(authority_catalog, row, start - 1)
    with pytest.raises(AuthorityDataV2Error, match="capability"):
        build_mapped_window_v2(authority_catalog, row, stop)

    audio_path = Path(row.caches.wav2vec_path)
    audio = np.load(audio_path)
    audio[valid.token_indices[0], 0] = np.nan
    np.save(audio_path, audio)
    with pytest.raises(AuthorityDataV2Error, match="nonfinite"):
        build_mapped_window_v2(authority_catalog, row, start)


def test_audit_cli_is_byte_stable_across_reload_and_worker_count(
    authority_catalog, tmp_path: Path
) -> None:
    reports: list[dict[str, str | int]] = []
    for workers in (0, 2):
        output = tmp_path / f"audit-{workers}.json"
        result = _run_audit(authority_catalog, output, workers)
        assert result.returncode == 0, result.stderr
        reports.append(json.loads(output.read_text(encoding="utf-8")))

    assert reports[0]["train_count"] == 4
    assert reports[0]["val_count"] == 2
    assert reports[0]["test_count"] == 0
    assert reports[0]["repeat_total"] > 0
    assert reports[0]["cohort_sha256"] == reports[1]["cohort_sha256"]
    assert reports[0]["sample_ids_sha256"] == reports[1]["sample_ids_sha256"]


def test_audit_cli_failure_publishes_no_partial_artifact(authority_catalog, tmp_path: Path) -> None:
    audio_path = Path(authority_catalog.clips[0].caches.wav2vec_path)
    audio = np.load(audio_path)
    audio[0, 0] = np.nan
    np.save(audio_path, audio)
    output = tmp_path / "rejected.json"

    result = _run_audit(authority_catalog, output)

    assert result.returncode != 0
    assert not output.exists()
    assert not output.with_name("rejected.cohort.jsonl").exists()
