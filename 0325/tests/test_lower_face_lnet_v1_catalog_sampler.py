from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from lower_face_generator_v2.catalog_lnet_v1 import (
    CatalogBuildConfig,
    CatalogError,
    LNET_V1_CATALOG_VERSION,
    build_clip_catalog,
    load_clip_catalog,
)
from lower_face_generator_v2.sampler_lnet_v1 import (
    BalancedCatalogSampler,
    SamplerConfig,
    SamplerError,
    SamplerRestoreBinding,
    SamplerState,
    StageId,
)


def _row(domain: str, identity: str, clip: int, split: str = "train") -> dict[str, str | int | float]:
    clip_id = f"{identity}_{clip}"
    root = f"C:/fixture/{split}/{identity}/{clip_id}"
    return {
        "version": "lower_face_completion_dataset_v2",
        "version_v5": "lower_face_mask_cache_v5_2",
        "mask_cache_format_v5": "lower_face_mask_cache_v5_chunked_bitpack",
        "domain": domain,
        "identity": identity,
        "clip_id": clip_id,
        "split": split,
        "frame_count": 80,
        "fps": 25.0,
        "root": root,
        "lower_face_points": f"{root}/points.npy",
        "geometry81": f"{root}/geometry.npy",
        "audio_features": f"{root}/audio.npy",
        "mask_cache_v5": f"{root}/masks",
    }


@pytest.fixture()
def catalog_fixture(tmp_path: Path):
    rows = [
        _row(domain, f"{domain}_id{identity}", clip)
        for domain in ("hdtf", "voxceleb2")
        for identity in range(2)
        for clip in range(2)
    ]
    rows.extend([
        _row("hdtf", "hdtf_val", 0, "val"),
        _row("voxceleb2", "vox_val", 0, "val"),
        _row("hdtf", "hdtf_test", 0, "test"),
    ])
    for index, row in enumerate(rows):
        row["audio_features"] = str(tmp_path / f"audio_{index}.npy")
        np.save(row["audio_features"], np.zeros((176, 768), dtype=np.float32), allow_pickle=False)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    index = tmp_path / "index.json"
    catalog = build_clip_catalog(CatalogBuildConfig(manifest=manifest, output=index, reference_temporal_radius=3))
    return manifest, index, catalog


def test_catalog_has_one_immutable_row_per_clip(catalog_fixture) -> None:
    # Given
    manifest, index, catalog = catalog_fixture

    # When
    loaded = load_clip_catalog(manifest, index)

    # Then
    assert loaded == catalog
    assert loaded.version == LNET_V1_CATALOG_VERSION
    assert len(loaded.clips) == 11
    assert sum(row.frame_count for row in loaded.clips) == 880
    assert "records" not in json.loads(index.read_text(encoding="utf-8"))
    with pytest.raises(ValidationError):
        loaded.clips[0].model_copy(update={"frame_count": 1}).model_validate(
            loaded.clips[0].model_copy(update={"frame_count": 1}), strict=True
        )


def test_sampler_replays_identically_across_worker_partitions(catalog_fixture) -> None:
    # Given
    _, _, catalog = catalog_fixture
    sampler = BalancedCatalogSampler(
        catalog, SamplerConfig(split="train", seed=523, stage="M3", epoch=7, sample_count=256)
    )

    # When
    direct = [sampler.token_at(offset).sample_id for offset in range(len(sampler))]
    partitioned = [
        (offset, sampler.token_at(offset).sample_id)
        for worker in range(2)
        for offset in range(worker, len(sampler), 2)
    ]

    # Then
    assert direct == [sample_id for _, sample_id in sorted(partitioned)]


def test_sampler_is_hierarchically_balanced_and_covers_all_frame_tasks(catalog_fixture) -> None:
    # Given
    _, _, catalog = catalog_fixture
    sampler = BalancedCatalogSampler(
        catalog, SamplerConfig(split="train", seed=523, stage="M2", epoch=1, sample_count=4096)
    )

    # When
    tokens = [sampler.token_at(offset) for offset in range(len(sampler))]
    domains = Counter(token.domain for token in tokens)
    identities = Counter((token.domain, token.identity) for token in tokens)
    clips = Counter(token.clip_id for token in tokens)

    # Then
    assert abs(domains["hdtf"] - domains["voxceleb2"]) < 256
    assert max(identities.values()) - min(identities.values()) < 256
    assert max(clips.values()) - min(clips.values()) < 192
    assert {token.task for token in tokens} == {
        "reconstruction", "cross_articulation", "reference_counterfactual", "source_counterfactual"
    }


def test_temporal_stages_cover_interior_contiguous_windows(catalog_fixture) -> None:
    # Given
    _, _, catalog = catalog_fixture
    sampler = BalancedCatalogSampler(
        catalog, SamplerConfig(split="train", seed=99, stage="M4", epoch=3, sample_count=512)
    )

    # When
    tokens = [sampler.token_at(offset) for offset in range(len(sampler))]
    starts = {token.sequence_start for token in tokens}

    # Then
    assert {token.task for token in tokens} == {"sequence16"}
    assert any(start is not None and 8 < start < 56 for start in starts)
    assert all(token.source_frame == token.driver_frame == token.sequence_start for token in tokens)


def test_sampler_state_rejects_catalog_or_coordinate_drift(catalog_fixture) -> None:
    # Given
    _, _, catalog = catalog_fixture
    sampler = BalancedCatalogSampler(
        catalog, SamplerConfig(split="train", seed=523, stage="M1", epoch=2, sample_count=100)
    )
    state = sampler.state(37)
    binding = sampler.restore_binding(37)

    # When / Then
    assert sampler.require_compatible_state(state, binding) == 37
    changed = BalancedCatalogSampler(
        catalog, SamplerConfig(split="train", seed=524, stage="M1", epoch=2, sample_count=100)
    )
    with pytest.raises(SamplerError, match="stale"):
        changed.require_compatible_state(state, binding)
    stale_catalog = catalog.model_copy(update={"catalog_sha256": "0" * 64})
    stale = BalancedCatalogSampler(
        stale_catalog, SamplerConfig(split="train", seed=523, stage="M1", epoch=2, sample_count=100)
    )
    with pytest.raises(SamplerError, match="stale"):
        stale.require_compatible_state(state, binding)


def test_sampler_state_rejects_cursor_only_mutation(catalog_fixture) -> None:
    # Given
    _, _, catalog = catalog_fixture
    sampler = BalancedCatalogSampler(
        catalog, SamplerConfig(split="train", seed=523, stage="M1", epoch=2, sample_count=100)
    )
    state = sampler.state(17)
    binding = sampler.restore_binding(17)
    mutated = state.model_copy(update={"cursor": 18})

    # When / Then
    with pytest.raises(SamplerError, match="stale"):
        sampler.require_compatible_state(mutated, binding)


@pytest.mark.parametrize(("stage", "epoch"), (("M2", 2), ("M1", 3)))
def test_sampler_state_rejects_stage_or_epoch_drift(
    catalog_fixture, stage: StageId, epoch: int
) -> None:
    # Given
    _, _, catalog = catalog_fixture
    source = BalancedCatalogSampler(
        catalog, SamplerConfig(split="train", seed=523, stage="M1", epoch=2, sample_count=100)
    )
    changed = BalancedCatalogSampler(
        catalog, SamplerConfig(split="train", seed=523, stage=stage, epoch=epoch, sample_count=100)
    )
    state = source.state(17)
    binding = source.restore_binding(17)

    # When / Then
    with pytest.raises(SamplerError, match="stale"):
        changed.require_compatible_state(state, binding)


def test_sampler_restore_boundary_rejects_malformed_state_and_binding(catalog_fixture) -> None:
    # Given
    _, _, catalog = catalog_fixture
    sampler = BalancedCatalogSampler(
        catalog, SamplerConfig(split="train", seed=523, stage="M1", epoch=2, sample_count=100)
    )
    state_payload = sampler.state(17).model_dump(mode="json")
    binding_payload = sampler.restore_binding(17).model_dump(mode="json")
    state_payload["catalog_sha256"] = "bad"
    binding_payload["expected_cursor"] = -1

    # When / Then
    with pytest.raises(ValidationError):
        SamplerState.model_validate(state_payload, strict=True)
    with pytest.raises(ValidationError):
        SamplerRestoreBinding.model_validate(binding_payload, strict=True)


def test_train_and_val_selectors_never_yield_external_test_ids(catalog_fixture) -> None:
    # Given
    _, _, catalog = catalog_fixture
    test_ids = {row.clip_id for row in catalog.clips if row.split == "test"}

    # When
    sampled = {
        BalancedCatalogSampler(
            catalog, SamplerConfig(split=split, seed=1, stage="M0", epoch=0, sample_count=128)
        ).token_at(offset).clip_id
        for split in ("train", "val")
        for offset in range(128)
    }

    # Then
    assert sampled.isdisjoint(test_ids)


def test_catalog_builder_rejects_identity_leakage(tmp_path: Path) -> None:
    # Given
    rows = [_row("hdtf", "leaked", 0, "train"), _row("hdtf", "leaked", 1, "val")]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    # When / Then
    with pytest.raises(CatalogError, match="identity leakage"):
        build_clip_catalog(CatalogBuildConfig(manifest=manifest, output=tmp_path / "index.json"))

