from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from lower_face_generator_v2.audio_capability_lnet_v1 import AUDIO_CAPABILITY_VERSION
from lower_face_generator_v2.catalog_lnet_v1 import CatalogBuildConfig, build_clip_catalog
from lower_face_generator_v2.dataset_lnet_v1 import LowerFaceLNetV1Dataset
from lower_face_generator_v2.index_lnet_v1 import LNetV1IndexError
from lower_face_generator_v2.sampler_lnet_v1 import (
    BalancedCatalogSampler,
    SamplerConfig,
    SamplerState,
    StageId,
)


def _manifest_row(identity: str, audio_path: Path) -> dict[str, str | int | float]:
    clip_id = f"{identity}_0"
    root = f"C:/fixture/train/{identity}/{clip_id}"
    return {
        "version": "lower_face_completion_dataset_v2",
        "version_v5": "lower_face_mask_cache_v5_2",
        "mask_cache_format_v5": "lower_face_mask_cache_v5_chunked_bitpack",
        "domain": "hdtf",
        "identity": identity,
        "clip_id": clip_id,
        "split": "train",
        "frame_count": 163,
        "fps": 25.0,
        "root": root,
        "lower_face_points": f"{root}/points.npy",
        "geometry81": f"{root}/geometry.npy",
        "audio_features": str(audio_path),
        "mask_cache_v5": f"{root}/masks",
    }


@pytest.fixture()
def short_catalog(tmp_path: Path):
    rows = []
    for index in range(2):
        audio_path = tmp_path / f"audio-{index}.npy"
        np.save(audio_path, np.zeros((324, 768), dtype=np.float32), allow_pickle=False)
        rows.append(_manifest_row(f"speaker-{index}", audio_path))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return build_clip_catalog(CatalogBuildConfig(manifest=manifest, output=tmp_path / "v4.json"))


@pytest.mark.parametrize("stage", ("M0", "M1", "M2"))
def test_early_stages_cover_all_visual_frames_and_mark_audio_capability(
    short_catalog, stage: StageId
) -> None:
    # Given
    sampler = BalancedCatalogSampler(
        short_catalog,
        SamplerConfig(split="train", seed=523, stage=stage, epoch=0, sample_count=80_000),
    )

    # When
    tokens = [sampler.token_at(offset) for offset in range(len(sampler))]

    # Then
    assert {token.driver_frame for token in tokens} == set(range(163))
    assert all(token.audio_supervision_valid == (False,) for token in tokens)


def test_m3_uses_exact_authority_driver_capability(short_catalog) -> None:
    # Given
    sampler = BalancedCatalogSampler(
        short_catalog,
        SamplerConfig(split="train", seed=523, stage="M3", epoch=0, sample_count=80_000),
    )

    # When
    tokens = [sampler.token_at(offset) for offset in range(len(sampler))]

    # Then
    assert {token.driver_frame for token in tokens} == set(range(4, 158))
    assert all(token.audio_supervision_valid == (True,) for token in tokens)


@pytest.mark.parametrize("stage", ("M4", "M5"))
def test_temporal_stages_use_exact_authority_sequence_capability(
    short_catalog, stage: StageId
) -> None:
    # Given
    sampler = BalancedCatalogSampler(
        short_catalog,
        SamplerConfig(split="train", seed=523, stage=stage, epoch=0, sample_count=80_000),
    )

    # When
    tokens = [sampler.token_at(offset) for offset in range(len(sampler))]

    # Then
    assert {token.sequence_start for token in tokens} == set(range(4, 143))
    assert all(token.audio_supervision_valid == (True,) * 16 for token in tokens)


@pytest.mark.parametrize(
    ("stage", "driver", "sequence_start"),
    (
        ("M3", 3, None),
        ("M3", 158, None),
        ("M3", 162, None),
        ("M4", 3, 3),
        ("M4", 143, 143),
        ("M4", 147, 147),
        ("M5", 3, 3),
        ("M5", 143, 143),
        ("M5", 147, 147),
    ),
)
def test_dataset_rejects_forbidden_stage_token_before_audio_load(
    short_catalog, stage: StageId, driver: int, sequence_start: int | None, monkeypatch
) -> None:
    # Given
    sampler = BalancedCatalogSampler(
        short_catalog,
        SamplerConfig(split="train", seed=523, stage=stage, epoch=0, sample_count=1),
    )
    token = sampler.token_at(0)
    token = replace(
        token,
        driver_frame=driver,
        source_frame=driver,
        sequence_start=sequence_start,
    )
    audio_loads = 0

    def forbidden_audio_load(self, row):
        nonlocal audio_loads
        audio_loads += 1
        raise AssertionError("Wav2Vec must not load for a forbidden stage token")

    monkeypatch.setattr(LowerFaceLNetV1Dataset, "_audio", forbidden_audio_load)
    dataset = object.__new__(LowerFaceLNetV1Dataset)

    # When / Then
    with pytest.raises(LNetV1IndexError, match="stage audio capability"):
        dataset.audio_windows_for_token(short_catalog, token)
    assert audio_loads == 0


def test_sampler_ids_and_resume_state_bind_v4_capability(short_catalog) -> None:
    # Given
    sampler = BalancedCatalogSampler(
        short_catalog,
        SamplerConfig(split="train", seed=523, stage="M3", epoch=2, sample_count=64),
    )

    # When
    direct = [sampler.token_at(offset).sample_id for offset in range(len(sampler))]
    partitioned = [
        (offset, sampler.token_at(offset).sample_id)
        for worker in range(2)
        for offset in range(worker, len(sampler), 2)
    ]
    state = sampler.state(17)
    binding = sampler.restore_binding(17)
    uninterrupted = [sampler.token_at(offset).sample_id for offset in range(17, len(sampler))]
    restored_cursor = sampler.require_compatible_state(state, binding)
    restarted = [
        sampler.token_at(offset).sample_id for offset in range(restored_cursor, len(sampler))
    ]

    # Then
    assert direct == [sample_id for _, sample_id in sorted(partitioned)]
    assert restored_cursor == 17
    assert restarted == uninterrupted
    assert state.catalog_version == "lower_face_lnet_v1_index_v4"
    assert state.audio_capability_version == AUDIO_CAPABILITY_VERSION
    assert all(token.catalog_sha256 == short_catalog.catalog_sha256 for token in (
        sampler.token_at(0),
        sampler.token_at(63),
    ))
    assert all(token.audio_capability_version == AUDIO_CAPABILITY_VERSION for token in (
        sampler.token_at(0),
        sampler.token_at(63),
    ))
    with pytest.raises(ValidationError):
        SamplerState.model_validate(
            {
                **state.model_dump(mode="json"),
                "schema_version": "lower_face_lnet_v1_sampler_state_v1",
            },
            strict=True,
        )


def test_dataset_accepts_bound_token_and_rejects_stale_identity(short_catalog) -> None:
    # Given
    sampler = BalancedCatalogSampler(
        short_catalog,
        SamplerConfig(split="train", seed=523, stage="M3", epoch=0, sample_count=1),
    )
    token = sampler.token_at(0)
    dataset = object.__new__(LowerFaceLNetV1Dataset)

    # When / Then
    assert dataset.require_stage_token(short_catalog, token) is None
    with pytest.raises(LNetV1IndexError, match="provenance"):
        dataset.require_stage_token(
            short_catalog,
            replace(token, catalog_sha256="0" * 64),
        )


@pytest.mark.parametrize(("stage", "expected_frames"), (("M3", 1), ("M4", 16)))
def test_dataset_token_entry_constructs_only_fully_valid_audio_windows(
    short_catalog, stage: StageId, expected_frames: int, monkeypatch
) -> None:
    sampler = BalancedCatalogSampler(
        short_catalog,
        SamplerConfig(split="train", seed=523, stage=stage, epoch=0, sample_count=1),
    )
    token = sampler.token_at(0)
    dataset = object.__new__(LowerFaceLNetV1Dataset)
    dataset.clip_indices = {token.clip_id: 0}
    dataset.rows = [{"clip_id": token.clip_id, "fps": 25.0}]
    dataset.feature_stride_seconds = 0.02
    monkeypatch.setattr(
        LowerFaceLNetV1Dataset,
        "_audio",
        lambda self, row: np.zeros((324, 768), dtype=np.float32),
    )

    windows = dataset.audio_windows_for_token(short_catalog, token)

    assert windows.shape == (expected_frames, 17, 768)


def test_dataset_visual_only_token_never_loads_audio(short_catalog, monkeypatch) -> None:
    sampler = BalancedCatalogSampler(
        short_catalog,
        SamplerConfig(split="train", seed=523, stage="M2", epoch=0, sample_count=1),
    )
    token = sampler.token_at(0)
    audio_loads = 0

    def forbidden_audio_load(self, row):
        nonlocal audio_loads
        audio_loads += 1
        raise AssertionError("visual-only token must not load Wav2Vec")

    monkeypatch.setattr(LowerFaceLNetV1Dataset, "_audio", forbidden_audio_load)
    dataset = object.__new__(LowerFaceLNetV1Dataset)

    with pytest.raises(LNetV1IndexError, match="visual-only"):
        dataset.audio_windows_for_token(short_catalog, token)
    assert audio_loads == 0
