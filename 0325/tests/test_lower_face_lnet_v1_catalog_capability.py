from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from lower_face_generator_v2.catalog_lnet_v1 import (
    CatalogBuildConfig,
    CatalogError,
    build_clip_catalog,
    load_clip_catalog,
)


def _row(identity: str, audio_path: Path, frame_count: int = 80) -> dict[str, str | int | float]:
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
        "frame_count": frame_count,
        "fps": 25.0,
        "root": root,
        "lower_face_points": f"{root}/points.npy",
        "geometry81": f"{root}/geometry.npy",
        "audio_features": str(audio_path),
        "mask_cache_v5": f"{root}/masks",
    }


@pytest.fixture()
def capability_catalog(tmp_path: Path) -> tuple[Path, Path]:
    rows = []
    for index in range(2):
        audio_path = tmp_path / f"audio_{index}.npy"
        np.save(audio_path, np.zeros((176, 768), dtype=np.float32), allow_pickle=False)
        rows.append(_row(f"speaker_{index}", audio_path))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    index = tmp_path / "index.json"
    build_clip_catalog(CatalogBuildConfig(manifest=manifest, output=index))
    return manifest, index


def test_catalog_derives_short_row_audio_capabilities_without_losing_visual_frames(tmp_path: Path) -> None:
    # Given
    rows = []
    for index in range(2):
        audio_path = tmp_path / f"short_audio_{index}.npy"
        np.save(audio_path, np.zeros((324, 768), dtype=np.float32), allow_pickle=False)
        rows.append(_row(f"speaker_{index}", audio_path, frame_count=163))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    # When
    first_output = tmp_path / "index.json"
    catalog = build_clip_catalog(CatalogBuildConfig(manifest=manifest, output=first_output))
    second_output = tmp_path / "index-repeat.json"
    repeated = build_clip_catalog(CatalogBuildConfig(manifest=manifest, output=second_output))

    # Then
    row = catalog.clips[0]
    assert row.valid_frames.model_dump(mode="json") == {"start": 0, "stop": 163}
    assert row.audio_center_valid_frames.model_dump(mode="json") == {"start": 0, "stop": 162}
    assert row.audio_authority_window_valid_frames.model_dump(mode="json") == {"start": 4, "stop": 158}
    assert [item.model_dump(mode="json") for item in row.audio_authority_sequence16_starts] == [
        {"start": 4, "stop": 143}
    ]
    assert row.audio_features.shape == (324, 768)
    assert row.audio_features.sha256 == hashlib.sha256(Path(row.caches.wav2vec_path).read_bytes()).hexdigest()
    assert repeated.catalog_sha256 == catalog.catalog_sha256
    assert second_output.read_bytes() == first_output.read_bytes()


@pytest.mark.parametrize("mutation", ("short", "wrong_width", "nonfinite"))
def test_catalog_builder_rejects_malformed_audio_without_partial_output(
    capability_catalog: tuple[Path, Path], tmp_path: Path, mutation: str
) -> None:
    # Given
    manifest, _ = capability_catalog
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    audio_path = Path(rows[0]["audio_features"])
    values = np.zeros((176, 768), dtype=np.float32)
    if mutation == "short":
        values = values[:8]
    elif mutation == "wrong_width":
        values = values[:, :767]
    else:
        values[0, 0] = np.nan
    np.save(audio_path, values, allow_pickle=False)
    output = tmp_path / f"rejected-{mutation}.json"

    # When / Then
    with pytest.raises(CatalogError, match="audio"):
        build_clip_catalog(CatalogBuildConfig(manifest=manifest, output=output))
    assert not output.exists()


@pytest.mark.parametrize(
    "mutation", ("formula", "range", "audio_hash", "audio_stat", "audio_path", "null_range", "manifest_path")
)
def test_catalog_loader_rejects_rehashed_capability_forgery(
    capability_catalog: tuple[Path, Path], mutation: str
) -> None:
    # Given
    manifest, index = capability_catalog
    payload = json.loads(index.read_text(encoding="utf-8"))
    if mutation == "formula":
        payload["audio_capability_formula"] = "manual_override"
    elif mutation == "range":
        payload["clips"][0]["audio_authority_window_valid_frames"]["stop"] += 1
    elif mutation == "audio_hash":
        payload["clips"][0]["audio_features"]["sha256"] = "0" * 64
    elif mutation == "audio_stat":
        payload["clips"][0]["audio_features"]["stat_sha256"] = "0" * 64
    elif mutation == "audio_path":
        payload["clips"][0]["caches"]["wav2vec_path"] = str(index.parent / "missing.npy")
    elif mutation == "null_range":
        payload["clips"][0]["audio_center_valid_frames"] = None
    else:
        payload["manifest_path"] = str(index.parent / "relocated-manifest.jsonl")
    body = {key: value for key, value in payload.items() if key != "catalog_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    payload["catalog_sha256"] = hashlib.sha256(canonical).hexdigest()
    index.write_text(json.dumps(payload), encoding="utf-8")

    # When / Then
    with pytest.raises(CatalogError, match="malformed|stale|capability|audio"):
        load_clip_catalog(manifest, index)
