from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from lnet_v1_preflight_fixtures import CorpusFixture, make_corpus
from lower_face_generator_v2.catalog_lnet_v1 import ClipCatalogRow
from lower_face_generator_v2.preflight_lnet_v1 import (
    ExpectedCounts,
    PreflightConfig,
    run_preflight,
)
from lower_face_generator_v2.preflight_io_lnet_v1 import atomic_write_model, canonical_sha256
from lower_face_generator_v2.preflight_models_lnet_v1 import Failure, RowEvidence
from lower_face_generator_v2 import preflight_lnet_v1 as preflight_module
from lower_face_generator_v2.preflight_validate_lnet_v1 import (
    ManifestRow,
    RowValidationError,
    _audio_hash,
)


@pytest.fixture()
def corpus(tmp_path: Path) -> CorpusFixture:
    return make_corpus(tmp_path)


def _config(corpus: CorpusFixture, output: Path) -> PreflightConfig:
    return PreflightConfig(
        manifest=corpus.manifest,
        catalog=corpus.catalog,
        output_dir=output,
        expected=ExpectedCounts(clips=3, frames=96, train=1, val=1, test=1),
    )


def test_complete_valid_multirow_preflight_is_production_ready(corpus: CorpusFixture, tmp_path: Path) -> None:
    # Given
    config = _config(corpus, tmp_path / "report")

    # When
    report = run_preflight(config)

    # Then
    payload = json.loads(report.report_path.read_text(encoding="utf-8"))
    assert report.production_ready is True
    assert payload["production_ready"] is True
    assert payload["counts"] == {"clips": 3, "frames": 96, "test": 1, "train": 1, "val": 1}
    assert len(payload["rows"]) == 3
    assert all(len(row["content_sha256"]) == 64 for row in payload["rows"])
    assert all(row["audio_shape"] == [64, 768] for row in payload["rows"])
    assert all(len(row["audio_sha256"]) == 64 for row in payload["rows"])
    assert payload["rows"][0]["audio_center_valid_frames"] == {"start": 0, "stop": 32}
    assert payload["rows"][0]["audio_authority_window_valid_frames"] == {"start": 4, "stop": 28}
    assert payload["rows"][0]["audio_authority_sequence16_starts"] == [{"start": 4, "stop": 13}]


@pytest.mark.parametrize("mutation", ("missing", "bad_hash", "nan"))
def test_preflight_fails_closed_for_missing_bad_hash_or_nan(
    corpus: CorpusFixture, tmp_path: Path, mutation: str
) -> None:
    # Given
    row = corpus.rows[0]
    if mutation == "missing":
        Path(str(row["lower_face_points"])).unlink()
    elif mutation == "bad_hash":
        payload = json.loads(corpus.catalog.read_text(encoding="utf-8"))
        payload["catalog_sha256"] = "0" * 64
        corpus.catalog.write_text(json.dumps(payload), encoding="utf-8")
    else:
        values = np.load(str(row["geometry81"]), allow_pickle=False)
        values[0, 0] = np.nan
        np.save(str(row["geometry81"]), values, allow_pickle=False)

    # When
    report = run_preflight(_config(corpus, tmp_path / "report"))

    # Then
    assert report.production_ready is False
    assert report.failures
    assert json.loads(report.report_path.read_text(encoding="utf-8"))["production_ready"] is False


def test_preflight_rejects_insufficient_audio_coverage(corpus: CorpusFixture, tmp_path: Path) -> None:
    # Given
    row = corpus.rows[0]
    np.save(str(row["audio_features"]), np.zeros((2, 768), dtype=np.float32), allow_pickle=False)

    # When
    report = run_preflight(_config(corpus, tmp_path / "report"))

    # Then
    assert report.production_ready is False
    assert any("audio" in failure.reason for failure in report.failures)


def test_audio_validation_records_partial_center_capability_without_feature_manufacture(
    corpus: CorpusFixture,
) -> None:
    # Given: the final consumer index is floor(((112 / 25) / .02) + .5) == 224.
    payload = dict(corpus.rows[0])
    payload.update(frame_count=113, fps=25.0)
    row = ManifestRow.model_validate(payload, strict=True)
    np.save(row.audio_features, np.zeros((225, 768), dtype=np.float32), allow_pickle=False)

    # When / Then: both real tensor lengths remain hashable; capability ranges carry coverage truth.
    assert len(_audio_hash(row, 0.02)) == 64
    np.save(row.audio_features, np.zeros((224, 768), dtype=np.float32), allow_pickle=False)
    assert len(_audio_hash(row, 0.02)) == 64


@pytest.mark.parametrize("mutation", ("tensor_shape", "image_shape", "mask_support"))
def test_preflight_rejects_malformed_shapes_and_support_masks(
    corpus: CorpusFixture, tmp_path: Path, mutation: str
) -> None:
    # Given
    row = corpus.rows[0]
    if mutation == "tensor_shape":
        np.save(str(row["lower_face_points"]), np.zeros((32, 92, 2), dtype=np.float32), allow_pickle=False)
    elif mutation == "image_shape":
        path = Path(str(row["root"])) / "crops" / f"{row['clip_id']}_f000011.jpg"
        assert cv2.imwrite(str(path), np.zeros((64, 64, 3), dtype=np.uint8))
    else:
        path = Path(str(row["mask_cache_v5"])) / "chunk_000000.npz"
        with np.load(path, allow_pickle=False) as payload:
            values = {name: payload[name] for name in payload.files}
        values["packed_masks"] = np.zeros_like(values["packed_masks"])
        np.savez_compressed(path, **values)

    # When
    report = run_preflight(_config(corpus, tmp_path / "report"))

    # Then
    assert report.production_ready is False
    expected_reason = {"tensor_shape": "points_shape", "image_shape": "image_shape", "mask_support": "mask_support"}[mutation]
    assert any(expected_reason in failure.reason for failure in report.failures)


def test_preflight_rejects_identity_leakage(corpus: CorpusFixture, tmp_path: Path) -> None:
    # Given
    rows = [json.loads(line) for line in corpus.manifest.read_text(encoding="utf-8").splitlines()]
    rows[1]["identity"] = rows[0]["identity"]
    corpus.manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    # When
    report = run_preflight(_config(corpus, tmp_path / "report"))

    # Then
    assert report.production_ready is False
    assert any("identity" in failure.reason for failure in report.failures)


def test_preflight_rejects_low_disk_before_mel_work(
    corpus: CorpusFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    monkeypatch.setattr("lower_face_generator_v2.preflight_lnet_v1.available_bytes", lambda _: 1)
    config = _config(corpus, tmp_path / "report").with_mels(cache_dir=tmp_path / "mels")

    # When
    report = run_preflight(config)

    # Then
    assert report.production_ready is False
    assert any("disk_capacity" in failure.reason for failure in report.failures)
    assert not list((tmp_path / "mels").rglob("*.npy"))


def test_interrupted_preflight_resume_reuses_verified_rows(
    corpus: CorpusFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    config = _config(corpus, tmp_path / "report")
    complete = run_preflight(config)
    partial = complete.document.model_copy(update={
        "production_ready": False,
        "rows": complete.document.rows[:1],
        "failures": (Failure(clip_id=None, reason="interrupted"),),
        "artifact_sha256": "0" * 64,
    })
    atomic_write_model(
        complete.report_path,
        partial.model_copy(update={"artifact_sha256": canonical_sha256(partial)}),
    )
    called: list[str] = []
    original = preflight_module.validate_row

    def tracked(catalog: ClipCatalogRow, row: ManifestRow, stride: float) -> RowEvidence:
        called.append(catalog.clip_id)
        return original(catalog, row, stride)

    monkeypatch.setattr(preflight_module, "validate_row", tracked)

    # When
    resumed = run_preflight(replace(config, resume=True))

    # Then
    assert resumed.production_ready is True
    assert called == [row["clip_id"] for row in corpus.rows[1:]]


def test_resume_revalidates_only_stale_row(
    corpus: CorpusFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    config = _config(corpus, tmp_path / "report")
    run_preflight(config)
    stale = corpus.rows[1]
    np.save(stale["geometry81"], np.ones((32, 81), dtype=np.float32), allow_pickle=False)
    called: list[str] = []
    original = preflight_module.validate_row

    def tracked(catalog: ClipCatalogRow, row: ManifestRow, stride: float) -> RowEvidence:
        called.append(catalog.clip_id)
        return original(catalog, row, stride)

    monkeypatch.setattr(preflight_module, "validate_row", tracked)

    # When
    resumed = run_preflight(replace(config, resume=True))

    # Then
    assert resumed.production_ready is True
    assert called == [stale["clip_id"]]
