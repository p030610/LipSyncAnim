from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from lnet_v1_preflight_fixtures import CorpusFixture, make_corpus
from lower_face_generator_v2 import preflight_lnet_v1 as preflight_module
from lower_face_generator_v2.catalog_lnet_v1 import ClipCatalogRow
from lower_face_generator_v2.preflight_io_lnet_v1 import atomic_write_model, canonical_sha256
from lower_face_generator_v2.preflight_lnet_v1 import ExpectedCounts, PreflightConfig, run_preflight
from lower_face_generator_v2.preflight_models_lnet_v1 import ReportDocument, RowEvidence
from lower_face_generator_v2.preflight_validate_lnet_v1 import ManifestRow, RowValidationError


@pytest.fixture()
def corpus(tmp_path: Path) -> CorpusFixture:
    return make_corpus(tmp_path)


def _config(corpus: CorpusFixture, tmp_path: Path) -> PreflightConfig:
    return PreflightConfig(
        manifest=corpus.manifest,
        catalog=corpus.catalog,
        output_dir=tmp_path / "report",
        expected=ExpectedCounts(clips=3, frames=96, train=1, val=1, test=1),
        prepare_mels=True,
        mel_cache_dir=tmp_path / "mels",
        minimum_free_bytes=0,
        resume=True,
    )


def _rehash(document: ReportDocument) -> ReportDocument:
    unbound = document.model_copy(update={"artifact_sha256": "0" * 64})
    return unbound.model_copy(update={"artifact_sha256": canonical_sha256(unbound)})


def _write_row_stat(
    report_path: Path, *, stat_sha256: str | None, omit_field: bool = False
) -> None:
    document = ReportDocument.model_validate_json(report_path.read_text(encoding="utf-8"), strict=True)
    changed_row = document.rows[0].model_copy(update={"stat_sha256": stat_sha256})
    changed = _rehash(document.model_copy(update={"rows": (changed_row, *document.rows[1:])}))
    if not omit_field:
        atomic_write_model(report_path, changed)
        return
    payload = changed.model_dump(mode="json")
    del payload["rows"][0]["stat_sha256"]
    report_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _remove_mel_payloads(cache_dir: Path) -> None:
    for path in cache_dir.rglob("*"):
        if path.is_file():
            path.unlink()


def _reject_revalidation(monkeypatch: pytest.MonkeyPatch, called: list[str]) -> None:
    def reject(catalog: ClipCatalogRow, row: ManifestRow, stride: float) -> RowEvidence:
        del row, stride
        called.append(catalog.clip_id)
        raise RowValidationError("forced_revalidation_failure")

    monkeypatch.setattr(preflight_module, "validate_row", reject)


def test_valid_bound_report_reuses_every_row_exactly(
    corpus: CorpusFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    config = _config(corpus, tmp_path)
    first = run_preflight(config)
    called: list[str] = []
    original = preflight_module.validate_row

    def tracked(catalog: ClipCatalogRow, row: ManifestRow, stride: float) -> RowEvidence:
        called.append(catalog.clip_id)
        return original(catalog, row, stride)

    monkeypatch.setattr(preflight_module, "validate_row", tracked)

    # When
    resumed = run_preflight(config)

    # Then
    assert first.production_ready is True
    assert resumed.production_ready is True
    assert called == []
    assert resumed.mels_reused == 3
    assert all(entry.reused for entry in resumed.mel_entries)


def test_report_location_is_not_a_qualification_binding(
    corpus: CorpusFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    config = _config(corpus, tmp_path)
    first = run_preflight(config)
    relocated_output = tmp_path / "relocated-report"
    relocated_output.mkdir()
    (relocated_output / "preflight_report.json").write_bytes(first.report_path.read_bytes())
    called: list[str] = []
    original = preflight_module.validate_row

    def tracked(catalog: ClipCatalogRow, row: ManifestRow, stride: float) -> RowEvidence:
        called.append(catalog.clip_id)
        return original(catalog, row, stride)

    monkeypatch.setattr(preflight_module, "validate_row", tracked)

    # When
    resumed = run_preflight(replace(config, output_dir=relocated_output))

    # Then
    assert resumed.production_ready is True
    assert called == []
    assert resumed.mels_reused == 3


@pytest.mark.parametrize(
    ("mutation", "expected_revalidated"),
    (
        ("null_stat", 3),
        ("missing_stat", 3),
        ("changed_stat", 1),
        ("config_expected", 3),
        ("config_prepare_mels", 3),
        ("config_mel_cache_path", 3),
        ("config_minimum_free", 3),
        ("code", 3),
        ("manifest_path", 0),
        ("catalog_path", 3),
    ),
)
def test_report_resume_fails_closed_for_independent_trust_drift(
    corpus: CorpusFixture,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    expected_revalidated: int,
) -> None:
    # Given
    config = _config(corpus, tmp_path)
    initial = run_preflight(config)
    assert initial.production_ready is True
    code_path = Path(preflight_module.__file__).with_name("preflight_validate_lnet_v1.py")
    original_code = code_path.read_bytes()
    if mutation == "null_stat":
        _write_row_stat(initial.report_path, stat_sha256=None)
    elif mutation == "missing_stat":
        _write_row_stat(initial.report_path, stat_sha256=None, omit_field=True)
    elif mutation == "changed_stat":
        _write_row_stat(initial.report_path, stat_sha256="0" * 64)
    elif mutation == "config_expected":
        config = replace(
            config, expected=ExpectedCounts(clips=4, frames=96, train=1, val=1, test=1)
        )
    elif mutation == "config_prepare_mels":
        config = replace(config, prepare_mels=False)
    elif mutation == "config_mel_cache_path":
        config = replace(config, mel_cache_dir=tmp_path / "relocated-mels")
    elif mutation == "config_minimum_free":
        config = replace(config, minimum_free_bytes=1)
    elif mutation == "code":
        code_path.write_bytes(original_code + b"\n")
    elif mutation == "manifest_path":
        relocated = tmp_path / "relocated-manifest.jsonl"
        relocated.write_bytes(corpus.manifest.read_bytes())
        config = replace(config, manifest=relocated)
    elif mutation == "catalog_path":
        relocated = tmp_path / "relocated-catalog.json"
        relocated.write_bytes(corpus.catalog.read_bytes())
        config = replace(config, catalog=relocated)
    _remove_mel_payloads(tmp_path / "mels")
    called: list[str] = []
    _reject_revalidation(monkeypatch, called)

    # When
    try:
        resumed = run_preflight(config)
    finally:
        if mutation == "code":
            code_path.write_bytes(original_code)

    # Then
    payload = json.loads(resumed.report_path.read_text(encoding="utf-8"))
    assert code_path.read_bytes() == original_code
    assert len(called) == expected_revalidated
    assert resumed.production_ready is False
    assert payload["production_ready"] is False
    if expected_revalidated:
        assert any(failure.reason == "forced_revalidation_failure" for failure in resumed.failures)
    else:
        assert any("source manifest path is stale" in failure.reason for failure in resumed.failures)
    assert not list(tmp_path.rglob("*_syncnet_mel.npy"))
