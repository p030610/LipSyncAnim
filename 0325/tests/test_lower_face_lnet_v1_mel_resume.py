from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from lnet_v1_preflight_fixtures import CorpusFixture, make_corpus
from lower_face_generator_v2.preflight_lnet_v1 import (
    ExpectedCounts,
    PreflightConfig,
    run_preflight,
)
from lower_face_generator_v2.syncnet_mel_lnet_v1 import file_sha256


@pytest.fixture()
def corpus(tmp_path: Path) -> CorpusFixture:
    return make_corpus(tmp_path)


def _config(corpus: CorpusFixture, tmp_path: Path) -> PreflightConfig:
    return PreflightConfig(
        manifest=corpus.manifest,
        catalog=corpus.catalog,
        output_dir=tmp_path / "report",
        expected=ExpectedCounts(clips=3, frames=96, train=1, val=1, test=1),
    ).with_mels(cache_dir=tmp_path / "mels")


def test_stale_cache_payload_or_hash_is_rebuilt(corpus: CorpusFixture, tmp_path: Path) -> None:
    # Given
    config = _config(corpus, tmp_path)
    first = run_preflight(config)
    mel_path = first.mel_entries[0].path
    stale = np.full((80, 52), np.nan, dtype=np.float32)
    np.save(mel_path, stale, allow_pickle=False)

    # When
    second = run_preflight(config)

    # Then
    assert second.production_ready is True
    assert second.mels_rebuilt == 1
    assert second.mels_reused == 2
    assert np.isfinite(np.load(mel_path, allow_pickle=False)).all()
    assert file_sha256(mel_path) == second.mel_entries[0].sha256


def test_preflight_rejects_insufficient_mel_coverage(corpus: CorpusFixture, tmp_path: Path) -> None:
    # Given
    audio_path = Path(str(corpus.rows[0]["syncnet_audio_path"]))
    with wave.open(str(audio_path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(np.zeros(1_600, dtype=np.int16).tobytes())

    # When
    report = run_preflight(_config(corpus, tmp_path))

    # Then
    assert report.production_ready is False
    assert any("mel_coverage" in failure.reason for failure in report.failures)


@pytest.mark.parametrize("interrupt_after", (1, 2))
def test_interrupted_run_resumes_without_rewriting_valid_entries(
    corpus: CorpusFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt_after: int
) -> None:
    # Given
    config = _config(corpus, tmp_path)
    calls = 0
    original = np.save

    def interrupted_save(file: str | Path, value: np.ndarray, *, allow_pickle: bool) -> None:
        nonlocal calls
        calls += 1
        if calls > interrupt_after:
            raise KeyboardInterrupt
        original(file, value, allow_pickle=allow_pickle)

    monkeypatch.setattr("lower_face_generator_v2.mel_cache_lnet_v1.np.save", interrupted_save)
    with pytest.raises(KeyboardInterrupt):
        run_preflight(config)
    existing = sorted((tmp_path / "mels").rglob("*.npy"))
    before = {path: (path.stat().st_mtime_ns, file_sha256(path)) for path in existing}
    monkeypatch.setattr("lower_face_generator_v2.mel_cache_lnet_v1.np.save", original)

    # When
    report = run_preflight(config)

    # Then
    assert report.production_ready is True
    assert len(before) == interrupt_after
    assert all((path.stat().st_mtime_ns, file_sha256(path)) == value for path, value in before.items())
    assert report.mels_reused == interrupt_after


def test_atomic_failure_never_leaves_a_ready_report(
    corpus: CorpusFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    config = _config(corpus, tmp_path)
    assert run_preflight(config).production_ready is True

    def interrupted_save(file: str | Path, value: np.ndarray, *, allow_pickle: bool) -> None:
        raise KeyboardInterrupt

    for path in (tmp_path / "mels").rglob("*.npy"):
        path.unlink()
    monkeypatch.setattr("lower_face_generator_v2.mel_cache_lnet_v1.np.save", interrupted_save)

    # When
    with pytest.raises(KeyboardInterrupt):
        run_preflight(config)

    # Then
    payload = json.loads((tmp_path / "report" / "preflight_report.json").read_text(encoding="utf-8"))
    assert payload["production_ready"] is False
    assert not list((tmp_path / "mels").rglob("*.tmp"))
