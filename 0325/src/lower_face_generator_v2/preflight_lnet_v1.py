from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from .audio_capability_lnet_v1 import (
    AUDIO_CAPABILITY_FORMULA,
    AUDIO_CAPABILITY_VERSION,
    capability_dependency_sha256,
    capability_implementation_sha256,
)
from .catalog_lnet_v1 import LNET_V1_CATALOG_VERSION, CatalogError, ClipCatalog, ClipCatalogRow, load_clip_catalog
from .mel_cache_lnet_v1 import MelCacheError, prepare_mel
from .preflight_binding_lnet_v1 import current_preflight_binding
from .preflight_io_lnet_v1 import atomic_write_model, canonical_sha256
from .preflight_models_lnet_v1 import (
    PREFLIGHT_VERSION, Counts, ExpectedCounts, Failure, PreflightConfig, PreflightReport,
    ReportDocument, RowEvidence, MelEntry, PreflightBinding,
)
from .preflight_validate_lnet_v1 import ManifestRow, RowValidationError, validate_row
from .preflight_validate_lnet_v1 import row_stat_sha256


def available_bytes(path: Path) -> int:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free


def _empty_document(config: PreflightConfig, binding: PreflightBinding) -> ReportDocument:
    zero = Counts(clips=0, frames=0, train=0, val=0, test=0)
    return ReportDocument(
        version=PREFLIGHT_VERSION, binding=binding, production_ready=False, catalog_sha256="0" * 64,
        catalog_version=LNET_V1_CATALOG_VERSION, manifest_sha256="0" * 64,
        audio_capability_version=AUDIO_CAPABILITY_VERSION,
        audio_capability_formula=AUDIO_CAPABILITY_FORMULA,
        audio_capability_implementation_sha256=capability_implementation_sha256(),
        audio_capability_dependency_sha256=capability_dependency_sha256(),
        counts=zero, expected=config.expected.as_model(), rows=(),
        failures=(Failure(clip_id=None, reason="preflight_in_progress"),), mel_entries=(),
        mels_reused=0, mels_rebuilt=0, artifact_sha256="0" * 64,
    )


def _parse_rows(path: Path) -> tuple[ManifestRow, ...]:
    try:
        return tuple(
            ManifestRow.model_validate_json(line, strict=True)
            for line in path.read_text(encoding="utf-8").splitlines() if line
        )
    except (OSError, UnicodeDecodeError, ValidationError) as error:
        raise RowValidationError(f"manifest_parse: {error}") from error


def _counts(catalog: ClipCatalog) -> Counts:
    split = Counter(row.split for row in catalog.clips)
    return Counts(
        clips=len(catalog.clips), frames=sum(row.frame_count for row in catalog.clips),
        train=split["train"], val=split["val"], test=split["test"],
    )


def _capacity_required(rows: tuple[ManifestRow, ...], minimum_free: int) -> int:
    mel_bytes = sum(
        int(row.frame_count / row.fps * 80.0 + 64) * 80 * 4 + 4096 for row in rows
    )
    return minimum_free + mel_bytes


def _resume_rows(
    encoded: str, catalog: ClipCatalog, counts: Counts, binding: PreflightBinding
) -> dict[str, RowEvidence]:
    try:
        previous = ReportDocument.model_validate_json(encoded, strict=True)
        unbound = previous.model_copy(update={"artifact_sha256": "0" * 64})
    except ValidationError:
        return {}
    if (
        previous.artifact_sha256 != canonical_sha256(unbound)
        or previous.binding != binding
        or previous.catalog_sha256 != catalog.catalog_sha256
        or previous.manifest_sha256 != catalog.source_manifest_sha256
        or previous.counts != counts
    ):
        return {}
    return {row.clip_id: row for row in previous.rows}


def _row_binding_matches(evidence: RowEvidence, row: ManifestRow, catalog: ClipCatalogRow) -> bool:
    return (
        evidence.clip_id == row.clip_id
        and evidence.split == row.split
        and evidence.domain == row.domain
        and evidence.identity == row.identity
        and evidence.frame_count == row.frame_count
        and evidence.audio_sha256 == catalog.audio_features.sha256
        and evidence.audio_shape == catalog.audio_features.shape
        and evidence.audio_stat_sha256 == catalog.audio_features.stat_sha256
        and evidence.audio_center_valid_frames == catalog.audio_center_valid_frames
        and evidence.audio_authority_window_valid_frames == catalog.audio_authority_window_valid_frames
        and evidence.audio_authority_sequence16_starts == catalog.audio_authority_sequence16_starts
    )


def run_preflight(config: PreflightConfig) -> PreflightReport:
    binding = current_preflight_binding(config)
    report_path = config.output_dir / "preflight_report.json"
    previous_text = (
        report_path.read_text(encoding="utf-8")
        if config.resume and report_path.is_file()
        else None
    )
    atomic_write_model(report_path, _empty_document(config, binding))
    failures: list[Failure] = []
    evidence: list[RowEvidence] = []
    mel_entries: list[MelEntry] = []
    try:
        manifest_rows = _parse_rows(config.manifest)
    except (RowValidationError, OSError) as error:
        failures.append(Failure(clip_id=None, reason=str(error)))
        empty = _empty_document(config, binding).model_copy(update={"failures": tuple(failures)})
        final = empty.model_copy(update={"artifact_sha256": canonical_sha256(empty)})
        atomic_write_model(report_path, final)
        return PreflightReport(document=final, report_path=report_path)
    identity_splits: dict[str, set[str]] = {}
    for row in manifest_rows:
        identity_splits.setdefault(row.identity, set()).add(row.split)
    if any(len(splits) != 1 for splits in identity_splits.values()):
        failures.append(Failure(clip_id=None, reason="identity_leakage"))
    try:
        catalog = load_clip_catalog(config.manifest, config.catalog)
    except (CatalogError, OSError) as error:
        failures.append(Failure(clip_id=None, reason=str(error)))
        empty = _empty_document(config, binding).model_copy(update={"failures": tuple(failures)})
        final = empty.model_copy(update={"artifact_sha256": canonical_sha256(empty)})
        atomic_write_model(report_path, final)
        return PreflightReport(document=final, report_path=report_path)
    counts = _counts(catalog)
    previous_rows = _resume_rows(previous_text, catalog, counts, binding) if previous_text else {}
    by_id = {row.clip_id: row for row in manifest_rows}
    if len(by_id) != len(manifest_rows):
        failures.append(Failure(clip_id=None, reason="duplicate_manifest_clip_id"))
    for row in catalog.clips:
        manifest_row = by_id.get(row.clip_id)
        if manifest_row is None:
            failures.append(Failure(clip_id=row.clip_id, reason="manifest_row_missing"))
            continue
        previous = previous_rows.get(row.clip_id)
        if previous is not None and _row_binding_matches(previous, manifest_row, row):
            try:
                current_stat = row_stat_sha256(manifest_row)
            except RowValidationError:
                current_stat = None
            if current_stat is not None and previous.stat_sha256 == current_stat:
                evidence.append(previous)
                continue
        try:
            evidence.append(validate_row(row, manifest_row, catalog.feature_stride_seconds))
        except RowValidationError as error:
            failures.append(Failure(clip_id=row.clip_id, reason=str(error)))
    if counts != config.expected.as_model():
        failures.append(Failure(clip_id=None, reason="production_counts_mismatch"))
    if config.prepare_mels and not failures:
        cache_dir = config.mel_cache_dir or config.output_dir / "syncnet_mels"
        required = _capacity_required(manifest_rows, config.minimum_free_bytes)
        if available_bytes(cache_dir) < required:
            failures.append(Failure(clip_id=None, reason=f"disk_capacity: required={required}"))
        else:
            for row in manifest_rows:
                try:
                    mel_entries.append(prepare_mel(row, cache_dir))
                except MelCacheError as error:
                    failures.append(Failure(clip_id=row.clip_id, reason=str(error)))
    reused = sum(entry.reused for entry in mel_entries)
    ready = not failures and counts == config.expected.as_model() and len(evidence) == counts.clips
    if config.prepare_mels:
        ready = ready and len(mel_entries) == counts.clips
    core = ReportDocument(
        version=PREFLIGHT_VERSION, binding=binding, production_ready=ready,
        catalog_sha256=catalog.catalog_sha256, catalog_version=catalog.version,
        manifest_sha256=catalog.source_manifest_sha256,
        audio_capability_version=catalog.audio_capability_version,
        audio_capability_formula=catalog.audio_capability_formula,
        audio_capability_implementation_sha256=catalog.audio_capability_implementation_sha256,
        audio_capability_dependency_sha256=catalog.audio_capability_dependency_sha256,
        counts=counts, expected=config.expected.as_model(), rows=tuple(evidence),
        failures=tuple(failures), mel_entries=tuple(mel_entries), mels_reused=reused,
        mels_rebuilt=len(mel_entries) - reused, artifact_sha256="0" * 64,
    )
    final = core.model_copy(update={"artifact_sha256": canonical_sha256(core)})
    atomic_write_model(report_path, final)
    return PreflightReport(document=final, report_path=report_path)


__all__ = ["ExpectedCounts", "PreflightConfig", "PreflightReport", "available_bytes", "run_preflight"]
