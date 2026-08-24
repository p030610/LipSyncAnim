#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "pydantic",
#     "torch",
#     "typer",
# ]
# ///

# ─── How to run ───
# 1. Install uv (if not installed):
#      curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run directly (no venv, no pip install needed):
#      uv run audit_lower_face_audio_authority_mapping_v2.py --help
# 3. Or make executable and run:
#      chmod +x audit_lower_face_audio_authority_mapping_v2.py && ./audit_lower_face_audio_authority_mapping_v2.py --help
# ──────────────────

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Final

import torch
import typer
from torch.utils.data import DataLoader

from lower_face_generator_v2.audio_authority_data_v2 import (
    AuthorityCohortBuildV2,
    AuthorityCohortV2,
    AuthorityDataV2Error,
    AuthorityPairDatasetV2,
    build_authority_cohort_v2,
    validate_authority_cohort_v2,
)
from lower_face_generator_v2.catalog_lnet_v1 import ClipCatalog, load_clip_catalog


AUDIT_VERSION: Final = "lower_face_audio_authority_mapping_audit_v2"


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _audit_dataset(cohort: AuthorityCohortV2, catalog: ClipCatalog, workers: int) -> tuple[int, str]:
    validate_authority_cohort_v2(cohort, catalog=catalog)
    dataset = AuthorityPairDatasetV2(catalog, cohort.specs)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=workers)
    sample_ids: list[str] = []
    audited = 0
    for batch in loader:
        batch_size = len(batch["sample_id"])
        expected = {
            "matched_audio": (batch_size, 17, 768),
            "matched_geometry_sequence": (batch_size, 17, 80),
            "center_geometry81": (batch_size, 81),
            "temporal_audio": (batch_size, 17, 768),
            "cross_audio": (batch_size, 17, 768),
            "order_audio": (batch_size, 17, 768),
            "geometry_swap_sequence": (batch_size, 17, 80),
        }
        for name, shape in expected.items():
            tensor = batch[name]
            if not isinstance(tensor, torch.Tensor):
                raise AuthorityDataV2Error(reason=f"audit tensor type: {name}")
            if tuple(tensor.shape) != shape:
                raise AuthorityDataV2Error(reason=f"audit tensor shape: {name}: {tensor.shape}")
            if not torch.isfinite(tensor).all():
                raise AuthorityDataV2Error(reason=f"audit nonfinite tensor: {name}")
        sample_ids.extend(str(value) for value in batch["sample_id"])
        audited += batch_size
    digest = hashlib.sha256("\n".join(sample_ids).encode()).hexdigest()
    if audited != len(cohort.specs) or digest != cohort.sample_ids_sha256:
        raise AuthorityDataV2Error(reason="audit loader changed sample count, order, or identity hash")
    return audited, digest


def main(
    manifest: Path = typer.Option(..., exists=True, file_okay=True, dir_okay=False),
    catalog: Path = typer.Option(..., exists=True, file_okay=True, dir_okay=False),
    output: Path = typer.Option(..., file_okay=True, dir_okay=False),
    train_pairs_per_domain: int = typer.Option(4096, min=1),
    val_pairs_per_domain: int = typer.Option(256, min=1),
    cohort_seed: int = typer.Option(523, min=0),
    workers: int = typer.Option(0, min=0, max=2),
) -> None:
    loaded = load_clip_catalog(manifest, catalog)
    cohort = build_authority_cohort_v2(loaded, AuthorityCohortBuildV2(
        train_pairs_per_domain=train_pairs_per_domain,
        val_pairs_per_domain=val_pairs_per_domain,
        cohort_seed=cohort_seed,
    ))
    audited_count, loader_sample_sha = _audit_dataset(cohort, loaded, workers)
    offset_counts = Counter(str(spec.temporal_offset) for spec in cohort.specs)
    split_domain_counts = Counter(f"{spec.split}:{spec.domain}" for spec in cohort.specs)
    repeat_counts = Counter(spec.matched.repeat_count for spec in cohort.specs)
    boundaries: dict[str, list[int]] = defaultdict(list)
    for spec in cohort.specs:
        boundaries[f"{spec.split}:{spec.domain}"].append(spec.matched.frame_index)
    boundary_ranges = {
        key: {"minimum": min(values), "maximum": max(values)}
        for key, values in sorted(boundaries.items())
    }
    cohort_rows = (
        json.dumps(asdict(spec), sort_keys=True, separators=(",", ":"), allow_nan=False)
        for spec in cohort.specs
    )
    cohort_payload = ("\n".join(cohort_rows) + "\n").encode()
    cohort_path = output.with_name(f"{output.stem}.cohort.jsonl")
    cohort_file_sha = hashlib.sha256(cohort_payload).hexdigest()
    report = {
        "schema_version": AUDIT_VERSION,
        "status": "pass",
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "catalog_sha256": cohort.catalog_sha256,
        "preflight_binding_sha256": cohort.preflight_binding_sha256,
        "mapping_contract_sha256": cohort.mapping_contract_sha256,
        "cohort_seed": cohort.cohort_seed,
        "train_count": len(cohort.train_specs),
        "val_count": len(cohort.val_specs),
        "test_count": cohort.test_count,
        "audited_count": audited_count,
        "invalid_count": 0,
        "padded_count": 0,
        "nonfinite_count": 0,
        "cohort_sha256": cohort.cohort_sha256,
        "sample_ids_sha256": cohort.sample_ids_sha256,
        "loader_sample_ids_sha256": loader_sample_sha,
        "cohort_file_sha256": cohort_file_sha,
        "cohort_file": str(cohort_path),
        "tensor_shapes": {"audio": [17, 768], "geometry_sequence": [17, 80], "center_geometry": [81]},
        "split_domain_counts": dict(sorted(split_domain_counts.items())),
        "temporal_offset_counts": dict(sorted(offset_counts.items())),
        "repeat_count_distribution": {str(key): value for key, value in sorted(repeat_counts.items())},
        "repeat_total": sum(spec.matched.repeat_count for spec in cohort.specs),
        "boundary_distribution": boundary_ranges,
        "worker_count": workers,
    }
    report_payload = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    _atomic_write(cohort_path, cohort_payload)
    try:
        _atomic_write(output, report_payload)
    except OSError:
        cohort_path.unlink(missing_ok=True)
        raise
    typer.echo(report_payload.decode(), nl=False)


if __name__ == "__main__":
    typer.run(main)
