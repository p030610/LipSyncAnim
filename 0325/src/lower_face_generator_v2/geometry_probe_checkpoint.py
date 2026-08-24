from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import torch

from .checkpoint_lnet_v1 import SafeCheckpointError, file_sha256, load_safe_checkpoint, save_safe_checkpoint
from .geometry_probe import LowerFaceGeometryProbeV2
from .geometry_probe_qualification import GeometryDomainMetrics, qualify_geometry_probe


GEOMETRY_CHECKPOINT_SCHEMA: Final = "lower_face_geometry_probe_v2_checkpoint_v1_safe"


@dataclass(frozen=True, slots=True)
class GeometryProbeCheckpointError(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class SavedGeometryProbe:
    checkpoint: Path
    sidecar: Path
    checkpoint_sha256: str


def _metric_payload(metric: GeometryDomainMetrics) -> dict[str, str | int | float]:
    return {
        "domain": metric.domain,
        "samples": metric.samples,
        "mean_point_error_px": metric.mean_point_error_px,
        "mean_point_baseline_error_px": metric.mean_point_baseline_error_px,
        "teeth_mae": metric.teeth_mae,
        "mean_teeth_baseline_mae": metric.mean_teeth_baseline_mae,
    }


def _parse_metrics(payload: dict[str, object]) -> tuple[GeometryDomainMetrics, ...]:
    raw_metrics = payload.get("validation_metrics")
    if not isinstance(raw_metrics, list):
        raise GeometryProbeCheckpointError(reason="checkpoint validation metrics are missing")
    parsed: list[GeometryDomainMetrics] = []
    try:
        for raw in raw_metrics:
            if not isinstance(raw, dict):
                raise GeometryProbeCheckpointError(reason="checkpoint validation metric is malformed")
            parsed.append(GeometryDomainMetrics(
                domain=str(raw["domain"]), samples=int(raw["samples"]),
                mean_point_error_px=float(raw["mean_point_error_px"]),
                mean_point_baseline_error_px=float(raw["mean_point_baseline_error_px"]),
                teeth_mae=float(raw["teeth_mae"]),
                mean_teeth_baseline_mae=float(raw["mean_teeth_baseline_mae"]),
            ))
    except (KeyError, TypeError, ValueError) as error:
        raise GeometryProbeCheckpointError(reason="checkpoint validation metric is malformed") from error
    return tuple(parsed)


def save_geometry_probe_checkpoint(
    path: str | Path,
    *,
    model: LowerFaceGeometryProbeV2,
    epoch: int,
    metrics: tuple[GeometryDomainMetrics, ...],
    manifest_sha256: str,
    catalog_sha256: str,
    cohort_sha256: str,
    config_sha256: str,
    code_sha256: str,
) -> SavedGeometryProbe:
    qualification = qualify_geometry_probe(metrics)
    payload: dict[str, object] = {
        "schema_version": GEOMETRY_CHECKPOINT_SCHEMA,
        "architecture_id": LowerFaceGeometryProbeV2.architecture_version,
        "base_channels": model.base_channels,
        "epoch": epoch,
        "model": model.state_dict(),
        "qualified": qualification.qualified,
        "validation_metrics": [_metric_payload(metric) for metric in metrics],
        "source_manifest_sha256": manifest_sha256,
        "catalog_sha256": catalog_sha256,
        "cohort_sha256": cohort_sha256,
        "config_sha256": config_sha256,
        "code_sha256": code_sha256,
    }
    destination = Path(path)
    save_safe_checkpoint(
        destination, payload, architecture_id=LowerFaceGeometryProbeV2.architecture_version,
        stage_id="geometry_probe_v2", source_manifest_sha256=manifest_sha256,
        index_file_sha256=catalog_sha256, model_config_sha256=config_sha256,
    )
    return SavedGeometryProbe(
        checkpoint=destination,
        sidecar=destination.with_name(f"{destination.name}.json"),
        checkpoint_sha256=file_sha256(destination),
    )


def load_geometry_probe_checkpoint(
    path: str | Path,
    *,
    expected_sha256: str,
    expected_architecture_id: str,
    expected_manifest_sha256: str,
    expected_catalog_sha256: str,
    expected_cohort_sha256: str,
    expected_config_sha256: str,
    expected_code_sha256: str,
    require_qualified: bool = True,
) -> LowerFaceGeometryProbeV2:
    try:
        payload = load_safe_checkpoint(path, expected_sha256=expected_sha256)
    except SafeCheckpointError as error:
        raise GeometryProbeCheckpointError(reason=f"safe checkpoint rejected: {error}") from error
    if payload.get("schema_version") != GEOMETRY_CHECKPOINT_SCHEMA:
        raise GeometryProbeCheckpointError(reason="geometry checkpoint schema mismatch")
    if expected_architecture_id != LowerFaceGeometryProbeV2.architecture_version:
        raise GeometryProbeCheckpointError(reason="trusted geometry architecture is unsupported")
    if payload.get("architecture_id") != expected_architecture_id:
        raise GeometryProbeCheckpointError(reason="geometry checkpoint architecture mismatch")
    if payload.get("source_manifest_sha256") != expected_manifest_sha256:
        raise GeometryProbeCheckpointError(reason="geometry checkpoint manifest mismatch")
    if payload.get("catalog_sha256") != expected_catalog_sha256:
        raise GeometryProbeCheckpointError(reason="geometry checkpoint catalog mismatch")
    if payload.get("cohort_sha256") != expected_cohort_sha256:
        raise GeometryProbeCheckpointError(reason="geometry checkpoint cohort mismatch")
    if payload.get("config_sha256") != expected_config_sha256:
        raise GeometryProbeCheckpointError(reason="geometry checkpoint config mismatch")
    if payload.get("code_sha256") != expected_code_sha256:
        raise GeometryProbeCheckpointError(reason="geometry checkpoint code mismatch")
    qualification = qualify_geometry_probe(_parse_metrics(payload))
    if require_qualified and (payload.get("qualified") is not True or not qualification.qualified):
        raise GeometryProbeCheckpointError(reason="geometry checkpoint is not production-qualified")
    base_channels = payload.get("base_channels")
    state = payload.get("model")
    if type(base_channels) is not int or not isinstance(state, dict):
        raise GeometryProbeCheckpointError(reason="geometry checkpoint model state is malformed")
    model = LowerFaceGeometryProbeV2(base_channels)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise GeometryProbeCheckpointError(reason="geometry checkpoint model state is incompatible") from error
    return model.eval()


__all__ = [
    "GEOMETRY_CHECKPOINT_SCHEMA",
    "GeometryProbeCheckpointError",
    "SavedGeometryProbe",
    "load_geometry_probe_checkpoint",
    "save_geometry_probe_checkpoint",
]
