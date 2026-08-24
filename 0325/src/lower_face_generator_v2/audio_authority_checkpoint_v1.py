from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Mapping

import torch
import torch.nn as nn

from .checkpoint_lnet_v1 import (
    SafeCheckpointError,
    file_sha256,
    load_safe_checkpoint,
    save_safe_checkpoint,
)
from .losses_lnet_v1 import AudioAuthorityScorerV1


SCHEMA_VERSION: Final = "lower_face_audio_authority_scorer_checkpoint_v1_safe"
REQUIRED_DOMAINS: Final = frozenset({"hdtf", "voxceleb2"})
MIN_WIN_RATE: Final = 0.70
MIN_MARGIN: Final = 0.05
PROVENANCE_FIELDS: Final = frozenset({
    "manifest_sha256", "catalog_sha256", "cohort_sha256", "config_sha256",
    "code_sha256", "dependency_sha256",
})
CheckpointPayload = dict[
    str,
    str | int | bool | dict[str, torch.Tensor] | dict[str, str]
    | list[dict[str, str | int | float]],
]


class AuthorityCheckpointError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class QualificationMetrics:
    domain: str
    pair_count: int
    win_count: int
    matched_mean: float
    temporal_mean: float
    cross_mean: float
    win_rate: float
    aggregate_margin: float


def _require_qualification(metrics: tuple[QualificationMetrics, ...]) -> None:
    domains = {metric.domain for metric in metrics}
    if domains != REQUIRED_DOMAINS or len(metrics) != len(REQUIRED_DOMAINS):
        raise AuthorityCheckpointError("qualification requires both production domains exactly once")
    for metric in metrics:
        values = (
            metric.matched_mean, metric.temporal_mean, metric.cross_mean,
            metric.win_rate, metric.aggregate_margin,
        )
        if metric.pair_count <= 0 or metric.win_count < 0 or not all(torch.isfinite(torch.tensor(values))):
            raise AuthorityCheckpointError(f"nonfinite or empty qualification metrics for {metric.domain}")
        if metric.win_rate < MIN_WIN_RATE:
            raise AuthorityCheckpointError(f"qualification win rate failed for {metric.domain}")
        if metric.aggregate_margin < MIN_MARGIN:
            raise AuthorityCheckpointError(f"qualification margin failed for {metric.domain}")


def _require_provenance(provenance: Mapping[str, str]) -> None:
    if set(provenance) != PROVENANCE_FIELDS:
        raise AuthorityCheckpointError("checkpoint provenance fields are incomplete")
    if any(len(value) != 64 or any(character not in "0123456789abcdef" for character in value)
           for value in provenance.values()):
        raise AuthorityCheckpointError("checkpoint provenance hashes must be lowercase SHA-256")


def save_qualified_authority_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    metrics: tuple[QualificationMetrics, ...],
    provenance: Mapping[str, str],
) -> Path:
    _require_qualification(metrics)
    _require_provenance(provenance)
    if getattr(model, "architecture_id", None) != AudioAuthorityScorerV1.architecture_id:
        raise AuthorityCheckpointError("wrong audio authority architecture")
    model_state = model.state_dict()
    embedding_dim = int(model_state["visual.6.weight"].shape[0])
    payload: CheckpointPayload = {
        "schema_version": SCHEMA_VERSION,
        "architecture_id": AudioAuthorityScorerV1.architecture_id,
        "embedding_dim": embedding_dim,
        "model": model_state,
        "qualified": True,
        "metrics": [asdict(metric) for metric in metrics],
        "provenance": dict(provenance),
    }
    destination = Path(path)
    return save_safe_checkpoint(
        destination, payload, architecture_id=AudioAuthorityScorerV1.architecture_id,
        stage_id="audio-authority-v1", source_manifest_sha256=provenance["manifest_sha256"],
        index_file_sha256=provenance["catalog_sha256"],
        model_config_sha256=provenance["config_sha256"],
    )


def load_qualified_authority_checkpoint(
    path: str | Path, *, expected_sha256: str
) -> CheckpointPayload:
    try:
        payload = load_safe_checkpoint(path, expected_sha256=expected_sha256)
    except SafeCheckpointError as error:
        raise AuthorityCheckpointError(str(error)) from error
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise AuthorityCheckpointError("wrong audio authority checkpoint schema")
    if payload.get("architecture_id") != AudioAuthorityScorerV1.architecture_id:
        raise AuthorityCheckpointError("wrong audio authority architecture")
    if payload.get("qualified") is not True or not isinstance(payload.get("model"), dict):
        raise AuthorityCheckpointError("checkpoint is not production-qualified")
    raw_metrics = payload.get("metrics")
    raw_provenance = payload.get("provenance")
    if not isinstance(raw_metrics, list) or not isinstance(raw_provenance, dict):
        raise AuthorityCheckpointError("checkpoint qualification payload is malformed")
    try:
        metrics = tuple(QualificationMetrics(**item) for item in raw_metrics)
        provenance = {str(key): str(value) for key, value in raw_provenance.items()}
    except (TypeError, KeyError) as error:
        raise AuthorityCheckpointError("checkpoint qualification payload is malformed") from error
    _require_qualification(metrics)
    _require_provenance(provenance)
    sidecar = Path(path).with_name(f"{Path(path).name}.json")
    try:
        identity = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuthorityCheckpointError("checkpoint SHA sidecar is missing or malformed") from error
    if identity.get("checkpoint_sha256") != file_sha256(path):
        raise AuthorityCheckpointError("checkpoint SHA sidecar is stale")
    bindings = {
        "architecture_id": AudioAuthorityScorerV1.architecture_id,
        "source_manifest_sha256": provenance["manifest_sha256"],
        "index_file_sha256": provenance["catalog_sha256"],
        "model_config_sha256": provenance["config_sha256"],
    }
    if any(identity.get(field) != value for field, value in bindings.items()):
        raise AuthorityCheckpointError("checkpoint SHA sidecar provenance binding is stale")
    return payload


__all__ = [
    "AuthorityCheckpointError", "QualificationMetrics", "load_qualified_authority_checkpoint",
    "save_qualified_authority_checkpoint",
]
