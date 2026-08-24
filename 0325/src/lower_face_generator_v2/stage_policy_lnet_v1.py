from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final

from typing_extensions import assert_never

import numpy as np

from .losses_lnet_v1 import StageId


@dataclass(frozen=True, slots=True)
class CandidateGateConfig:
    reconstruction_support_max: float = 0.08
    geometry_authority_margin_min: float = 0.05
    audio_authority_margin_min: float = 0.05
    audio_response_delta_min: float = 0.01
    reference_invariance_max: float = 1e-4
    reference_counterfactual_delta_min: float = 0.01
    syncnet_similarity_min: float = 0.0
    temporal_error_max: float = 0.08
    ownership_overlap_max: float = 0.0
    ownership_unassigned_max: float = 0.0
    nose_error_max: float = 0.0
    exterior_error_max: float = 0.0


MetricCheck = tuple[str, Callable[[float], bool], str]


def _stage_checks(stage_id: StageId, config: CandidateGateConfig) -> tuple[MetricCheck, ...]:
    base: Final = (
        ("reconstruction_support", lambda value: value <= config.reconstruction_support_max, "reconstruction support exceeds gate"),
        ("ownership_overlap", lambda value: value <= config.ownership_overlap_max, "ownership overlap exceeds gate"),
        ("ownership_unassigned", lambda value: value <= config.ownership_unassigned_max, "ownership unassigned exceeds gate"),
        ("nose_error", lambda value: value <= config.nose_error_max, "nose invariant exceeds gate"),
        ("exterior_error", lambda value: value <= config.exterior_error_max, "exterior invariant exceeds gate"),
    )
    geometry: Final = (
        ("geometry_authority_margin", lambda value: value >= config.geometry_authority_margin_min, "geometry authority margin below gate"),
        ("reference_invariance", lambda value: value <= config.reference_invariance_max, "reference invariance exceeds gate"),
        ("reference_counterfactual_delta", lambda value: value >= config.reference_counterfactual_delta_min, "reference counterfactual delta below gate"),
    )
    audio: Final = (
        ("audio_authority_margin", lambda value: value >= config.audio_authority_margin_min, "audio authority margin below gate"),
        ("audio_response_delta", lambda value: value >= config.audio_response_delta_min, "audio response delta below gate"),
    )
    temporal: Final = (
        ("syncnet_similarity", lambda value: value >= config.syncnet_similarity_min, "SyncNet similarity below gate"),
        ("temporal_error", lambda value: value <= config.temporal_error_max, "temporal error exceeds gate"),
    )
    match stage_id:
        case "M0" | "M1":
            return base
        case "M2":
            return base + geometry
        case "M3":
            return base + geometry + audio
        case "M4" | "M5":
            return base + geometry + audio + temporal
        case unreachable:
            assert_never(unreachable)


def candidate_eligibility(
    metrics: Mapping[str, float],
    config: CandidateGateConfig,
    *,
    stage_id: StageId = "M3",
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for name, predicate, failure in _stage_checks(stage_id, config):
        value = metrics.get(name)
        if value is None:
            reasons.append(f"missing {name}")
        elif not np.isfinite(value):
            reasons.append(f"non-finite {name}")
        elif not predicate(value):
            reasons.append(failure)
    return not reasons, reasons


__all__ = ["CandidateGateConfig", "candidate_eligibility"]
