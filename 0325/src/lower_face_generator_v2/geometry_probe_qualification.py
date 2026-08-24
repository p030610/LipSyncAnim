from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final


REQUIRED_DOMAINS: Final = ("hdtf", "voxceleb2")
LANDMARK_GATE: Final = 0.30
TEETH_GATE: Final = 0.20


@dataclass(frozen=True, slots=True)
class GeometryDomainMetrics:
    domain: str
    samples: int
    mean_point_error_px: float
    mean_point_baseline_error_px: float
    teeth_mae: float
    mean_teeth_baseline_mae: float

    @property
    def landmark_improvement_fraction(self) -> float:
        baseline = self.mean_point_baseline_error_px
        return (baseline - self.mean_point_error_px) / baseline if baseline > 0.0 else float("-inf")

    @property
    def teeth_improvement_fraction(self) -> float:
        baseline = self.mean_teeth_baseline_mae
        return (baseline - self.teeth_mae) / baseline if baseline > 0.0 else float("-inf")

    def as_dict(self) -> dict[str, str | int | float | bool]:
        return {
            "domain": self.domain,
            "samples": self.samples,
            "mean_point_error_px": self.mean_point_error_px,
            "mean_point_baseline_error_px": self.mean_point_baseline_error_px,
            "landmark_improvement_fraction": self.landmark_improvement_fraction,
            "landmark_gate_pass": self.landmark_improvement_fraction >= LANDMARK_GATE,
            "teeth_mae": self.teeth_mae,
            "mean_teeth_baseline_mae": self.mean_teeth_baseline_mae,
            "teeth_improvement_fraction": self.teeth_improvement_fraction,
            "teeth_gate_pass": self.teeth_improvement_fraction >= TEETH_GATE,
        }


@dataclass(frozen=True, slots=True)
class GeometryQualification:
    qualified: bool
    domains: tuple[GeometryDomainMetrics, ...]
    failure_reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, bool | list[str] | list[dict[str, str | int | float | bool]]]:
        return {
            "qualified": self.qualified,
            "required_domains": list(REQUIRED_DOMAINS),
            "failure_reasons": list(self.failure_reasons),
            "domains": [metric.as_dict() for metric in self.domains],
        }


def qualify_geometry_probe(metrics: tuple[GeometryDomainMetrics, ...]) -> GeometryQualification:
    by_domain = {metric.domain: metric for metric in metrics}
    reasons: list[str] = []
    for domain in REQUIRED_DOMAINS:
        metric = by_domain.get(domain)
        if metric is None:
            reasons.append(f"missing required validation domain: {domain}")
            continue
        if metric.samples <= 0:
            reasons.append(f"empty validation domain: {domain}")
        values = (
            metric.mean_point_error_px,
            metric.mean_point_baseline_error_px,
            metric.teeth_mae,
            metric.mean_teeth_baseline_mae,
        )
        if not all(math.isfinite(value) for value in values):
            reasons.append(f"nonfinite validation metric: {domain}")
        if metric.landmark_improvement_fraction < LANDMARK_GATE:
            reasons.append(f"landmark baseline regression: {domain}")
        if metric.teeth_improvement_fraction < TEETH_GATE:
            reasons.append(f"teeth baseline regression: {domain}")
    unexpected = sorted(set(by_domain) - set(REQUIRED_DOMAINS))
    if unexpected:
        reasons.append(f"unexpected validation domains: {','.join(unexpected)}")
    ordered = tuple(by_domain[name] for name in REQUIRED_DOMAINS if name in by_domain)
    return GeometryQualification(qualified=not reasons, domains=ordered, failure_reasons=tuple(reasons))


__all__ = [
    "GeometryDomainMetrics",
    "GeometryQualification",
    "LANDMARK_GATE",
    "REQUIRED_DOMAINS",
    "TEETH_GATE",
    "qualify_geometry_probe",
]
