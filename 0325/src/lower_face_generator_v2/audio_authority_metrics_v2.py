from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final


REQUIRED_DOMAINS_V2: Final = frozenset({"hdtf", "voxceleb2"})
MIN_WIN_RATE_V2: Final = 0.70
MIN_MARGIN_V2: Final = 0.05


@dataclass(frozen=True, slots=True)
class QualificationErrorV2(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class DomainMetricsV2:
    domain: str
    pair_count: int
    win_count: int
    matched_mean: float
    temporal_mean: float
    cross_mean: float
    order_mean: float
    swap_mean: float
    win_rate: float
    aggregate_margin: float


def require_qualified_metrics(
    metrics: tuple[DomainMetricsV2, ...], *, controlled_test_component: bool = False
) -> None:
    if controlled_test_component:
        raise QualificationErrorV2(reason="controlled QA metrics cannot qualify production")
    if len(metrics) != 2 or {metric.domain for metric in metrics} != REQUIRED_DOMAINS_V2:
        raise QualificationErrorV2(reason="qualification requires both production domains exactly once")
    for metric in metrics:
        values = (
            metric.matched_mean,
            metric.temporal_mean,
            metric.cross_mean,
            metric.order_mean,
            metric.swap_mean,
            metric.win_rate,
            metric.aggregate_margin,
        )
        if metric.pair_count <= 0 or not 0 <= metric.win_count <= metric.pair_count:
            raise QualificationErrorV2(reason=f"empty or invalid metrics for {metric.domain}")
        if not all(math.isfinite(value) for value in values):
            raise QualificationErrorV2(reason=f"nonfinite metrics for {metric.domain}")
        if metric.win_rate < MIN_WIN_RATE_V2:
            raise QualificationErrorV2(reason=f"win-rate gate failed for {metric.domain}")
        if metric.aggregate_margin < MIN_MARGIN_V2:
            raise QualificationErrorV2(reason=f"margin gate failed for {metric.domain}")


def qualification_passes(metrics: tuple[DomainMetricsV2, ...]) -> bool:
    try:
        require_qualified_metrics(metrics)
    except QualificationErrorV2:
        return False
    return True


def qualification_rank(metrics: tuple[DomainMetricsV2, ...]) -> tuple[float, float]:
    require_qualified_metrics(metrics)
    return (
        min(metric.win_rate for metric in metrics),
        min(metric.aggregate_margin for metric in metrics),
    )


__all__ = [
    "DomainMetricsV2",
    "MIN_MARGIN_V2",
    "MIN_WIN_RATE_V2",
    "QualificationErrorV2",
    "qualification_passes",
    "qualification_rank",
    "require_qualified_metrics",
]
