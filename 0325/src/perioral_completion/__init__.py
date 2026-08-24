"""Geometry-conditioned direct perioral completion."""

from .masks import build_union_masks, composite_completed_rgb, composite_region_preserving_rgb, make_hole_context
from .model import PerioralCompletionNet, RegionPreservingPerioralNet, build_perioral_model

__all__ = [
    "PerioralCompletionNet",
    "RegionPreservingPerioralNet",
    "build_union_masks",
    "build_perioral_model",
    "composite_completed_rgb",
    "composite_region_preserving_rgb",
    "make_hole_context",
]
