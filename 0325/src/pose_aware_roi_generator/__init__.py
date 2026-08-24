"""Pose-aware ROI generator package.

This package is intentionally independent from the older ROI generator code.
It implements a geometry-and-pose conditioned neural renderer:

    reference ROI + canonical geometry81 + pose6 -> RGB ROI
"""

from .model import PoseAwareRoiGenerator
from .model_v2 import PoseAwareRoiGeneratorV2
from .model_v5_dinet import GeometryConditionedDINetGenerator
from .model_v8_audio_film import AudioFiLMDINetGenerator
from .rasterizer import GeometryRasterizer

__all__ = [
    "PoseAwareRoiGenerator",
    "PoseAwareRoiGeneratorV2",
    "GeometryConditionedDINetGenerator",
    "AudioFiLMDINetGenerator",
    "GeometryRasterizer",
]
