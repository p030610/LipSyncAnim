from __future__ import annotations

import math
from typing import TypedDict

import numpy as np


class CrossDriveQAContractError(ValueError):
    pass


class OffsetScore(TypedDict):
    offset_frames: int
    score: float


class CrossDriveQA(TypedDict):
    metric_family: str
    geometry_causal_margin_proxy: float
    audio_causal_margin: None
    audio_causal_margin_unavailable: str
    landmark_motion_px_per_frame: float
    generated_mouth_motion_l1: float
    stable_syncnet_offset_curve_proxy: list[OffsetScore]
    sync_label: str


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or float(left.std()) < 1e-12 or float(right.std()) < 1e-12:
        return 0.0
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else 0.0


def cross_drive_qa(
    completed: np.ndarray,
    target_points_px: np.ndarray,
    mouth_support: np.ndarray,
) -> CrossDriveQA:
    generated = np.asarray(completed, dtype=np.float64)
    points = np.asarray(target_points_px, dtype=np.float64)
    support = np.asarray(mouth_support, dtype=np.float64)
    if generated.ndim != 4 or generated.shape[1] != 3:
        raise CrossDriveQAContractError("completed cross-drive surface must be [F,3,H,W]")
    if points.ndim != 3 or points.shape[0] != generated.shape[0] or points.shape[2] != 2:
        raise CrossDriveQAContractError("cross-drive landmarks must be [F,P,2]")
    if support.shape != (generated.shape[0], 1, generated.shape[2], generated.shape[3]):
        raise CrossDriveQAContractError("cross-drive mouth support shape is malformed")
    if not np.isfinite(generated).all() or not np.isfinite(points).all() or not np.isfinite(support).all():
        raise CrossDriveQAContractError("cross-drive QA arrays must be finite")
    if len(generated) < 2:
        visual = np.zeros(1, dtype=np.float64)
        geometry = np.zeros(1, dtype=np.float64)
    else:
        pair_support = np.minimum(support[1:], support[:-1])
        visual_delta = np.abs(np.diff(generated, axis=0)) * pair_support
        visual = visual_delta.sum((1, 2, 3)) / np.maximum(pair_support.sum((1, 2, 3)) * 3, 1)
        geometry = np.linalg.norm(np.diff(points, axis=0), axis=2).mean(1)
    curve: list[OffsetScore] = []
    for offset in range(-3, 4):
        if offset < 0:
            left, right = visual[-offset:], geometry[: len(geometry) + offset]
        elif offset > 0:
            left, right = visual[: len(visual) - offset], geometry[offset:]
        else:
            left, right = visual, geometry
        curve.append({"offset_frames": offset, "score": _correlation(left, right)})
    zero_score = next(item["score"] for item in curve if item["offset_frames"] == 0)
    shifted = max((item["score"] for item in curve if item["offset_frames"] != 0), default=0.0)
    return {
        "metric_family": "cross_drive_causal_temporal_proxies_no_pixel_reference_metrics",
        "geometry_causal_margin_proxy": zero_score - shifted,
        "audio_causal_margin": None,
        "audio_causal_margin_unavailable": "counterfactual audio pass was not captured",
        "landmark_motion_px_per_frame": float(geometry.mean()),
        "generated_mouth_motion_l1": float(visual.mean()),
        "stable_syncnet_offset_curve_proxy": curve,
        "sync_label": "visual_geometry_activity_proxy_not_phoneme_accuracy",
    }
