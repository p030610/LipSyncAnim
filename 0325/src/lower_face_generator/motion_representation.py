from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import FLESH_INDICES, JAW_INDICES, LIP_INDICES, LOWER_FACE_INDICES


LOWER_FACE_LOOKUP = {landmark: index for index, landmark in enumerate(LOWER_FACE_INDICES)}
REGIONAL_LANDMARKS = tuple(index for index in LOWER_FACE_INDICES if index not in set(LIP_INDICES))
REGIONAL_LOCAL_INDICES = np.asarray(
    [LOWER_FACE_LOOKUP[index] for index in REGIONAL_LANDMARKS],
    dtype=np.int32,
)
JAW_REGIONAL_LOCAL_INDICES = np.asarray(
    [LOWER_FACE_LOOKUP[index] for index in JAW_INDICES if index not in set(LIP_INDICES)],
    dtype=np.int32,
)
FLESH_REGIONAL_LOCAL_INDICES = np.asarray(
    [LOWER_FACE_LOOKUP[index] for index in FLESH_INDICES if index not in set(LIP_INDICES)],
    dtype=np.int32,
)


def normalized_lip_opening(geometry81: np.ndarray) -> np.ndarray:
    geometry = np.asarray(geometry81, dtype=np.float32).reshape(-1, 81)
    points = geometry[:, :80].reshape(-1, 40, 2)
    width = np.ptp(points[..., 0], axis=1)
    height = np.ptp(points[..., 1], axis=1)
    return height / np.maximum(width, 1e-6)


def neutral_lower_face(
    geometry_xyz: np.ndarray,
    geometry81: np.ndarray,
    neutral_quantile: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(geometry_xyz, dtype=np.float32).reshape(
        -1, len(LOWER_FACE_INDICES), 3
    )
    opening = normalized_lip_opening(geometry81)
    if len(values) != len(opening):
        raise ValueError("Lower-face and lip geometry frame counts differ")
    threshold = float(np.quantile(opening, np.clip(neutral_quantile, 0.02, 0.5)))
    selected = opening <= threshold
    if int(selected.sum()) < 3:
        selected = np.ones(len(values), dtype=bool)
    neutral = np.median(values[selected], axis=0).astype(np.float32)
    return neutral, selected


def explicit_motion_state(
    geometry_xyz: np.ndarray,
    geometry81: np.ndarray,
    neutral_xyz: np.ndarray,
) -> dict[str, np.ndarray]:
    values = np.asarray(geometry_xyz, dtype=np.float32)
    neutral = np.asarray(neutral_xyz, dtype=np.float32)
    mouth_left = LOWER_FACE_LOOKUP[61]
    mouth_right = LOWER_FACE_LOOKUP[291]
    upper_inner = LOWER_FACE_LOOKUP[13]
    lower_inner = LOWER_FACE_LOOKUP[14]
    chin = LOWER_FACE_LOOKUP[152]
    anchor = 0.5 * (values[:, mouth_left] + values[:, mouth_right])
    neutral_anchor = 0.5 * (neutral[mouth_left] + neutral[mouth_right])
    jaw = values[:, chin]
    neutral_jaw = neutral[chin]
    jaw_opening = np.linalg.norm(
        values[:, upper_inner] - values[:, lower_inner], axis=1
    )
    neutral_opening = float(
        np.linalg.norm(neutral[upper_inner] - neutral[lower_inner])
    )
    return {
        "lip_geometry81": np.asarray(geometry81, dtype=np.float32),
        "articulation_anchor_delta3": (anchor - neutral_anchor).astype(np.float32),
        "chin_delta3": (jaw - neutral_jaw).astype(np.float32),
        "jaw_opening": jaw_opening.astype(np.float32),
        "jaw_opening_delta": (jaw_opening - neutral_opening).astype(np.float32),
        "teeth_score": np.asarray(geometry81, dtype=np.float32)[:, 80:81],
    }


@dataclass
class RegionalPCA:
    mean: np.ndarray
    components: np.ndarray
    explained_variance_ratio: np.ndarray

    def encode(self, regional_delta: np.ndarray) -> np.ndarray:
        values = np.asarray(regional_delta, dtype=np.float32).reshape(
            len(regional_delta), -1
        )
        return ((values - self.mean) @ self.components.T).astype(np.float32)

    def decode(self, coefficients: np.ndarray) -> np.ndarray:
        values = np.asarray(coefficients, dtype=np.float32)
        flat = values @ self.components + self.mean
        return flat.reshape(len(values), len(REGIONAL_LOCAL_INDICES), 3).astype(
            np.float32
        )


def fit_regional_pca(
    regional_deltas: np.ndarray,
    components: int = 32,
) -> RegionalPCA:
    values = np.asarray(regional_deltas, dtype=np.float32).reshape(
        len(regional_deltas), -1
    )
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = values - mean
    _, singular, right = np.linalg.svd(centered, full_matrices=False)
    count = int(np.clip(components, 1, right.shape[0]))
    variance = singular.astype(np.float64) ** 2
    ratio = variance[:count] / max(float(variance.sum()), 1e-12)
    return RegionalPCA(
        mean=mean,
        components=right[:count].astype(np.float32),
        explained_variance_ratio=ratio.astype(np.float32),
    )


@dataclass
class GeometryRidge:
    input_mean: np.ndarray
    input_scale: np.ndarray
    weights: np.ndarray

    def predict(self, geometry81: np.ndarray) -> np.ndarray:
        values = np.asarray(geometry81, dtype=np.float32)
        normalized = (values - self.input_mean) / self.input_scale
        design = np.concatenate(
            [normalized, np.ones((len(values), 1), dtype=np.float32)], axis=1
        )
        flat = design @ self.weights
        return flat.reshape(len(values), len(REGIONAL_LOCAL_INDICES), 3).astype(
            np.float32
        )


def fit_geometry_ridge(
    geometry81: np.ndarray,
    regional_deltas: np.ndarray,
    regularization: float = 1e-2,
) -> GeometryRidge:
    inputs = np.asarray(geometry81, dtype=np.float32)
    targets = np.asarray(regional_deltas, dtype=np.float32).reshape(len(inputs), -1)
    mean = inputs.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = inputs.std(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(scale, 1e-5)
    normalized = (inputs - mean) / scale
    design = np.concatenate(
        [normalized, np.ones((len(inputs), 1), dtype=np.float32)], axis=1
    ).astype(np.float64)
    gram = design.T @ design
    penalty = np.eye(gram.shape[0], dtype=np.float64) * float(regularization)
    penalty[-1, -1] = 0.0
    weights = np.linalg.solve(
        gram + penalty,
        design.T @ targets.astype(np.float64),
    ).astype(np.float32)
    return GeometryRidge(mean, scale, weights)


def regional_delta(
    geometry_xyz: np.ndarray,
    neutral_xyz: np.ndarray,
) -> np.ndarray:
    values = np.asarray(geometry_xyz, dtype=np.float32)
    neutral = np.asarray(neutral_xyz, dtype=np.float32)
    return (
        values[:, REGIONAL_LOCAL_INDICES] - neutral[REGIONAL_LOCAL_INDICES][None]
    ).astype(np.float32)


def inject_regional_delta(
    neutral_xyz: np.ndarray,
    delta: np.ndarray,
) -> np.ndarray:
    values = np.repeat(
        np.asarray(neutral_xyz, dtype=np.float32)[None], len(delta), axis=0
    )
    values[:, REGIONAL_LOCAL_INDICES] += np.asarray(delta, dtype=np.float32)
    return values


__all__ = [
    "GeometryRidge",
    "FLESH_REGIONAL_LOCAL_INDICES",
    "JAW_REGIONAL_LOCAL_INDICES",
    "REGIONAL_LANDMARKS",
    "REGIONAL_LOCAL_INDICES",
    "RegionalPCA",
    "explicit_motion_state",
    "fit_geometry_ridge",
    "fit_regional_pca",
    "inject_regional_delta",
    "neutral_lower_face",
    "normalized_lip_opening",
    "regional_delta",
]
