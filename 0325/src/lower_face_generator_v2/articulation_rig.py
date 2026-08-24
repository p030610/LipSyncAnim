from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from lower_face_generator.geometry import (
    FLESH_INDICES,
    JAW_INDICES,
    LIP_INDICES,
    LOWER_FACE_INDICES,
)


_LOWER_LOOKUP = {landmark: index for index, landmark in enumerate(LOWER_FACE_INDICES)}
_JAW_POSITIONS = np.asarray([_LOWER_LOOKUP[index] for index in JAW_INDICES], dtype=np.int32)
_FLESH_POSITIONS = np.asarray(
    [_LOWER_LOOKUP[index] for index in FLESH_INDICES], dtype=np.int32
)
_NOSE_LOCK_POSITIONS = np.asarray(
    [_LOWER_LOOKUP[index] for index in (2, 97, 326)], dtype=np.int32
)


@dataclass(frozen=True)
class SourceRelativeJawRigConfig:
    jaw_scale: float = 1.0
    flesh_scale: float = 1.0
    temporal_smoothing: float = 0.45
    max_displacement_ratio: float = 0.24


def _unit_frame(source_lips: np.ndarray, source_points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    left = source_lips[_LOWER_LOOKUP[61]]
    right = source_lips[_LOWER_LOOKUP[291]]
    axis_x = right - left
    width = max(float(np.linalg.norm(axis_x)), 1e-5)
    axis_x = axis_x / width
    axis_y = np.asarray([-axis_x[1], axis_x[0]], dtype=np.float32)
    center = 0.5 * (left + right)
    chin = source_points[_LOWER_LOOKUP[152]]
    if float(np.dot(chin - center, axis_y)) < 0.0:
        axis_y *= -1.0
    return axis_x.astype(np.float32), axis_y, width


def _bidirectional_smooth(values: np.ndarray, amount: float) -> np.ndarray:
    amount = float(np.clip(amount, 0.0, 0.95))
    if amount <= 0.0 or len(values) < 2:
        return values.copy()
    forward = values.copy()
    for frame in range(1, len(values)):
        forward[frame] = amount * forward[frame - 1] + (1.0 - amount) * forward[frame]
    backward = values.copy()
    for frame in range(len(values) - 2, -1, -1):
        backward[frame] = amount * backward[frame + 1] + (1.0 - amount) * backward[frame]
    return 0.5 * (forward + backward)


def drive_lower_face_from_lips(
    source_points: np.ndarray,
    target_lips: np.ndarray,
    config: SourceRelativeJawRigConfig | None = None,
) -> np.ndarray:
    """Propagate audio-driven lip articulation into source-relative jaw/flesh motion.

    This is an inference rig, not a learned audio-to-jaw model. It keeps the
    predicted lip contour exact and derives bounded regional motion from lip
    displacement, opening, and width changes in the source mouth coordinate frame.
    """

    cfg = config or SourceRelativeJawRigConfig()
    source = np.asarray(source_points, dtype=np.float32)
    lips = np.asarray(target_lips, dtype=np.float32)
    if source.shape != (len(LOWER_FACE_INDICES), 2):
        raise ValueError(f"Expected source lower-face points [93,2], got {source.shape}")
    if lips.ndim == 2:
        lips = lips[None]
    if lips.ndim != 3 or lips.shape[1:] != (len(LIP_INDICES), 2):
        raise ValueError(f"Expected target lips [T,40,2], got {lips.shape}")
    if not np.isfinite(source).all() or not np.isfinite(lips).all():
        raise ValueError("Lower-face articulation inputs contain NaN or Inf")

    source_lips = source[: len(LIP_INDICES)]
    axis_x, axis_y, mouth_width = _unit_frame(source_lips, source)
    mouth_center = 0.5 * (
        source_lips[_LOWER_LOOKUP[61]] + source_lips[_LOWER_LOOKUP[291]]
    )
    upper_inner = _LOWER_LOOKUP[13]
    lower_inner = _LOWER_LOOKUP[14]
    source_opening = float(
        np.dot(source_lips[lower_inner] - source_lips[upper_inner], axis_y)
    )
    source_corner_width = float(
        np.linalg.norm(
            source_lips[_LOWER_LOOKUP[291]] - source_lips[_LOWER_LOOKUP[61]]
        )
    )
    sigma2 = max((0.62 * mouth_width) ** 2, 1e-4)
    max_displacement = max(float(cfg.max_displacement_ratio) * mouth_width, 1.0)

    result = np.repeat(source[None], len(lips), axis=0)
    for frame, target_lip in enumerate(lips):
        lip_delta = target_lip - source_lips
        target_center = 0.5 * (
            target_lip[_LOWER_LOOKUP[61]] + target_lip[_LOWER_LOOKUP[291]]
        )
        anchor_delta = target_center - mouth_center
        target_opening = float(
            np.dot(target_lip[lower_inner] - target_lip[upper_inner], axis_y)
        )
        opening_delta = float(
            np.clip(target_opening - source_opening, -0.15 * mouth_width, 0.28 * mouth_width)
        )
        target_width = float(
            np.linalg.norm(
                target_lip[_LOWER_LOOKUP[291]] - target_lip[_LOWER_LOOKUP[61]]
            )
        )
        width_delta = float(
            np.clip(target_width - source_corner_width, -0.20 * mouth_width, 0.20 * mouth_width)
        )

        for position in _JAW_POSITIONS:
            point = source[position]
            distance2 = np.sum((source_lips - point[None]) ** 2, axis=1)
            weights = np.exp(-distance2 / (2.0 * sigma2))
            carried = (weights[:, None] * lip_delta).sum(axis=0) / max(float(weights.sum()), 1e-6)
            lateral = float(np.dot(point - mouth_center, axis_x) / mouth_width)
            central = float(np.exp(-1.45 * lateral * lateral))
            side = float(np.tanh(1.8 * lateral))
            displacement = (
                0.24 * carried
                + 0.16 * anchor_delta
                + axis_y * opening_delta * (0.30 + 0.42 * central)
                + axis_x * width_delta * side * 0.10
            ) * float(cfg.jaw_scale)
            magnitude = float(np.linalg.norm(displacement))
            if magnitude > max_displacement:
                displacement *= max_displacement / magnitude
            result[frame, position] = point + displacement

        for position in _FLESH_POSITIONS:
            if position in _NOSE_LOCK_POSITIONS:
                continue
            point = source[position]
            distance2 = np.sum((source_lips - point[None]) ** 2, axis=1)
            weights = np.exp(-distance2 / (2.0 * sigma2))
            carried = (weights[:, None] * lip_delta).sum(axis=0) / max(float(weights.sum()), 1e-6)
            nearest = float(np.sqrt(distance2.min()) / mouth_width)
            proximity = float(np.exp(-1.25 * nearest * nearest))
            vertical = float(np.dot(point - mouth_center, axis_y) / mouth_width)
            below_mouth = float(1.0 / (1.0 + np.exp(-7.0 * (vertical + 0.08))))
            displacement = (
                carried * (0.18 + 0.34 * proximity)
                + anchor_delta * (0.08 + 0.14 * proximity)
                + axis_y * opening_delta * 0.24 * proximity * below_mouth
            ) * float(cfg.flesh_scale)
            magnitude = float(np.linalg.norm(displacement))
            if magnitude > 0.75 * max_displacement:
                displacement *= 0.75 * max_displacement / magnitude
            result[frame, position] = point + displacement

        result[frame, : len(LIP_INDICES)] = target_lip

    regional = result[:, len(LIP_INDICES) :] - source[None, len(LIP_INDICES) :]
    regional = _bidirectional_smooth(regional, cfg.temporal_smoothing)
    result[:, len(LIP_INDICES) :] = source[None, len(LIP_INDICES) :] + regional
    result[:, _NOSE_LOCK_POSITIONS] = source[_NOSE_LOCK_POSITIONS]
    result[:, : len(LIP_INDICES)] = lips
    return result.astype(np.float32)


def source_guided_detail_transfer(
    generated_bgr: np.ndarray,
    source_bgr: np.ndarray,
    source_points: np.ndarray,
    target_points: np.ndarray,
    safe_skin_mask: np.ndarray,
    transition_mask: np.ndarray,
    direct_mouth_mask: np.ndarray,
    *,
    skin_strength: float = 0.65,
    transition_strength: float = 0.30,
    mouth_strength: float = 0.28,
    detail_clip: float = 18.0,
    flow_size: tuple[int, int] = (64, 80),
) -> np.ndarray:
    """Restore bounded high frequencies without changing low-frequency color."""

    generated = np.asarray(generated_bgr)
    source = np.asarray(source_bgr)
    if generated.shape != source.shape or generated.ndim != 3 or generated.shape[2] != 3:
        raise ValueError("Generated and source images must have the same HxWx3 shape")
    height, width = generated.shape[:2]
    src_points = np.asarray(source_points, dtype=np.float32)
    dst_points = np.asarray(target_points, dtype=np.float32)
    if src_points.shape != dst_points.shape or src_points.shape != (len(LOWER_FACE_INDICES), 2):
        raise ValueError("Detail transfer expects matched lower-face landmarks [93,2]")

    flow_height, flow_width = flow_size
    scale = np.asarray(
        [(flow_width - 1) / max(width - 1, 1), (flow_height - 1) / max(height - 1, 1)],
        dtype=np.float32,
    )
    target_low = dst_points * scale
    yy, xx = np.mgrid[:flow_height, :flow_width].astype(np.float32)
    sigma = max(14.0 * flow_width / max(width, 1), 0.75)
    distance2 = (
        (xx[None] - target_low[:, 0, None, None]) ** 2
        + (yy[None] - target_low[:, 1, None, None]) ** 2
    )
    support = np.exp(-distance2 / (2.0 * sigma * sigma)).astype(np.float32)
    normalizer = np.maximum(support.sum(axis=0), 1e-6)
    displacement = src_points - dst_points
    flow_x = (support * displacement[:, 0, None, None]).sum(axis=0) / normalizer
    flow_y = (support * displacement[:, 1, None, None]).sum(axis=0) / normalizer
    flow_x = cv2.resize(flow_x, (width, height), interpolation=cv2.INTER_LINEAR)
    flow_y = cv2.resize(flow_y, (width, height), interpolation=cv2.INTER_LINEAR)
    full_y, full_x = np.mgrid[:height, :width].astype(np.float32)

    source_float = source.astype(np.float32)
    source_detail = source_float - cv2.GaussianBlur(source_float, (0, 0), 1.05)
    warped_detail = cv2.remap(
        source_detail,
        full_x + flow_x,
        full_y + flow_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    generated_float = generated.astype(np.float32)
    generated_detail = generated_float - cv2.GaussianBlur(
        generated_float, (0, 0), 0.85
    )
    warped_detail = np.clip(warped_detail, -float(detail_clip), float(detail_clip))
    generated_detail = np.clip(generated_detail, -float(detail_clip), float(detail_clip))
    skin = np.asarray(safe_skin_mask, dtype=np.float32)[..., None]
    transition = np.asarray(transition_mask, dtype=np.float32)[..., None]
    mouth = np.asarray(direct_mouth_mask, dtype=np.float32)[..., None]
    corrected = (
        generated_float
        + warped_detail * skin * float(skin_strength)
        + generated_detail * transition * float(transition_strength)
        + generated_detail * mouth * float(mouth_strength)
    )
    return np.uint8(np.clip(corrected, 0.0, 255.0) + 0.5)


__all__ = [
    "SourceRelativeJawRigConfig",
    "drive_lower_face_from_lips",
    "source_guided_detail_transfer",
]
