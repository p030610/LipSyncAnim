from __future__ import annotations

import numpy as np

from lower_face_generator.geometry import (
    FLESH_INDICES,
    JAW_INDICES,
    LIP_INDICES,
    LOWER_FACE_INDICES,
)
from lower_face_generator_v2.articulation_rig import (
    SourceRelativeJawRigConfig,
    drive_lower_face_from_lips,
    source_guided_detail_transfer,
)


LOOKUP = {landmark: index for index, landmark in enumerate(LOWER_FACE_INDICES)}


def synthetic_points() -> np.ndarray:
    points = np.zeros((len(LOWER_FACE_INDICES), 2), dtype=np.float32)
    angles = np.linspace(np.pi, -np.pi, len(LIP_INDICES), endpoint=False)
    points[: len(LIP_INDICES), 0] = 60.0 + 20.0 * np.cos(angles)
    points[: len(LIP_INDICES), 1] = 52.0 + 6.0 * np.sin(angles)
    points[LOOKUP[61]] = (40.0, 52.0)
    points[LOOKUP[291]] = (80.0, 52.0)
    points[LOOKUP[13]] = (60.0, 49.0)
    points[LOOKUP[14]] = (60.0, 55.0)
    for index, landmark in enumerate(JAW_INDICES):
        phase = index / max(len(JAW_INDICES) - 1, 1)
        points[LOOKUP[landmark]] = (
            95.0 - 70.0 * phase,
            72.0 + 22.0 * np.sin(np.pi * phase),
        )
    for index, landmark in enumerate(FLESH_INDICES):
        phase = index / max(len(FLESH_INDICES) - 1, 1)
        points[LOOKUP[landmark]] = (
            34.0 + 52.0 * phase,
            48.0 + 25.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * phase)),
        )
    points[LOOKUP[152]] = (60.0, 98.0)
    return points


def test_identity_lips_leave_regional_geometry_unchanged() -> None:
    source = synthetic_points()
    target_lips = np.repeat(source[None, : len(LIP_INDICES)], 4, axis=0)
    result = drive_lower_face_from_lips(source, target_lips)
    np.testing.assert_allclose(result, np.repeat(source[None], 4, axis=0), atol=1e-5)


def test_opening_drives_jaw_but_locks_nose_and_exact_lips() -> None:
    source = synthetic_points()
    target_lips = np.repeat(source[None, : len(LIP_INDICES)], 3, axis=0)
    target_lips[:, LOOKUP[14], 1] += np.asarray([4.0, 8.0, 12.0])
    result = drive_lower_face_from_lips(
        source,
        target_lips,
        SourceRelativeJawRigConfig(temporal_smoothing=0.0),
    )
    jaw_positions = np.asarray([LOOKUP[index] for index in JAW_INDICES])
    assert float(result[-1, jaw_positions, 1].mean()) > float(source[jaw_positions, 1].mean())
    np.testing.assert_allclose(result[:, : len(LIP_INDICES)], target_lips, atol=1e-6)
    for landmark in (2, 97, 326):
        expected = np.repeat(source[None, LOOKUP[landmark]], len(result), axis=0)
        np.testing.assert_allclose(result[:, LOOKUP[landmark]], expected)


def test_detail_transfer_never_changes_pixels_outside_ownership_masks() -> None:
    height, width = 64, 80
    source = np.zeros((height, width, 3), dtype=np.uint8)
    source[:, ::2] = 220
    generated = np.full_like(source, 100)
    points = synthetic_points()
    points[:, 0] *= width / 120.0
    points[:, 1] *= height / 120.0
    skin = np.zeros((height, width), dtype=np.float32)
    skin[20:45, 20:60] = 1.0
    zeros = np.zeros_like(skin)
    result = source_guided_detail_transfer(
        generated, source, points, points, skin, zeros, zeros
    )
    outside = skin == 0
    assert np.array_equal(result[outside], generated[outside])
    assert np.any(result[skin > 0] != generated[skin > 0])
