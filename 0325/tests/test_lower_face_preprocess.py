import cv2
import numpy as np

from lower_face_generator.geometry import (
    FACE_OVAL_ORDER,
    JAW_INDICES,
    LIP_INDICES,
    LOWER_FACE_INDICES,
    NOSE_HULL_INDICES,
)
from lower_face_generator.preprocess import (
    StableLowerFaceCrop,
    build_crop_masks,
    fit_stable_lower_face_crop,
    frame_geometry_contract,
    transform_points,
)


def rotation_xyz(x: float, y: float, z: float) -> np.ndarray:
    rx, _ = cv2.Rodrigues(np.asarray([x, 0.0, 0.0], dtype=np.float64))
    ry, _ = cv2.Rodrigues(np.asarray([0.0, y, 0.0], dtype=np.float64))
    rz, _ = cv2.Rodrigues(np.asarray([0.0, 0.0, z], dtype=np.float64))
    return (rz @ ry @ rx).astype(np.float32)


def test_lower_face_projection19_round_trip() -> None:
    rng = np.random.default_rng(325)
    points = rng.normal(0.0, 0.1, size=(478, 3)).astype(np.float32)
    points[:, 0] += 0.5
    points[:, 1] += 0.45
    points[33] = (0.35, 0.35, -0.02)
    points[263] = (0.65, 0.35, 0.01)
    rotation = rotation_xyz(0.11, -0.24, 0.07)
    affine = np.asarray([[700.0, 0.0, -90.0], [0.0, 700.0, -55.0]], dtype=np.float32)

    contract = frame_geometry_contract(points, rotation, affine)
    selected = points[np.asarray(LOWER_FACE_INDICES), :2]
    expected = transform_points(selected, affine)

    np.testing.assert_allclose(contract["projected_face_xy"], expected, atol=1e-4)


def test_stable_crop_is_aspect_preserving_and_contains_lower_face() -> None:
    points = np.zeros((4, 478, 3), dtype=np.float32)
    points[..., 0] = 256.0
    points[..., 1] = 256.0
    for frame in range(4):
        points[frame, np.asarray(LOWER_FACE_INDICES), 0] = np.linspace(150, 362, len(LOWER_FACE_INDICES))
        points[frame, np.asarray(LOWER_FACE_INDICES), 1] = np.linspace(250, 425, len(LOWER_FACE_INDICES))
        points[frame, (2, 97, 326), 1] = 245.0
        points[frame, 152, 1] = 430.0

    crop = fit_stable_lower_face_crop(points, np.ones(4, dtype=bool))

    assert abs(crop.width / crop.height - 320.0 / 256.0) < 1e-6
    assert abs(crop.face_to_crop[0, 0] - crop.face_to_crop[1, 1]) < 1e-6
    assert -512.0 < crop.x < 512.0
    assert -512.0 < crop.y < 512.0


def test_stable_crop_preserves_aspect_when_landmarks_span_beyond_face() -> None:
    points = np.zeros((2, 478, 3), dtype=np.float32)
    selected = np.asarray(LOWER_FACE_INDICES)
    points[:, selected, 0] = np.linspace(-80.0, 610.0, len(selected))
    points[:, selected, 1] = np.linspace(100.0, 590.0, len(selected))

    crop = fit_stable_lower_face_crop(points, np.ones(2, dtype=bool))

    assert crop.width > 512.0
    assert abs(crop.width / crop.height - 320.0 / 256.0) < 1e-6
    assert abs(crop.face_to_crop[0, 0] - crop.face_to_crop[1, 1]) < 1e-6


def test_v2_edit_mask_removes_entire_lower_face_and_preserves_nose() -> None:
    points = np.full((478, 2), (256.0, 256.0), dtype=np.float32)
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL_ORDER), endpoint=False)
    points[np.asarray(FACE_OVAL_ORDER), 0] = 256.0 + 150.0 * np.cos(angles)
    points[np.asarray(FACE_OVAL_ORDER), 1] = 250.0 + 205.0 * np.sin(angles)
    nose_angles = np.linspace(0, 2 * np.pi, len(NOSE_HULL_INDICES), endpoint=False)
    points[np.asarray(NOSE_HULL_INDICES), 0] = 256.0 + 34.0 * np.cos(nose_angles)
    points[np.asarray(NOSE_HULL_INDICES), 1] = 235.0 + 38.0 * np.sin(nose_angles)
    lip_angles = np.linspace(0, 2 * np.pi, len(LIP_INDICES), endpoint=False)
    points[np.asarray(LIP_INDICES), 0] = 256.0 + 54.0 * np.cos(lip_angles)
    points[np.asarray(LIP_INDICES), 1] = 315.0 + 22.0 * np.sin(lip_angles)
    jaw_angles = np.linspace(0.05, np.pi - 0.05, len(JAW_INDICES))
    points[np.asarray(JAW_INDICES), 0] = 256.0 + 145.0 * np.cos(jaw_angles)
    points[np.asarray(JAW_INDICES), 1] = 270.0 + 170.0 * np.sin(jaw_angles)

    crop = StableLowerFaceCrop(96.0, 192.0, 320.0, 256.0)
    masks = build_crop_masks(points, crop)
    edit = masks["edit"] > 0
    lip = masks["lip_oral"] > 0
    motion = masks["motion"] > 0
    nose = masks["nose_exclusion"] > 0
    inpaint_core = masks["inpaint_core"] > 0

    assert edit.mean() > lip.mean() * 3.0
    assert np.all(~inpaint_core | edit)
    assert np.all(~nose | ~edit)
    assert np.array_equal(edit, lip | motion)
