import cv2
import numpy as np

from lower_face_generator.geometry import (
    FACE_OVAL_ORDER,
    JAW_INDICES,
    LIP_INDICES,
    NOSE_HULL_INDICES,
    build_lower_face_mask,
    causal_smooth_upper_boundary_parameters,
    track_upper_boundary_curve_sequence,
    upper_boundary_anchor_parameters,
    upper_boundary_anchor_parameters_sequence,
)
from lower_face_generator.preprocess import (
    StableLowerFaceCrop,
    build_crop_masks,
    track_upper_transition_sequence,
)


def _landmarks() -> np.ndarray:
    points = np.full((478, 2), (256.0, 256.0), dtype=np.float32)
    oval_angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL_ORDER), endpoint=False)
    points[np.asarray(FACE_OVAL_ORDER), 0] = 256.0 + 150.0 * np.cos(oval_angles)
    points[np.asarray(FACE_OVAL_ORDER), 1] = 250.0 + 205.0 * np.sin(oval_angles)
    nose_angles = np.linspace(0, 2 * np.pi, len(NOSE_HULL_INDICES), endpoint=False)
    points[np.asarray(NOSE_HULL_INDICES), 0] = 256.0 + 34.0 * np.cos(nose_angles)
    points[np.asarray(NOSE_HULL_INDICES), 1] = 235.0 + 38.0 * np.sin(nose_angles)
    lip_angles = np.linspace(0, 2 * np.pi, len(LIP_INDICES), endpoint=False)
    points[np.asarray(LIP_INDICES), 0] = 256.0 + 54.0 * np.cos(lip_angles)
    points[np.asarray(LIP_INDICES), 1] = 315.0 + 22.0 * np.sin(lip_angles)
    jaw_angles = np.linspace(0.05, np.pi - 0.05, len(JAW_INDICES))
    points[np.asarray(JAW_INDICES), 0] = 256.0 + 145.0 * np.cos(jaw_angles)
    points[np.asarray(JAW_INDICES), 1] = 270.0 + 170.0 * np.sin(jaw_angles)
    points[33] = (205.0, 190.0)
    points[263] = (307.0, 190.0)
    points[152] = (256.0, 445.0)
    points[61] = (202.0, 315.0)
    points[291] = (310.0, 315.0)
    points[0] = (256.0, 293.0)
    points[13] = (256.0, 298.0)
    points[37] = (239.0, 296.0)
    points[267] = (273.0, 296.0)
    return points


def test_pose_curved_upper_boundary_is_nonhorizontal_and_nose_safe() -> None:
    masks = build_lower_face_mask(_landmarks(), 512, upper_boundary_mode="pose_curved_v1")
    y, x = np.nonzero(masks["upper_boundary"])
    assert len(x) > 100
    assert np.ptp(y) > 8
    assert not np.any(masks["allowed"] & masks["nose_exclusion"])


def test_pose_curved_upper_boundary_rotates_with_face() -> None:
    points = _landmarks()
    rotation = cv2.getRotationMatrix2D((256.0, 256.0), 18.0, 1.0)
    rotated_points = points @ rotation[:, :2].T + rotation[:, 2]
    original = build_lower_face_mask(points, 512, upper_boundary_mode="pose_curved_v1")["allowed"]
    rotated = build_lower_face_mask(
        rotated_points, 512, upper_boundary_mode="pose_curved_v1"
    )["allowed"]
    expected = cv2.warpAffine(
        original,
        rotation,
        (512, 512),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    )
    intersection = np.logical_and(expected, rotated).sum()
    union = np.logical_or(expected, rotated).sum()
    assert intersection / max(union, 1) > 0.90


def test_anchor_curved_boundary_does_not_follow_lip_articulation() -> None:
    neutral = _landmarks()
    articulated = neutral.copy()
    articulated[np.asarray(LIP_INDICES), 0] += np.linspace(-35.0, 35.0, len(LIP_INDICES))
    articulated[np.asarray(LIP_INDICES), 1] += 45.0
    first = build_lower_face_mask(
        neutral, 512, upper_boundary_mode="anchor_curved_v2"
    )["upper_boundary"]
    second = build_lower_face_mask(
        articulated, 512, upper_boundary_mode="anchor_curved_v2"
    )["upper_boundary"]
    assert np.array_equal(first, second)


def test_anchor_curved_boundary_rotates_with_face() -> None:
    points = _landmarks()
    rotation = cv2.getRotationMatrix2D((256.0, 256.0), -15.0, 1.0)
    rotated_points = points @ rotation[:, :2].T + rotation[:, 2]
    original = build_lower_face_mask(
        points, 512, upper_boundary_mode="anchor_curved_v2"
    )["allowed"]
    rotated = build_lower_face_mask(
        rotated_points, 512, upper_boundary_mode="anchor_curved_v2"
    )["allowed"]
    expected = cv2.warpAffine(
        original,
        rotation,
        (512, 512),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    )
    intersection = np.logical_and(expected, rotated).sum()
    union = np.logical_or(expected, rotated).sum()
    assert intersection / max(union, 1) > 0.90


def test_anchor_parameter_smoothing_is_causal_and_reduces_jitter() -> None:
    base = upper_boundary_anchor_parameters(_landmarks())
    values = np.repeat(base[None], 12, axis=0)
    values[:, 1] += np.asarray([0, 0.010, -0.009, 0.008, -0.010, 0.009] * 2)
    smoothed = causal_smooth_upper_boundary_parameters(values, alpha=0.18)
    changed_future = values.copy()
    changed_future[8:] += 0.5
    second = causal_smooth_upper_boundary_parameters(changed_future, alpha=0.18)
    assert np.array_equal(smoothed[:8], second[:8])
    assert float(np.std(np.diff(smoothed[:, 1]))) < float(np.std(np.diff(values[:, 1])))


def test_vectorized_anchor_parameters_match_single_frame_api() -> None:
    frames = np.stack([_landmarks(), _landmarks() + np.asarray([3.0, -2.0])])
    sequence = upper_boundary_anchor_parameters_sequence(frames)
    expected = np.stack([upper_boundary_anchor_parameters(frame) for frame in frames])
    assert np.allclose(sequence, expected, atol=1e-6)


def test_legacy_boundary_remains_horizontal() -> None:
    masks = build_lower_face_mask(_landmarks(), 512, upper_boundary_mode="legacy_horizontal")
    y, _ = np.nonzero(masks["upper_boundary"])
    assert np.ptp(y) <= 2


def test_directional_upper_overlap_contract() -> None:
    crop = StableLowerFaceCrop(96.0, 192.0, 320.0, 256.0)
    masks = build_crop_masks(
        _landmarks(),
        crop,
        upper_boundary_mode="pose_curved_v1",
        upper_overlap_px=14,
    )
    overlap = masks["upper_overlap"] > 0
    target = masks["upper_alpha_target"].astype(np.float32) / 255.0
    assert overlap.any()
    assert np.all(overlap <= (masks["edit"] > 0))
    assert np.any(overlap & (masks["inpaint_core"] > 0))
    assert not np.any(overlap & (masks["alpha_core"] > 0))
    assert not np.any(overlap & (masks["nose_exclusion"] > 0))
    assert float(target[overlap].min()) <= 0.05
    assert float(target[overlap].max()) >= 0.90


def test_anchor_curved_directional_overlap_contract() -> None:
    crop = StableLowerFaceCrop(96.0, 192.0, 320.0, 256.0)
    masks = build_crop_masks(
        _landmarks(),
        crop,
        upper_boundary_mode="anchor_curved_v2",
        upper_overlap_px=14,
    )
    overlap = masks["upper_overlap"] > 0
    assert overlap.any()
    assert not np.any(overlap & (masks["alpha_core"] > 0))
    assert not np.any(overlap & (masks["nose_exclusion"] > 0))


def test_tracked_curve_is_causal_and_follows_rigid_motion() -> None:
    frames = []
    for index in range(8):
        transform = cv2.getRotationMatrix2D((256.0, 256.0), index * 1.5, 1.0)
        transform[:, 2] += np.asarray([index * 1.2, -index * 0.4])
        points = _landmarks() @ transform[:, :2].T + transform[:, 2]
        points[np.asarray(LIP_INDICES), 1] += index * 5.0
        frames.append(points)
    frames = np.asarray(frames, dtype=np.float32)
    parameters = upper_boundary_anchor_parameters_sequence(frames)
    tracked = track_upper_boundary_curve_sequence(frames, parameters)
    changed = frames.copy()
    changed[6:] += np.asarray([30.0, 20.0], dtype=np.float32)
    changed_parameters = upper_boundary_anchor_parameters_sequence(changed)
    changed_tracked = track_upper_boundary_curve_sequence(changed, changed_parameters)
    assert np.array_equal(tracked[:6], changed_tracked[:6])
    assert tracked.shape == (8, 161, 2)


def test_tracked_curve_can_drive_directional_overlap() -> None:
    points = _landmarks()
    parameters = upper_boundary_anchor_parameters_sequence(points[None])
    curve = track_upper_boundary_curve_sequence(points[None], parameters)[0]
    crop = StableLowerFaceCrop(96.0, 192.0, 320.0, 256.0)
    masks = build_crop_masks(
        points,
        crop,
        upper_boundary_mode="tracked_anchor_curved_v3",
        upper_overlap_px=14,
        upper_boundary_parameters=parameters[0],
        upper_boundary_curve_xy=curve,
    )
    overlap = masks["upper_overlap"] > 0
    assert overlap.any()
    assert not np.any(overlap & (masks["alpha_core"] > 0))
    assert not np.any(overlap & (masks["nose_exclusion"] > 0))


def test_tracked_transition_is_causal_and_nose_safe() -> None:
    overlap = np.zeros((4, 32, 40), dtype=np.uint8)
    alpha = np.zeros_like(overlap, dtype=np.float32)
    edit = np.zeros_like(overlap)
    nose = np.zeros_like(overlap)
    points = np.zeros((4, 4, 2), dtype=np.float32)
    base_points = np.asarray([[8, 8], [32, 8], [12, 12], [28, 12]], dtype=np.float32)
    for frame in range(4):
        x = 8 + frame
        overlap[frame, 12:17, x : x + 20] = 255
        alpha[frame, 12:17, x : x + 20] = np.linspace(0.0, 1.0, 5)[:, None]
        edit[frame, 12:28, x : x + 20] = 255
        points[frame] = base_points + np.asarray([frame, 0], dtype=np.float32)
    nose[2, 12:16, 20:24] = 255
    support, target = track_upper_transition_sequence(
        overlap, alpha, edit, nose, points, correction=0.05
    )
    assert support.shape == overlap.shape
    assert target.shape == overlap.shape
    assert not np.any((support[2] > 0) & (nose[2] > 0))
    assert not np.any((target[2] > 0) & (nose[2] > 0))
    changed = overlap.copy()
    changed[3] = 0
    changed_alpha = alpha.copy()
    changed_alpha[3] = 0
    second_support, second_target = track_upper_transition_sequence(
        changed, changed_alpha, edit, nose, points, correction=0.05
    )
    assert np.array_equal(support[:3], second_support[:3])
    assert np.array_equal(target[:3], second_target[:3])


def test_legacy_policy_does_not_create_directional_overlap() -> None:
    crop = StableLowerFaceCrop(96.0, 192.0, 320.0, 256.0)
    masks = build_crop_masks(
        _landmarks(),
        crop,
        upper_boundary_mode="legacy_horizontal",
        upper_overlap_px=14,
    )
    assert not np.any(masks["upper_overlap"])
    assert not np.any(masks["upper_alpha_target"])
