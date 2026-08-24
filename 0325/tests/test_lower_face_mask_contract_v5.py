import cv2
import numpy as np
import pytest
import torch

from lower_face_generator.geometry import LIP_INDICES, LOWER_FACE_INDICES
from lower_face_generator_v2 import (
    MASK_CONTRACT_V5_VERSION,
    MaskContractV5Config,
    MaskContractV5Error,
    build_mask_contract_v5,
    composite_owned_rgb_v5,
    reproject_driving_geometry_to_source,
    validate_mask_contract_v5,
)


HEIGHT, WIDTH = 128, 160
_LOWER_LOOKUP = {landmark: index for index, landmark in enumerate(LOWER_FACE_INDICES)}
_LIP_POSITIONS = np.asarray([_LOWER_LOOKUP[index] for index in LIP_INDICES])


def _lower_face_points(
    *, mouth_center: tuple[float, float] = (80.0, 75.0), mouth_size: tuple[float, float] = (34.0, 12.0)
) -> np.ndarray:
    count = len(LOWER_FACE_INDICES)
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False, dtype=np.float32)
    points = np.stack((80 + 50 * np.cos(angle), 82 + 35 * np.sin(angle)), axis=1).astype(np.float32)
    lip_angle = np.linspace(0, 2 * np.pi, len(_LIP_POSITIONS), endpoint=False, dtype=np.float32)
    points[_LIP_POSITIONS, 0] = mouth_center[0] + 0.5 * mouth_size[0] * np.cos(lip_angle)
    points[_LIP_POSITIONS, 1] = mouth_center[1] + 0.5 * mouth_size[1] * np.sin(lip_angle)
    return points


def _source_masks(*, disconnected_island: bool = False) -> tuple[np.ndarray, np.ndarray]:
    edit = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv2.ellipse(edit, (80, 83), (64, 43), 0, 0, 360, 1, -1)
    edit[:48] = 0
    if disconnected_island:
        edit[4:11, 4:11] = 1
    nose = np.zeros_like(edit)
    cv2.ellipse(nose, (80, 48), (11, 12), 0, 0, 360, 1, -1)
    return edit, nose


def _contract(*, disconnected_island: bool = False) -> dict[str, np.ndarray]:
    edit, nose = _source_masks(disconnected_island=disconnected_island)
    source = _lower_face_points(mouth_center=(80, 71), mouth_size=(32, 8))
    target = _lower_face_points(mouth_center=(83, 82), mouth_size=(38, 20))
    return build_mask_contract_v5(edit, nose, source, target)


def test_v5_contract_builds_exclusive_connected_ownership() -> None:
    assert MASK_CONTRACT_V5_VERSION == "lower_face_exclusive_ownership_v5"
    masks = _contract()
    metrics = validate_mask_contract_v5(masks)
    assert metrics["edit_components"] == 1
    assert metrics["direct_reference_overlap_pixels"] == 0
    assert metrics["direct_transition_overlap_pixels"] == 0
    assert metrics["reference_transition_overlap_pixels"] == 0
    assert metrics["ownership_unassigned_edit_pixels"] == 0
    assert metrics["ownership_multiply_assigned_pixels"] == 0
    assert metrics["source_lip_uncovered_pixels"] == 0
    assert metrics["target_lip_uncovered_pixels"] == 0
    ownership = sum(
        masks[name]
        for name in (
            "direct_rgb_ownership",
            "safe_reference_skin",
            "mouth_skin_transition",
        )
    )
    np.testing.assert_array_equal(ownership, masks["edit_union"])


def test_v5_swept_union_covers_source_target_and_motion_between_them() -> None:
    masks = _contract()
    direct = masks["direct_rgb_ownership"] > 0
    assert np.all(direct[masks["source_lip_support"] > 0])
    assert np.all(direct[masks["target_lip_support"] > 0])
    # The source and target centers are separated vertically; the swept union
    # must own the intervening trajectory, not just two independent blobs.
    assert np.all(direct[71:83, 80])


def test_v5_reprojection_can_feed_source_space_contract() -> None:
    target = _lower_face_points(mouth_center=(82, 81), mouth_size=(36, 18))
    geometry = torch.from_numpy(
        np.stack((target[:, 0], -target[:, 1], np.zeros(len(target), np.float32)), axis=1)
    )[None]
    projection = torch.zeros(1, 19)
    projection[:, :9] = torch.eye(3).reshape(1, 9)
    projection[:, 12] = 1
    projection[:, 13:19] = torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32)
    affine = torch.tensor([[[1, 0, 0], [0, 1, 0]]], dtype=torch.float32)
    projected = reproject_driving_geometry_to_source(geometry, projection, affine)[0].numpy()
    np.testing.assert_allclose(projected, target, atol=1e-5)
    edit, nose = _source_masks()
    masks = build_mask_contract_v5(edit, nose, _lower_face_points(), projected)
    assert validate_mask_contract_v5(masks)["target_lip_uncovered_pixels"] == 0


def test_v5_removes_disconnected_deformation_island() -> None:
    masks = _contract(disconnected_island=True)
    assert not np.any(masks["edit_union"][4:11, 4:11])
    assert validate_mask_contract_v5(masks)["edit_components"] == 1


def test_v5_nose_is_excluded_and_opaque_core_matches_alpha() -> None:
    masks = _contract()
    nose = masks["nose_exclusion"] > 0
    assert not np.any(masks["edit_union"][nose])
    assert not np.any(masks["direct_rgb_ownership"][nose])
    assert not np.any(masks["alpha_target"][nose])
    core = masks["opaque_inpaint_core"] > 0
    assert np.any(core)
    assert np.all(masks["alpha_target"][core] == 1)
    feather = masks["outer_feather"] > 0
    assert np.any(feather)
    assert np.any((masks["alpha_target"][feather] > 0) & (masks["alpha_target"][feather] < 1))


def test_v5_compositor_preserves_exterior_bit_exactly() -> None:
    masks = _contract()
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    source = np.stack((xx % 256, yy % 256, (xx + yy) % 256), axis=2).astype(np.uint8)
    direct = np.full_like(source, (17, 31, 211))
    reference = np.full_like(source, (47, 173, 89))
    transition = np.full_like(source, (201, 151, 23))
    output = composite_owned_rgb_v5(source, direct, reference, transition, masks)
    exterior = masks["alpha_target"] == 0
    np.testing.assert_array_equal(output[exterior], source[exterior])
    opaque_direct = (masks["opaque_inpaint_core"] > 0) & (masks["direct_rgb_ownership"] > 0)
    assert np.any(opaque_direct)
    np.testing.assert_array_equal(output[opaque_direct], direct[opaque_direct])


def test_v5_validator_rejects_overlap_and_nonfinite_input() -> None:
    masks = _contract()
    broken = {name: value.copy() for name, value in masks.items()}
    pixel = np.argwhere(broken["direct_rgb_ownership"] > 0)[0]
    broken["safe_reference_skin"][tuple(pixel)] = 1
    with pytest.raises(MaskContractV5Error, match="invariants failed"):
        validate_mask_contract_v5(broken)

    edit, nose = _source_masks()
    points = _lower_face_points()
    points[0, 0] = np.nan
    with pytest.raises(MaskContractV5Error, match="NaN or Inf"):
        build_mask_contract_v5(edit, nose, points, _lower_face_points())


def test_v5_rejects_invalid_morphology_configuration() -> None:
    edit, nose = _source_masks()
    with pytest.raises(MaskContractV5Error, match="positive odd integer"):
        build_mask_contract_v5(
            edit,
            nose,
            _lower_face_points(),
            _lower_face_points(),
            config=MaskContractV5Config(lip_dilate_x=8),
        )

