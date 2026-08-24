import pytest

from lower_face_generator_v2 import (
    CoordinateContractError,
    FrameSpaceBinding,
    validate_frame_space_binding,
    build_source_space_union_masks,
    reproject_driving_geometry_to_source,
)
import numpy as np
import torch


def _binding(**updates) -> FrameSpaceBinding:
    values = {
        "clip_id": "example_0", "crop_contract_id": "example/contract.json",
        "context_frame_index": 10, "mask_frame_index": 10,
        "geometry_frame_index": 10, "projection_frame_index": 10,
    }
    values.update(updates)
    return FrameSpaceBinding(**values)


def test_same_frame_reconstruction_contract_passes() -> None:
    validate_frame_space_binding(_binding())


def test_legacy_random_context_with_target_mask_is_rejected() -> None:
    with pytest.raises(CoordinateContractError, match="one frame"):
        validate_frame_space_binding(_binding(context_frame_index=42))


def test_source_space_cross_drive_allows_driving_geometry_frame() -> None:
    validate_frame_space_binding(_binding(
        mode="source_space_cross_drive", geometry_frame_index=77,
    ))


def test_source_space_cross_drive_rejects_target_space_mask() -> None:
    with pytest.raises(CoordinateContractError, match="source-frame coordinates"):
        validate_frame_space_binding(_binding(
            mode="source_space_cross_drive", geometry_frame_index=77,
            mask_frame_index=77,
        ))


def test_source_projection_replay_and_union_mask_contract() -> None:
    points_xyz = torch.rand(1, 93, 3)
    projection = torch.zeros(1, 19)
    projection[:, :9] = torch.eye(3).reshape(1, 9)
    projection[:, 12] = 1
    projection[:, 13:19] = torch.tensor([1, 0, 40, 0, 1, 30], dtype=torch.float32)
    affine = torch.tensor([[[1, 0, 0], [0, 1, 0]]], dtype=torch.float32)
    projected = reproject_driving_geometry_to_source(points_xyz, projection, affine)
    assert projected.shape == (1, 93, 2)
    edit = np.zeros((64, 80), np.float32); edit[30:62, 12:68] = 1
    nose = np.zeros_like(edit); nose[24:36, 34:46] = 1
    source_points = projected[0].numpy()
    driven_points = source_points.copy(); driven_points[:, 1] += 5
    masks = build_source_space_union_masks(edit, nose, source_points, driven_points)
    assert masks["edit"].shape == edit.shape
    assert not np.any((masks["edit"] > 0) & (nose > 0))
    assert np.all(masks["lip_oral"] <= masks["edit"])
    assert np.all(masks["alpha_target"] >= 0) and np.all(masks["alpha_target"] <= 1)
