import numpy as np
import torch

from hdtf_pipeline.frontal2d import (
    apply_expression_anchor_to_projection_numpy,
    head_relative_mouth_anchor,
    project_frontal2d_to_roi_numpy,
)
from perioral_alignment.articulatory_projection import ArticulatoryAnchorNet


def synthetic_landmarks(global_offset=(0.0, 0.0, 0.0), mouth_y=0.65):
    points = np.zeros((468, 3), dtype=np.float32)
    points[33] = (0.35, 0.40, 0.0)
    points[263] = (0.65, 0.40, 0.0)
    points[61] = (0.43, mouth_y, 0.0)
    points[291] = (0.57, mouth_y, 0.0)
    return points + np.asarray(global_offset, dtype=np.float32)


def projection():
    value = np.zeros(63, dtype=np.float32)
    value[:9] = np.eye(3, dtype=np.float32).reshape(-1)
    value[12:17] = (0.0, 0.0, 1.0, 0.0, 1.0)
    value[57:63] = (1.0, 0.0, 96.0, 0.0, 1.0, 96.0)
    return value


def test_head_relative_anchor_removes_global_translation_but_keeps_jaw_motion():
    rotation = np.eye(3, dtype=np.float32)
    neutral, scale = head_relative_mouth_anchor(synthetic_landmarks(), rotation)
    translated, translated_scale = head_relative_mouth_anchor(
        synthetic_landmarks((0.1, -0.2, 0.3)), rotation
    )
    lowered, _ = head_relative_mouth_anchor(
        synthetic_landmarks(mouth_y=0.70), rotation
    )
    np.testing.assert_allclose(neutral, translated, atol=1e-6)
    np.testing.assert_allclose(scale, translated_scale, atol=1e-6)
    assert lowered[1] < neutral[1]


def test_expression_projection_moves_the_whole_canonical_mouth_down():
    angles = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    points = np.stack([0.5 * np.cos(angles), 0.2 * np.sin(angles)], axis=1).astype(np.float32)
    source = project_frontal2d_to_roi_numpy(points, projection())
    adjusted_projection = apply_expression_anchor_to_projection_numpy(
        projection(), np.zeros(3, np.float32), np.asarray([0.0, -0.05, 0.0], np.float32), 1.0
    )
    target = project_frontal2d_to_roi_numpy(points, adjusted_projection)
    assert float(target[:, 1].mean()) > float(source[:, 1].mean())
    np.testing.assert_allclose(target[:, 0], source[:, 0], atol=1e-6)


def test_anchor_network_has_bounded_three_dimensional_output():
    model = ArticulatoryAnchorNet(hidden_channels=16, max_anchor_delta=0.12)
    result = model(torch.randn(4, 81))
    assert result.shape == (4, 3)
    assert float(result.detach().abs().max()) <= 0.12 + 1e-6
