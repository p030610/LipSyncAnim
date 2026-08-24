from __future__ import annotations

import torch
import torch.nn.functional as F

from lower_face_generator_v2.losses import (
    boundary_continuity_loss,
    paired_upper_boundary_color_loss,
)


def masks() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    edit = torch.zeros(1, 1, 32, 32)
    core = torch.zeros_like(edit)
    ring = torch.zeros_like(edit)
    nose = torch.zeros_like(edit)
    edit[..., 8:24, 8:24] = 1
    core[..., 10:22, 10:22] = 1
    ring[..., 6:26, 6:26] = 1
    ring[..., 10:22, 10:22] = 0
    return edit, core, ring, nose


def test_boundary_color_and_gradient_prefer_source_continuity() -> None:
    edit, core, ring, nose = masks()
    source = torch.full((1, 3, 32, 32), 0.4)
    clean = source.clone()
    seam = source.clone()
    seam[..., 8:10, 8:24] = 0.9
    alpha = edit.clone()
    clean_loss = boundary_continuity_loss(clean, source, alpha, edit, core, ring, nose)
    seam_loss = boundary_continuity_loss(seam, source, alpha, edit, core, ring, nose)
    assert seam_loss["boundary_color"] > clean_loss["boundary_color"]
    assert seam_loss["boundary_gradient"] > clean_loss["boundary_gradient"]


def test_ring_alpha_prefers_soft_inner_transition() -> None:
    edit, core, ring, nose = masks()
    source = torch.full((1, 3, 32, 32), 0.4)
    soft = F.avg_pool2d(edit, 11, stride=1, padding=5) * edit
    soft_loss = boundary_continuity_loss(source, source, soft, edit, core, ring, nose)
    hard_loss = boundary_continuity_loss(source, source, edit, edit, core, ring, nose)
    assert soft_loss["ring_alpha"] < hard_loss["ring_alpha"]


def test_upper_alpha_prefers_distance_target_over_hard_insertion() -> None:
    edit, core, ring, nose = masks()
    source = torch.full((1, 3, 32, 32), 0.4)
    overlap = torch.zeros_like(edit)
    overlap[..., 8:14, 8:24] = 1
    target = torch.zeros_like(edit)
    target[..., 8:14, 8:24] = torch.linspace(0, 1, 6).view(1, 1, 6, 1)
    matched = boundary_continuity_loss(
        source, source, target, edit, core, ring, nose, overlap, target
    )
    hard = boundary_continuity_loss(
        source, source, edit, edit, core, ring, nose, overlap, target
    )
    assert matched["upper_alpha"] < hard["upper_alpha"]


def test_paired_upper_color_prefers_local_outer_context() -> None:
    edit, _, _, nose = masks()
    overlap = torch.zeros_like(edit)
    overlap[..., 8:16, 8:24] = 1
    alpha = torch.zeros_like(edit)
    alpha[..., 8:16, 8:24] = torch.linspace(0, 1, 8).view(1, 1, 8, 1)
    source = torch.full((1, 3, 32, 32), 0.35)
    matched = source.clone()
    shifted = source.clone()
    shifted[..., 8:16, 8:24] = 0.75
    matched_loss = paired_upper_boundary_color_loss(
        matched, source, edit, overlap, alpha, nose
    )
    shifted_loss = paired_upper_boundary_color_loss(
        shifted, source, edit, overlap, alpha, nose
    )
    assert shifted_loss > matched_loss
