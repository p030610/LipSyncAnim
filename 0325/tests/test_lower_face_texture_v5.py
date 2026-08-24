from __future__ import annotations

import torch

from lower_face_generator_v2.losses_v5 import lower_face_texture_v5_loss
from lower_face_generator_v2.texture_v5 import LowerFaceTextureV5, LowerFaceTextureV5Config


def _inputs() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    torch.manual_seed(5)
    batch, references, height, width = 1, 2, 32, 40
    source = torch.rand(batch, 3, height, width)
    edit = torch.zeros(batch, 1, height, width)
    direct = torch.zeros_like(edit)
    reference = torch.zeros_like(edit)
    transition = torch.zeros_like(edit)
    edit[:, :, 10:28, 6:34] = 1
    direct[:, :, 15:23, 13:27] = 1
    transition[:, :, 13:25, 11:29] = 1
    transition *= 1 - direct
    reference.copy_(edit * (1 - direct) * (1 - transition))
    alpha = edit.clone()
    lip = direct.clone()
    points = torch.rand(batch, 93, 2)
    points[..., 0] *= width - 1
    points[..., 1] *= height - 1
    reference_points = points[:, None].repeat(1, references, 1, 1)
    geometry81 = torch.zeros(batch, 81)
    model_inputs = {
        "source_rgb": source,
        "source_masked": source * (1 - edit),
        "references_skin_rgb": torch.rand(batch, references, 3, height, width),
        "target_points_px": points,
        "reference_points_px": reference_points,
        "geometry81": geometry81,
        "source_lip_support_mask": lip,
        "target_lip_support_mask": lip,
        "direct_rgb_ownership_mask": direct,
        "safe_reference_skin_mask": reference,
        "mouth_skin_transition_mask": transition,
        "edit_union_mask": edit,
        "alpha_target_mask": alpha,
        "nose_exclusion_mask": torch.zeros_like(edit),
    }
    batch_values = {
        **model_inputs,
        "target_rgb": source,
        "outer_feather_mask": torch.zeros_like(edit),
    }
    return model_inputs, batch_values


def test_v5_direct_branch_is_reference_independent_and_exterior_exact() -> None:
    inputs, _ = _inputs()
    model = LowerFaceTextureV5(
        LowerFaceTextureV5Config(
            image_height=32, image_width=40, base_channels=4, reference_count=2
        )
    ).eval()
    with torch.no_grad():
        first = model(**inputs)
        changed = dict(inputs)
        changed["references_skin_rgb"] = torch.flip(inputs["references_skin_rgb"], dims=(1,))
        second = model(**changed)
    torch.testing.assert_close(first["direct_mouth_rgb"], second["direct_mouth_rgb"])
    exterior = inputs["alpha_target_mask"] == 0
    torch.testing.assert_close(
        first["final_output"][exterior.expand_as(first["final_output"])],
        inputs["source_rgb"][exterior.expand_as(inputs["source_rgb"])],
        rtol=0,
        atol=0,
    )


def test_v5_loss_backward_is_finite() -> None:
    inputs, batch = _inputs()
    model = LowerFaceTextureV5(
        LowerFaceTextureV5Config(
            image_height=32, image_width=40, base_channels=4, reference_count=2
        )
    )
    prediction = model(**inputs)
    loss, metrics = lower_face_texture_v5_loss(prediction, batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert metrics["ownership_overlap"].item() == 0
    assert metrics["ownership_unassigned"].item() == 0
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
