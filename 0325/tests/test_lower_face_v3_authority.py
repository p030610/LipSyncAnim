from __future__ import annotations

import torch

from lower_face_generator.geometry import LOWER_FACE_POINT_COUNT
from lower_face_generator_v2 import (
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
    LowerFaceGeneratorV3,
    LowerFaceGeneratorV3Config,
    geometry_authority_loss,
    initialize_v3_from_v2_checkpoint,
)


def _batch(batch_size: int = 1, references: int = 5) -> dict[str, torch.Tensor]:
    height, width = 64, 80
    source = torch.rand(batch_size, 3, height, width)
    edit = torch.zeros(batch_size, 1, height, width)
    edit[..., 16:60, 8:72] = 1
    core = torch.zeros_like(edit)
    core[..., 21:57, 12:68] = 1
    ring = (edit - core).clamp_min(0)
    lip = torch.zeros_like(edit)
    lip[..., 29:43, 27:53] = 1
    motion = (core - lip).clamp_min(0)
    nose = torch.zeros_like(edit)
    nose[..., 16:27, 30:50] = 1
    points = torch.zeros(batch_size, LOWER_FACE_POINT_COUNT, 2)
    points[..., 0] = torch.linspace(14, 66, LOWER_FACE_POINT_COUNT)
    points[..., 1] = torch.linspace(23, 55, LOWER_FACE_POINT_COUNT)
    return {
        "source_rgb": source,
        "source_masked": source * (1 - edit),
        "references_rgb": torch.rand(batch_size, references, 3, height, width),
        "source_points_px": points,
        "target_points_px": points + 0.75,
        "source_geometry_xyz": torch.randn(batch_size, LOWER_FACE_POINT_COUNT, 3) * 0.1,
        "target_geometry_xyz": torch.randn(batch_size, LOWER_FACE_POINT_COUNT, 3) * 0.1,
        "reference_geometry_xyz": torch.randn(
            batch_size, references, LOWER_FACE_POINT_COUNT, 3
        ) * 0.1,
        "geometry81": torch.randn(batch_size, 81) * 0.1,
        "reference_geometry81": torch.randn(batch_size, references, 81) * 0.1,
        "projection19": torch.randn(batch_size, 19) * 0.1,
        "pose6": torch.randn(batch_size, 6) * 0.1,
        "edit_mask": edit,
        "inpaint_core_mask": core,
        "motion_mask": motion,
        "ring_mask": ring,
        "nose_exclusion_mask": nose,
        "alpha_core_mask": core.clone(),
        "lip_oral_mask": lip,
    }


def _config() -> LowerFaceGeneratorV3Config:
    frame = LowerFaceGeneratorV2Config(
        image_height=64,
        image_width=80,
        base_channels=8,
        reference_count=5,
    )
    return LowerFaceGeneratorV3Config(
        frame=frame,
        structure_channels=16,
        structure_blocks=2,
        appearance_channels=16,
        appearance_blocks=2,
    )


def test_v3_zero_initialization_is_exact_v2_and_preserves_authority_maps() -> None:
    batch = _batch()
    model = LowerFaceGeneratorV3(_config()).eval()
    with torch.no_grad():
        prediction = model(**batch)
    torch.testing.assert_close(prediction["output"], prediction["base_output"], rtol=0, atol=0)
    torch.testing.assert_close(
        prediction["completion"], prediction["base_completion"], rtol=0, atol=0
    )
    assert prediction["geometry_flow"].shape == (1, 2, 64, 80)
    forbidden = ((1 - batch["edit_mask"]) + batch["nose_exclusion_mask"]).clamp(0, 1)
    assert torch.count_nonzero(prediction["geometry_flow"] * forbidden) == 0
    assert torch.count_nonzero(prediction["structure_residual_flow"]) == 0
    assert torch.count_nonzero(prediction["detail_correction"]) == 0
    outside = (batch["edit_mask"] == 0).expand_as(batch["source_rgb"])
    assert torch.equal(prediction["output"][outside], batch["source_rgb"][outside])


def test_v3_new_heads_receive_gradients_and_do_not_edit_nose_or_exterior() -> None:
    batch = _batch()
    model = LowerFaceGeneratorV3(_config())
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    prediction = model(**batch)
    loss = (prediction["output"] - torch.rand_like(prediction["output"])).square().mean()
    loss.backward()
    assert model.structure.head.weight.grad is not None
    assert model.appearance.head.weight.grad is not None
    assert torch.isfinite(model.structure.head.weight.grad).all()
    assert torch.isfinite(model.appearance.head.weight.grad).all()
    forbidden = ((1 - batch["edit_mask"]) + batch["nose_exclusion_mask"]).clamp(0, 1)
    assert torch.count_nonzero(prediction["detail_support"] * forbidden) == 0
    # Zero output heads intentionally block tower gradients on the exact-init
    # step. Once the heads move, the complete refinement towers must train.
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    prediction = model(**batch)
    prediction["output"].square().mean().backward()
    assert model.structure.stem.weight.grad is not None
    assert model.appearance.stem.weight.grad is not None
    assert torch.isfinite(model.structure.stem.weight.grad).all()
    assert torch.isfinite(model.appearance.stem.weight.grad).all()


def test_v3_loads_v2_checkpoint_without_modifying_new_zero_heads(tmp_path) -> None:
    config = _config()
    source = LowerFaceGeneratorV2(config.frame)
    checkpoint = tmp_path / "v2.pth"
    torch.save(
        {
            "architecture": source.architecture_version,
            "config": config.frame.__dict__,
            "model": source.state_dict(),
        },
        checkpoint,
    )
    target = LowerFaceGeneratorV3(config)
    initialize_v3_from_v2_checkpoint(target, checkpoint)
    for expected, actual in zip(source.parameters(), target.frame_renderer.parameters()):
        torch.testing.assert_close(expected, actual)
    assert torch.count_nonzero(target.structure.head.weight) == 0
    assert torch.count_nonzero(target.appearance.head.weight) == 0


def test_geometry_authority_loss_rewards_correct_counterfactual_response() -> None:
    source = torch.zeros(2, LOWER_FACE_POINT_COUNT, 2)
    target_a = source.clone()
    target_b = source.clone()
    target_b[..., 1] = 4.0
    good_loss, good = geometry_authority_loss(
        target_a, target_b, target_a, target_b, source
    )
    bad_loss, bad = geometry_authority_loss(
        target_a, target_a, target_a, target_b, source
    )
    assert good_loss < bad_loss
    assert good["correct_geometry_accuracy"] == 1
    torch.testing.assert_close(good["requested_response_ratio"], torch.tensor(1.0))
    torch.testing.assert_close(bad["requested_response_ratio"], torch.tensor(0.0))


def test_default_v3_parameter_budget_matches_plan() -> None:
    model = LowerFaceGeneratorV3()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    assert 10_000_000 <= parameters <= 18_000_000
