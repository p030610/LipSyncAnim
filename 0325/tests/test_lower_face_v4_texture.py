import torch

from lower_face_generator.geometry import LOWER_FACE_POINT_COUNT
from lower_face_generator_v2 import (
    GeometryIndexedReferenceSamplerV4,
    LowerFaceStructureV4,
    LowerFaceStructureV4Config,
    LowerFaceTextureV4,
    LowerFaceTextureV4Config,
    lower_face_texture_v4_loss,
    LowerFaceCompositorV4C,
    LowerFaceCompositorV4CConfig,
    lower_face_compositor_v4c_loss,
    robust_boundary_color_transform,
    LowerFaceCompositorV4D,
    LowerFaceCompositorV4DConfig,
    lower_face_compositor_v4d_loss,
)


def _points(batch: int, height: int, width: int) -> torch.Tensor:
    points = torch.rand(batch, LOWER_FACE_POINT_COUNT, 2)
    points[..., 0] = points[..., 0] * (width * 0.6) + width * 0.2
    points[..., 1] = points[..., 1] * (height * 0.45) + height * 0.45
    return points


def test_geometry_indexed_sampler_is_normalized_and_differentiable() -> None:
    batch, references, height, width = 2, 5, 16, 20
    features = torch.rand(batch, references, 4, height, width, requires_grad=True)
    target = _points(batch, 64, 80)
    reference = target[:, None].expand(-1, references, -1, -1).clone()
    aligned, confidence, weights = GeometryIndexedReferenceSamplerV4()(features, reference, target, (64, 80))
    assert aligned.shape == (batch, 4, height, width)
    assert confidence.shape == (batch, 1, height, width)
    torch.testing.assert_close(weights.sum(1), torch.ones_like(weights[:, 0]))
    aligned.mean().backward()
    assert features.grad is not None and float(features.grad.abs().sum()) > 0


def test_dense_reference_warp_preserves_detail_for_identical_geometry() -> None:
    references = torch.rand(1, 5, 3, 64, 80)
    target = _points(1, 64, 80)
    reference_points = target[:, None].expand(-1, 5, -1, -1).clone()
    warped, _, weights = GeometryIndexedReferenceSamplerV4().warp_rgb(
        references, reference_points, target, (16, 20)
    )
    torch.testing.assert_close(warped, references.mean(1), atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(weights, torch.full_like(weights, 0.2), atol=1e-6, rtol=1e-6)


def test_v4b_freezes_structure_and_backpropagates_texture() -> None:
    height, width, batch, references = 64, 80, 1, 5
    structure = LowerFaceStructureV4(LowerFaceStructureV4Config(height, width, 8))
    model = LowerFaceTextureV4(structure, LowerFaceTextureV4Config(height, width, 8, references))
    points = _points(batch, height, width)
    reference_points = points[:, None].expand(-1, references, -1, -1).clone()
    source = torch.rand(batch, 3, height, width)
    geometry81 = torch.rand(batch, 81)
    output = model(
        source_rgb=source,
        source_masked=source,
        references_rgb=torch.rand(batch, references, 3, height, width),
        target_points_px=points,
        reference_points_px=reference_points,
        geometry81=geometry81,
    )
    assert output["output"].shape == source.shape
    assert output["reference_skip"].shape == (batch, 1, height, width)
    assert output["reference_weights"].shape == (batch, references, LOWER_FACE_POINT_COUNT)
    loss, _ = lower_face_texture_v4_loss(output, {
        "target_rgb": torch.rand_like(source), "source_rgb": source,
        "edit_mask": torch.ones(batch, 1, height, width),
        "lip_oral_mask": torch.ones(batch, 1, height, width),
        "motion_mask": torch.ones(batch, 1, height, width),
    })
    loss.backward()
    assert all(parameter.grad is None for parameter in structure.parameters())
    assert any(parameter.grad is not None for name, parameter in model.named_parameters() if not name.startswith("structure."))


def test_fixed_references_respond_to_changed_target_geometry() -> None:
    height, width, references = 64, 80, 5
    structure = LowerFaceStructureV4(LowerFaceStructureV4Config(height, width, 8))
    model = LowerFaceTextureV4(structure, LowerFaceTextureV4Config(height, width, 8, references)).eval()
    target = _points(1, height, width)
    changed = target.clone()
    changed[:, :40, 1] = (changed[:, :40, 1] + 8).clamp_max(height - 1)
    kwargs = {
        "source_rgb": torch.rand(1, 3, height, width),
        "source_masked": torch.rand(1, 3, height, width),
        "references_rgb": torch.rand(1, references, 3, height, width),
        "reference_points_px": target[:, None].expand(-1, references, -1, -1).clone(),
        "geometry81": torch.rand(1, 81),
    }
    with torch.no_grad():
        first = model(target_points_px=target, **kwargs)["output"]
        second = model(target_points_px=changed, **kwargs)["output"]
    assert float((first - second).abs().mean()) > 1e-4


def test_v4c_robust_color_transform_recovers_low_frequency_shift() -> None:
    generated = torch.full((2, 3, 32, 40), 0.35)
    source = generated + torch.tensor([0.08, -0.03, 0.04]).view(1, 3, 1, 1)
    support = torch.ones(2, 1, 32, 40)
    scale, bias, correction = robust_boundary_color_transform(generated, source, support)
    assert scale.shape == (2, 3, 1, 1)
    assert bias.shape == (2, 3, 1, 1)
    torch.testing.assert_close(correction.mean((2, 3)), source.mean((2, 3)) - generated.mean((2, 3)), atol=0.012, rtol=0)


def test_v4c_preserves_source_exterior_and_freezes_v4b() -> None:
    height, width, references = 64, 80, 5
    structure = LowerFaceStructureV4(LowerFaceStructureV4Config(height, width, 8))
    texture = LowerFaceTextureV4(structure, LowerFaceTextureV4Config(height, width, 8, references))
    model = LowerFaceCompositorV4C(texture, LowerFaceCompositorV4CConfig(boundary_channels=8, pyramid_levels=3))
    points = _points(1, height, width)
    source = torch.rand(1, 3, height, width)
    edit = torch.zeros(1, 1, height, width); edit[..., 24:60, 12:68] = 1
    lip = torch.zeros_like(edit); lip[..., 38:52, 28:52] = 1
    ring = torch.zeros_like(edit); ring[..., 24:29, 12:68] = 1; ring[..., 55:60, 12:68] = 1
    batch = {
        "source_rgb": source, "source_masked": source * (1 - edit),
        "references_rgb": torch.rand(1, references, 3, height, width),
        "target_points_px": points,
        "reference_points_px": points[:, None].expand(-1, references, -1, -1).clone(),
        "geometry81": torch.rand(1, 81), "edit_mask": edit, "lip_oral_mask": lip,
        "motion_mask": lip, "ring_mask": ring, "nose_exclusion_mask": torch.zeros_like(edit),
        "alpha_core_mask": lip, "upper_overlap_mask": ring,
        "upper_alpha_target_mask": ring * 0.5,
    }
    prediction = model(**batch, temporal_ema=0.0)
    torch.testing.assert_close(prediction["output"] * (1 - edit), source * (1 - edit), atol=1e-6, rtol=0)
    loss, _ = lower_face_compositor_v4c_loss(prediction, {**batch, "target_rgb": torch.rand_like(source)})
    loss.backward()
    assert all(parameter.grad is None for parameter in texture.parameters())
    assert any(parameter.grad is not None for parameter in model.boundary_residual.parameters())


def test_v4d_context_fields_preserve_authority_and_train_only_decoder() -> None:
    height, width, references = 64, 80, 5
    structure = LowerFaceStructureV4(LowerFaceStructureV4Config(height, width, 8))
    texture = LowerFaceTextureV4(structure, LowerFaceTextureV4Config(height, width, 8, references))
    model = LowerFaceCompositorV4D(
        texture, LowerFaceCompositorV4DConfig(context_channels=8, context_dilate_px=11, pyramid_levels=3)
    )
    points = _points(1, height, width)
    source = torch.rand(1, 3, height, width)
    edit = torch.zeros(1, 1, height, width); edit[..., 22:62, 10:70] = 1
    lip = torch.zeros_like(edit); lip[..., 38:52, 28:52] = 1
    motion = torch.zeros_like(edit); motion[..., 32:58, 20:60] = 1
    ring = torch.zeros_like(edit); ring[..., 22:28, 10:70] = 1; ring[..., 56:62, 10:70] = 1
    batch = {
        "source_rgb": source, "source_masked": source * (1 - edit),
        "references_rgb": torch.rand(1, references, 3, height, width),
        "target_points_px": points,
        "reference_points_px": points[:, None].expand(-1, references, -1, -1).clone(),
        "geometry81": torch.rand(1, 81), "edit_mask": edit, "lip_oral_mask": lip,
        "motion_mask": motion, "ring_mask": ring, "nose_exclusion_mask": torch.zeros_like(edit),
        "alpha_core_mask": lip, "upper_overlap_mask": ring,
        "upper_alpha_target_mask": ring * 0.5,
    }
    prediction = model(**batch, temporal_ema=0.0)
    assert prediction["gain_field"].shape == source.shape
    assert prediction["alpha_delta"].shape == edit.shape
    torch.testing.assert_close(prediction["output"] * (1 - edit), source * (1 - edit), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        prediction["output"] * prediction["authority_mask"],
        prediction["base"]["output"] * prediction["authority_mask"], atol=1e-6, rtol=0,
    )
    loss, _ = lower_face_compositor_v4d_loss(prediction, {**batch, "target_rgb": torch.rand_like(source)})
    loss.backward()
    assert all(parameter.grad is None for parameter in texture.parameters())
    assert any(parameter.grad is not None for parameter in model.context_decoder.parameters())
