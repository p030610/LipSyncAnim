import torch

from lower_face_generator_v2 import (
    LowerFaceIdentityDetailV4E,
    LowerFaceIdentityDetailV4EConfig,
    LowerFaceJointDetailV4F,
    LowerFaceStructureV4,
    LowerFaceStructureV4Config,
    LowerFaceTextureV4,
    LowerFaceTextureV4Config,
)


def test_v4e_zero_initialization_preserves_v4b_output() -> None:
    structure = LowerFaceStructureV4(
        LowerFaceStructureV4Config(image_height=32, image_width=40, base_channels=8)
    )
    texture = LowerFaceTextureV4(
        structure,
        LowerFaceTextureV4Config(
            image_height=32, image_width=40, base_channels=8, reference_count=5
        ),
    )
    model = LowerFaceIdentityDetailV4E(
        texture, LowerFaceIdentityDetailV4EConfig(base_channels=8)
    ).eval()
    points = torch.rand(1, 93, 2)
    points[..., 0] *= 39
    points[..., 1] *= 31
    inputs = {
        "source_rgb": torch.rand(1, 3, 32, 40),
        "source_masked": torch.rand(1, 3, 32, 40),
        "references_rgb": torch.rand(1, 5, 3, 32, 40),
        "target_points_px": points,
        "reference_points_px": points[:, None].expand(-1, 5, -1, -1).clone(),
        "geometry81": torch.rand(1, 81),
    }
    with torch.no_grad():
        prediction = model(**inputs)
    assert prediction["output"].shape == (1, 3, 32, 40)
    assert torch.equal(prediction["output"], prediction["base_output"])
    assert torch.count_nonzero(prediction["detail_residual"]) == 0


def test_v4f_only_unfreezes_late_rgb_reference_and_detail_paths() -> None:
    structure = LowerFaceStructureV4(
        LowerFaceStructureV4Config(image_height=32, image_width=40, base_channels=8)
    )
    texture = LowerFaceTextureV4(
        structure,
        LowerFaceTextureV4Config(
            image_height=32, image_width=40, base_channels=8, reference_count=5
        ),
    )
    detail = LowerFaceIdentityDetailV4E(
        texture, LowerFaceIdentityDetailV4EConfig(base_channels=8)
    )
    model = LowerFaceJointDetailV4F(detail)
    trainable = model.trainable_module_names()
    assert any(name.startswith("texture.reference_encoder") for name in trainable)
    assert any(name.startswith("texture.decode1") for name in trainable)
    assert any(name.startswith("texture.decode0") for name in trainable)
    assert any(name.startswith("texture.output_head") for name in trainable)
    assert any(name.startswith("enc0") for name in trainable)
    assert not any(name.startswith("texture.structure") for name in trainable)
    assert not any(name.startswith("texture.source_encoder") for name in trainable)
    assert not any(name.startswith("texture.condition_encoder") for name in trainable)
    assert not any(name.startswith("texture.fuse3") for name in trainable)
    assert not any(name.startswith("texture.decode2") for name in trainable)


def test_v4f_routes_gradients_to_late_decoder_but_not_structure() -> None:
    structure = LowerFaceStructureV4(
        LowerFaceStructureV4Config(image_height=32, image_width=40, base_channels=8)
    )
    texture = LowerFaceTextureV4(
        structure,
        LowerFaceTextureV4Config(
            image_height=32, image_width=40, base_channels=8, reference_count=5
        ),
    )
    model = LowerFaceJointDetailV4F(
        LowerFaceIdentityDetailV4E(
            texture, LowerFaceIdentityDetailV4EConfig(base_channels=8)
        )
    ).train()
    points = torch.rand(2, 93, 2)
    points[..., 0] *= 39
    points[..., 1] *= 31
    prediction = model(
        source_rgb=torch.rand(2, 3, 32, 40),
        source_masked=torch.rand(2, 3, 32, 40),
        references_rgb=torch.rand(2, 5, 3, 32, 40),
        target_points_px=points,
        reference_points_px=points[:, None].expand(-1, 5, -1, -1).clone(),
        geometry81=torch.rand(2, 81),
    )
    prediction["output"].mean().backward()
    assert model.texture.output_head.weight.grad is not None
    assert model.texture.decode0.body[0].weight.grad is not None
    assert model.texture.structure.enc0.body[0].weight.grad is None
