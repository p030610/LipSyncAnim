import torch

from lower_face_generator.geometry import LOWER_FACE_POINT_COUNT
from lower_face_generator_v2 import (
    LowerFaceStructureV4,
    LowerFaceStructureV4Config,
    lower_face_structure_v4_loss,
)


def _batch(batch: int = 2) -> dict[str, torch.Tensor]:
    height, width = 64, 80
    points = torch.zeros(batch, LOWER_FACE_POINT_COUNT, 2)
    points[..., 0] = torch.linspace(15, 65, LOWER_FACE_POINT_COUNT)
    points[..., 1] = torch.linspace(22, 55, LOWER_FACE_POINT_COUNT)
    points[1, :40, 1] += 5
    lip = torch.zeros(batch, 1, height, width)
    lip[0, :, 28:40, 28:52] = 1
    lip[1, :, 30:47, 27:53] = 1
    motion = torch.zeros_like(lip); motion[..., 22:58, 12:68] = 1; motion *= 1-lip
    edit = torch.zeros_like(lip); edit[..., 18:61, 8:72] = 1
    geometry81 = torch.randn(batch, 81) * 0.1
    geometry81[:, 80] = torch.tensor([0.0, 1.0])
    return {"target_points_px": points, "geometry81": geometry81, "lip_oral_mask": lip, "motion_mask": motion, "edit_mask": edit}


def test_v4_structure_is_geometry_only_and_trainable() -> None:
    batch = _batch()
    model = LowerFaceStructureV4(LowerFaceStructureV4Config(64, 80, 8))
    prediction = model(target_points_px=batch["target_points_px"], geometry81=batch["geometry81"])
    loss, metrics = lower_face_structure_v4_loss(prediction, batch)
    loss.backward()
    assert prediction["lip_oral"].shape == (2, 1, 64, 80)
    assert model.head.weight.grad is not None
    assert all(torch.isfinite(value) for value in metrics.values())
    assert not hasattr(model, "source_encoder")
    assert not hasattr(model, "reference_encoder")


def test_v4_geometry_fields_change_with_counterfactual_lips() -> None:
    batch = _batch()
    model = LowerFaceStructureV4(LowerFaceStructureV4Config(64, 80, 8))
    fields, _ = model.geometry_fields(batch["target_points_px"], batch["geometry81"][:, 80:81])
    assert not torch.equal(fields[0], fields[1])
    assert fields[0, -1].max() == 0
    assert fields[1, -1].min() == 1


def test_v4_structure_checkpoint_round_trip(tmp_path) -> None:
    config = LowerFaceStructureV4Config(64, 80, 8)
    model = LowerFaceStructureV4(config)
    path = tmp_path / "v4.pth"
    torch.save({"architecture": model.architecture_version, "config": config.__dict__, "model": model.state_dict()}, path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    restored = LowerFaceStructureV4(LowerFaceStructureV4Config(**payload["config"]))
    restored.load_state_dict(payload["model"])
    for expected, actual in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(expected, actual)
