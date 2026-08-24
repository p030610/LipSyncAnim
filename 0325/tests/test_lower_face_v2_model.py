import torch
import torch.nn.functional as F

from lower_face_generator.geometry import LOWER_FACE_POINT_COUNT
from lower_face_generator_v2 import (
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
    TemporalLowerFaceConfig,
    TemporalLowerFaceGeneratorV2,
    lower_face_generator_v2_loss,
)


def _batch(batch_size: int = 1, references: int = 5) -> dict[str, torch.Tensor]:
    height, width = 64, 80
    source = torch.rand(batch_size, 3, height, width)
    edit = torch.zeros(batch_size, 1, height, width)
    edit[..., 18:60, 8:72] = 1
    core = torch.zeros_like(edit)
    core[..., 22:57, 12:68] = 1
    ring = (edit - core).clamp_min(0)
    lip = torch.zeros_like(edit)
    lip[..., 28:42, 28:52] = 1
    motion = (edit - lip).clamp_min(0)
    nose = torch.zeros_like(edit)
    points = torch.zeros(batch_size, LOWER_FACE_POINT_COUNT, 2)
    points[..., 0] = torch.linspace(12, 68, LOWER_FACE_POINT_COUNT)
    points[..., 1] = torch.linspace(20, 57, LOWER_FACE_POINT_COUNT)
    return {
        "source_rgb": source,
        "source_masked": source * (1 - edit),
        "target_rgb": torch.rand_like(source),
        "references_rgb": torch.rand(batch_size, references, 3, height, width),
        "source_points_px": points,
        "target_points_px": points + 0.5,
        "source_geometry_xyz": torch.randn(batch_size, LOWER_FACE_POINT_COUNT, 3) * 0.1,
        "target_geometry_xyz": torch.randn(batch_size, LOWER_FACE_POINT_COUNT, 3) * 0.1,
        "reference_geometry_xyz": torch.randn(batch_size, references, LOWER_FACE_POINT_COUNT, 3) * 0.1,
        "geometry81": torch.randn(batch_size, 81) * 0.1,
        "reference_geometry81": torch.randn(batch_size, references, 81) * 0.1,
        "projection19": torch.randn(batch_size, 19) * 0.1,
        "pose6": torch.randn(batch_size, 6) * 0.1,
        "edit_mask": edit,
        "inpaint_core_mask": core,
        "lip_oral_mask": lip,
        "motion_mask": motion,
        "ring_mask": ring,
        "nose_exclusion_mask": nose,
        "alpha_core_mask": core.clone(),
    }


def test_v2_renderer_forward_backward_and_exact_exterior() -> None:
    batch = _batch()
    model = LowerFaceGeneratorV2(
        LowerFaceGeneratorV2Config(image_height=64, image_width=80, base_channels=8)
    )
    prediction = model(**{key: value for key, value in batch.items() if key != "target_rgb" and key != "lip_oral_mask"})
    loss, metrics = lower_face_generator_v2_loss(prediction, batch)
    loss.backward()

    assert prediction["output"].shape == (1, 3, 64, 80)
    assert prediction["reference_weights"].shape == (1, 5)
    torch.testing.assert_close(prediction["reference_weights"].sum(dim=1), torch.ones(1))
    outside = (batch["edit_mask"] == 0).expand_as(batch["source_rgb"])
    assert torch.equal(prediction["output"][outside], batch["source_rgb"][outside])
    assert all(torch.isfinite(value) for value in metrics.values())
    assert model.output_head.weight.grad is not None


def test_v2_renderer_parameter_count_is_reportable() -> None:
    model = LowerFaceGeneratorV2(LowerFaceGeneratorV2Config(base_channels=16))
    parameters = sum(value.numel() for value in model.parameters())
    assert 1_000_000 < parameters < 100_000_000


def test_upper_overlap_uses_deterministic_distance_alpha() -> None:
    batch = _batch()
    overlap = torch.zeros_like(batch["edit_mask"])
    overlap[..., 18:24, 18:62] = 1
    target = torch.zeros_like(overlap)
    target[..., 18:24, 18:62] = torch.linspace(0, 1, 6).view(1, 1, 6, 1)
    batch["upper_overlap_mask"] = overlap
    batch["upper_alpha_target_mask"] = target
    model = LowerFaceGeneratorV2(
        LowerFaceGeneratorV2Config(image_height=64, image_width=80, base_channels=8)
    )
    excluded = {"target_rgb", "lip_oral_mask"}
    prediction = model(**{key: value for key, value in batch.items() if key not in excluded})
    selected = overlap > 0
    torch.testing.assert_close(prediction["alpha"][selected], target[selected])


def test_v2_renderer_checkpoint_round_trip(tmp_path) -> None:
    config = LowerFaceGeneratorV2Config(image_height=64, image_width=80, base_channels=8)
    model = LowerFaceGeneratorV2(config)
    path = tmp_path / "checkpoint.pth"
    torch.save({"architecture": model.architecture_version, "config": config.__dict__, "model": model.state_dict()}, path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    restored = LowerFaceGeneratorV2(LowerFaceGeneratorV2Config(**payload["config"]))
    restored.load_state_dict(payload["model"])
    for expected, actual in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(expected, actual)


def test_boundary_corrector_is_local_and_protects_lips() -> None:
    batch = _batch()
    overlap = torch.zeros_like(batch["edit_mask"])
    overlap[..., 18:30, 8:72] = 1
    target = torch.zeros_like(overlap)
    target[..., 18:30, 8:72] = torch.linspace(0, 1, 12).view(1, 1, 12, 1)
    batch["upper_overlap_mask"] = overlap
    batch["upper_alpha_target_mask"] = target
    model = LowerFaceGeneratorV2(
        LowerFaceGeneratorV2Config(
            image_height=64,
            image_width=80,
            base_channels=8,
            boundary_low_frequency_correction=True,
        )
    )
    excluded = {"target_rgb"}
    prediction = model(**{key: value for key, value in batch.items() if key not in excluded})
    support = prediction["boundary_correction_support"]
    assert torch.count_nonzero(support * (1.0 - overlap)) == 0
    protected = F.max_pool2d(batch["lip_oral_mask"], 7, stride=1, padding=3) > 0
    assert torch.count_nonzero(support[protected]) == 0
    outside = (batch["edit_mask"] == 0).expand_as(batch["source_rgb"])
    assert torch.equal(prediction["output"][outside], batch["source_rgb"][outside])


def test_temporal_adapter_starts_as_exact_frame_renderer_and_preserves_exterior() -> None:
    frames = 4
    batch = _batch()
    sequence = {
        key: value[:, None].expand(-1, frames, *value.shape[1:]).clone()
        for key, value in batch.items()
        if key != "target_rgb"
    }
    frame = LowerFaceGeneratorV2(
        LowerFaceGeneratorV2Config(image_height=64, image_width=80, base_channels=8)
    )
    model = TemporalLowerFaceGeneratorV2(
        frame,
        TemporalLowerFaceConfig(sequence_length=frames, temporal_channels=8),
    )
    prediction = model(**sequence)
    torch.testing.assert_close(prediction["output"], prediction["base_output"])
    assert torch.count_nonzero(prediction["temporal_flow"]) == 0
    assert torch.count_nonzero(prediction["temporal_rgb_correction"]) == 0
    assert torch.count_nonzero(prediction["temporal_alpha_correction"]) == 0
    outside = (sequence["edit_mask"] == 0).expand_as(sequence["source_rgb"])
    assert torch.equal(prediction["output"][outside], sequence["source_rgb"][outside])
