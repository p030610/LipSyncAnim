from __future__ import annotations

import copy

import pytest
import torch

from lower_face_generator_v2.contract_lnet_v1 import ARCHITECTURE_ID, LNetV1ContractError
from lower_face_generator_v2.lnet_v1 import LowerFaceLNetV1, LowerFaceLNetV1Config


def _inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(20260821)
    batch, references, height, width = 1, 5, 256, 320
    source = torch.rand(batch, 3, height, width)
    edit = torch.zeros(batch, 1, height, width)
    direct = torch.zeros_like(edit)
    transition = torch.zeros_like(edit)
    edit[:, :, 112:232, 52:268] = 1
    direct[:, :, 142:190, 116:204] = 1
    transition[:, :, 132:204, 100:220] = 1
    transition *= 1 - direct
    reference = edit * (1 - direct) * (1 - transition)
    nose = torch.zeros_like(edit)
    nose[:, :, 112:132, 140:180] = 1
    points = torch.rand(batch, 93, 2)
    points[..., 0] = points[..., 0] * 180 + 70
    points[..., 1] = points[..., 1] * 100 + 120
    return {
        "source_rgb": source,
        "source_masked": source * (1 - edit),
        "references_rgb": torch.rand(batch, references, 3, height, width),
        "references_skin_rgb": torch.rand(batch, references, 3, height, width),
        "target_points_px": points,
        "reference_points_px": points[:, None].repeat(1, references, 1, 1),
        "geometry81": torch.rand(batch, 81),
        "source_lip_support_mask": direct.clone(),
        "target_lip_support_mask": direct.clone(),
        "direct_rgb_ownership_mask": direct,
        "safe_reference_skin_mask": reference,
        "mouth_skin_transition_mask": transition,
        "edit_union_mask": edit,
        "alpha_target_mask": edit * (1 - nose),
        "nose_exclusion_mask": nose,
        "audio_window": torch.rand(batch, 17, 768),
    }


@pytest.fixture(scope="module")
def model() -> LowerFaceLNetV1:
    torch.manual_seed(523)
    return LowerFaceLNetV1(LowerFaceLNetV1Config(base_channels=4)).eval()


def test_contract_and_default_parameter_budget_are_current() -> None:
    model = LowerFaceLNetV1()

    assert model.architecture_id == ARCHITECTURE_ID
    assert model.diagnostics()["architecture_id"] == ARCHITECTURE_ID
    assert model.diagnostics()["cross_attention_resolution"] == (16, 20)
    assert model.diagnostics()["ffc_residual_blocks"] == 4
    assert sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) <= 30_000_000


def test_model_rejects_malformed_audio_and_mask_via_shared_contract(
    model: LowerFaceLNetV1,
) -> None:
    bad_audio = _inputs()
    bad_audio["audio_window"] = torch.zeros(1, 16, 768)
    with pytest.raises(LNetV1ContractError, match=r"audio_window must have shape \[B, 17, 768\]"):
        model(**bad_audio)

    nonfinite_audio = _inputs()
    nonfinite_audio["audio_window"].flatten()[0] = float("nan")
    with pytest.raises(LNetV1ContractError, match=r"audio_window must contain only finite values"):
        model(**nonfinite_audio)

    bad_mask = _inputs()
    bad_mask["alpha_target_mask"] = torch.zeros(1, 1, 255, 320)
    with pytest.raises(LNetV1ContractError, match=r"alpha_target_mask must have shape \[B, 1, 256, 320\]"):
        model(**bad_mask)

    bad_ownership = _inputs()
    bad_ownership["direct_rgb_ownership_mask"][..., 142:190, 116:204] = 1.0005
    with pytest.raises(
        LNetV1ContractError,
        match=r"direct_rgb_ownership_mask must have values in \[0, 1\]",
    ):
        model(**bad_ownership)


def test_cpu_forward_backward_has_finite_gradients() -> None:
    model = LowerFaceLNetV1(LowerFaceLNetV1Config(base_channels=4)).train()
    prediction = model(**_inputs())

    for name in (
        "direct_mouth_rgb",
        "reference_skin_rgb",
        "transition_rgb",
        "completed_lower_face",
        "final_output",
        "output",
    ):
        assert prediction[name].shape == (1, 3, 256, 320)
    assert prediction["alpha"].shape == (1, 1, 256, 320)
    loss = prediction["final_output"].mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_audio_disabled_is_exact_and_authority_is_audio_independent(
    model: LowerFaceLNetV1,
) -> None:
    inputs = _inputs()
    changed = copy.copy(inputs)
    changed["audio_window"] = torch.flip(inputs["audio_window"], dims=(1,)) * 2
    with torch.no_grad():
        first = model(**inputs, audio_enabled=False)
        second = model(**changed, audio_enabled=False)
        enabled = model(**changed, audio_enabled=True)

    torch.testing.assert_close(first["final_output"], second["final_output"], rtol=0, atol=0)
    assert not torch.equal(first["final_output"], enabled["final_output"])
    for name in ("alpha", "target_points_px", "spatial_raster", "ownership"):
        torch.testing.assert_close(first[name], enabled[name], rtol=0, atol=0)


def test_eval_reference_permutation_is_invariant(model: LowerFaceLNetV1) -> None:
    inputs = _inputs()
    permutation = torch.tensor([3, 0, 4, 1, 2])
    changed = copy.copy(inputs)
    for name in ("references_rgb", "references_skin_rgb", "reference_points_px"):
        changed[name] = inputs[name][:, permutation]
    with torch.no_grad():
        first = model(**inputs)
        second = model(**changed)

    assert (first["final_output"] - second["final_output"]).abs().max().item() <= 1e-6


def test_ownership_and_exact_source_preservation(model: LowerFaceLNetV1) -> None:
    inputs = _inputs()
    with torch.no_grad():
        prediction = model(**inputs)

    owners = prediction["ownership"]
    partition = owners.sum(dim=1, keepdim=True)
    edit = inputs["edit_union_mask"]
    assert torch.count_nonzero(partition > 1).item() == 0
    assert torch.count_nonzero((edit > 0.5) & (partition == 0)).item() == 0
    exact = (prediction["alpha"] == 0).expand_as(prediction["final_output"])
    assert torch.equal(prediction["final_output"][exact], inputs["source_rgb"][exact])
    nose = inputs["nose_exclusion_mask"].expand_as(prediction["final_output"]) > 0.5
    assert torch.equal(prediction["final_output"][nose], inputs["source_rgb"][nose])


def test_full_reference_mouth_never_enters_spatial_path(model: LowerFaceLNetV1) -> None:
    inputs = _inputs()
    changed = copy.copy(inputs)
    changed["references_rgb"] = inputs["references_rgb"].clone()
    changed["references_rgb"][:, :, :, 132:204, 100:220] = 1
    with torch.no_grad():
        first = model(**inputs)
        second = model(**changed)

    torch.testing.assert_close(
        first["spatial_reference_bottleneck"],
        second["spatial_reference_bottleneck"],
        rtol=0,
        atol=0,
    )
