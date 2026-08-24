from __future__ import annotations

import torch
import torch.nn as nn

from lower_face_generator_v2.authority_v4h import (
    LowerFaceAuthorityV4H,
    LowerFaceAuthorityV4HConfig,
)


class Base(nn.Module):
    def forward(self, **inputs):
        source = inputs["source_rgb"]
        batch, _, height, width = source.shape
        edit = source.new_ones(batch, 1, height, width) * 0.7
        completion = source.new_ones(source.shape) * 0.4
        structure = {
            "lip_oral": edit,
            "motion": edit,
            "edit": edit,
            "confidence": edit,
            "geometry_fields": source.new_zeros(batch, 7, height, width),
        }
        output = source * (1 - edit) + completion * edit
        return {
            "output": output,
            "completion": completion,
            "aligned_reference_rgb": completion,
            "structure": structure,
        }


def inputs() -> dict[str, torch.Tensor]:
    return {
        "source_rgb": torch.rand(2, 3, 32, 40),
        "source_masked": torch.rand(2, 3, 32, 40),
        "references_rgb": torch.rand(2, 5, 3, 32, 40),
        "target_points_px": torch.rand(2, 93, 2),
        "reference_points_px": torch.rand(2, 5, 93, 2),
        "geometry81": torch.rand(2, 81),
    }


def test_zero_initialized_adapter_exactly_preserves_base() -> None:
    model = LowerFaceAuthorityV4H(Base(), LowerFaceAuthorityV4HConfig(base_channels=4))
    prediction = model(**inputs())
    assert torch.equal(prediction["output"], prediction["base_output"])
    assert torch.count_nonzero(prediction["authority_residual"]) == 0


def test_only_authority_adapter_is_trainable() -> None:
    model = LowerFaceAuthorityV4H(Base(), LowerFaceAuthorityV4HConfig(base_channels=4))
    assert all(not parameter.requires_grad for parameter in model.base_model.parameters())
    assert any(parameter.requires_grad for name, parameter in model.named_parameters() if not name.startswith("base_model."))


def test_authority_output_contract() -> None:
    model = LowerFaceAuthorityV4H(Base(), LowerFaceAuthorityV4HConfig(base_channels=4))
    prediction = model(**inputs())
    assert prediction["output"].shape == (2, 3, 32, 40)
    assert prediction["authority_gate"].shape == (2, 1, 32, 40)
    assert prediction["authority_residual"].shape == (2, 3, 32, 40)
    assert prediction["teeth_gate"].shape == (2, 1, 32, 40)
    assert torch.count_nonzero(prediction["teeth_residual"]) == 0
