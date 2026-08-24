from __future__ import annotations

import torch
import torch.nn as nn

from lower_face_generator_v2.audio_authority_v4i import (
    LowerFaceAudioAuthorityV4I,
    LowerFaceAudioAuthorityV4IConfig,
    TemporalAudioEncoderV4I,
)


class Base(nn.Module):
    def forward(self, **inputs):
        source = inputs["source_rgb"]
        batch, _, height, width = source.shape
        edit = source.new_ones(batch, 1, height, width) * 0.7
        completion = source.new_ones(source.shape) * 0.4
        structure = {
            "lip_oral": edit, "motion": edit, "edit": edit, "confidence": edit,
            "geometry_fields": source.new_zeros(batch, 7, height, width),
        }
        output = source * (1 - edit) + completion * edit
        return {
            "output": output, "completion": completion,
            "aligned_reference_rgb": completion, "structure": structure,
        }


def values() -> dict[str, torch.Tensor]:
    return {
        "source_rgb": torch.rand(2, 3, 32, 40),
        "source_masked": torch.rand(2, 3, 32, 40),
        "references_rgb": torch.rand(2, 5, 3, 32, 40),
        "target_points_px": torch.rand(2, 93, 2),
        "reference_points_px": torch.rand(2, 5, 93, 2),
        "geometry81": torch.rand(2, 81),
        "audio_window": torch.rand(2, 17, 768),
    }


def test_temporal_encoder_contract_and_order_sensitivity() -> None:
    config = LowerFaceAudioAuthorityV4IConfig(audio_channels=16, base_channels=4)
    encoder = TemporalAudioEncoderV4I(config).eval()
    audio = torch.rand(2, 17, 768)
    encoded = encoder(audio)
    reversed_encoded = encoder(audio.flip(1))
    assert encoded.shape == (2, 16)
    assert not torch.allclose(encoded, reversed_encoded)


def test_zero_initialized_audio_adapter_preserves_r7b_output() -> None:
    config = LowerFaceAudioAuthorityV4IConfig(audio_channels=16, base_channels=4)
    model = LowerFaceAudioAuthorityV4I(Base(), config).eval()
    prediction = model(**values())
    assert torch.equal(prediction["output"], prediction["base_output"])
    assert torch.count_nonzero(prediction["audio_residual"]) == 0
    assert prediction["audio_code"].shape == (2, 8)


def test_missing_audio_uses_neutral_window_for_geometry_audit() -> None:
    config = LowerFaceAudioAuthorityV4IConfig(audio_channels=16, base_channels=4)
    model = LowerFaceAudioAuthorityV4I(Base(), config).eval()
    inputs = values()
    inputs.pop("audio_window")
    prediction = model(**inputs)
    assert prediction["output"].shape == (2, 3, 32, 40)
    assert torch.equal(prediction["output"], prediction["base_output"])
    assert torch.count_nonzero(prediction["audio_residual"]) == 0
