from __future__ import annotations

import torch
import torch.nn as nn

from lower_face_generator_v2.temporal_authority_v4k import (
    LowerFaceTemporalAuthorityV4K,
    LowerFaceTemporalAuthorityV4KConfig,
)


class Base(nn.Module):
    def forward(self, **inputs):
        source = inputs["source_rgb"]
        return {"output": source + 0.01, "audio_residual": source * 0, "audio_code": source.new_zeros(len(source), 8)}


def test_single_frame_path_is_exact_frozen_delegate() -> None:
    model = LowerFaceTemporalAuthorityV4K(
        Base(), LowerFaceTemporalAuthorityV4KConfig(audio_code_dim=8, audio_map_channels=4, base_channels=4)
    )
    source = torch.rand(2, 3, 16, 20)
    prediction = model(source_rgb=source)
    assert torch.equal(prediction["output"], source + 0.01)
    assert not any(parameter.requires_grad for parameter in model.base_model.parameters())


def test_zero_initialized_sequence_adapter_preserves_r7c_output() -> None:
    model = LowerFaceTemporalAuthorityV4K(
        Base(), LowerFaceTemporalAuthorityV4KConfig(audio_code_dim=8, audio_map_channels=4, base_channels=4)
    ).eval()
    source = torch.rand(1, 4, 3, 16, 20) * 0.9
    baseline = {
        "output": source + 0.01,
        "audio_residual": torch.zeros_like(source),
        "audio_code": torch.rand(1, 4, 8),
    }
    mask = torch.ones(1, 4, 1, 16, 20)
    prediction = model.refine_sequence(baseline, source, mask, mask, mask)
    assert torch.equal(prediction["output"], baseline["output"])
    assert prediction["temporal_residual"].shape == source.shape


def test_temporal_blocks_mix_neighbor_frames_after_nonzero_head() -> None:
    model = LowerFaceTemporalAuthorityV4K(
        Base(), LowerFaceTemporalAuthorityV4KConfig(audio_code_dim=8, audio_map_channels=4, base_channels=4)
    ).eval()
    nn.init.normal_(model.head.weight, std=0.02)
    source = torch.zeros(1, 4, 3, 16, 20)
    baseline = {
        "output": source.clone(), "audio_residual": source.clone(),
        "audio_code": torch.zeros(1, 4, 8),
    }
    baseline["audio_code"][:, 1] = 1
    mask = torch.ones(1, 4, 1, 16, 20)
    prediction = model.refine_sequence(baseline, source, mask, mask, mask)["output"]
    assert torch.count_nonzero(prediction[:, 0]) > 0
    assert not torch.equal(prediction[:, 0], prediction[:, 3])
