from __future__ import annotations

import importlib
import importlib.util

import pytest
import torch
from torch import nn


def _module():
    qualified = "lower_face_generator_v2.audio_authority_model_v3"
    assert importlib.util.find_spec(qualified) is not None, (
        "missing Task 8h typed v3 scorer: "
        "lower_face_audio_authority_scorer_v3_token_local_alignment17"
    )
    return importlib.import_module(qualified)


def test_exact_token_local_graph_shapes_parameters_and_gradients() -> None:
    module = _module()
    torch.manual_seed(1701)
    model = module.SequenceAuthorityScorerV3()
    first_state = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    torch.manual_seed(1701)
    repeated_model = module.SequenceAuthorityScorerV3()
    audio = torch.randn(3, 17, 768, requires_grad=True)
    geometry = torch.randn(3, 17, 80, requires_grad=True)

    distance = model(audio, geometry, diagnostic_geometry81=torch.randn(3, 81))
    distance.sum().backward()

    assert model.architecture_id == (
        "lower_face_audio_authority_scorer_v3_token_local_alignment17"
    )
    assert tuple(model._modules) == (
        "audio_projection",
        "geometry_projection",
        "audio_norm",
        "geometry_norm",
        "audio_temporal",
        "geometry_temporal",
    )
    assert type(model.audio_projection) is nn.Linear
    assert (model.audio_projection.in_features, model.audio_projection.out_features) == (
        768,
        96,
    )
    assert type(model.geometry_projection) is nn.Linear
    assert (
        model.geometry_projection.in_features,
        model.geometry_projection.out_features,
    ) == (80, 96)
    assert type(model.audio_norm) is nn.LayerNorm
    assert model.audio_norm.normalized_shape == (96,)
    assert type(model.geometry_norm) is nn.LayerNorm
    assert model.geometry_norm.normalized_shape == (96,)
    assert type(model.audio_temporal) is nn.Conv1d
    assert type(model.geometry_temporal) is nn.Conv1d
    for temporal in (model.audio_temporal, model.geometry_temporal):
        assert (temporal.in_channels, temporal.out_channels) == (96, 96)
        assert temporal.kernel_size == (3,)
        assert temporal.padding == (1,)
        assert temporal.groups == 96
    assert tuple(model.shift_logits.shape) == (3,)
    assert module.LOCAL_ALIGNMENT_OFFSETS_V3 == (-1, 0, 1)
    assert distance.shape == (3,)
    assert sum(parameter.numel() for parameter in model.parameters()) == 82_755
    assert sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    ) == 331_020
    assert all(
        torch.equal(first_state[name], value)
        for name, value in repeated_model.state_dict().items()
    )
    assert audio.grad is not None and torch.isfinite(audio.grad).all()
    assert geometry.grad is not None and torch.isfinite(geometry.grad).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_crafted_order_controls_change_distance_and_repeat_is_exact() -> None:
    module = _module()
    torch.manual_seed(1701)
    model = module.SequenceAuthorityScorerV3()
    token = torch.arange(17, dtype=torch.float32).reshape(1, 17, 1)
    audio = torch.sin(token * 0.37 + torch.arange(768).reshape(1, 1, 768) * 0.01)
    geometry = torch.cos(
        token * 0.23 + torch.arange(80).reshape(1, 1, 80) * 0.03
    )
    permutation = torch.randperm(17, generator=torch.Generator().manual_seed(99173))

    matched = model(audio, geometry)
    repeated = model(audio, geometry)
    changed = torch.stack(
        (
            model(audio.flip(1), geometry),
            model(audio[:, permutation], geometry),
            model(audio.roll(1, 1), geometry),
        )
    )

    assert torch.equal(matched, repeated)
    assert torch.all(torch.abs(changed.flatten() - matched.item()) > 1e-6)


@pytest.mark.parametrize(
    "architecture_id",
    (
        "lower_face_audio_authority_scorer_v1",
        "lower_face_audio_authority_scorer_v2_geometry17_wav2vec17",
        "lower_face_audio_authority_scorer_v3_token_local_alignment16",
    ),
)
def test_wrong_architecture_ids_fail_closed(architecture_id: str) -> None:
    module = _module()
    with pytest.raises(module.AuthorityInputErrorV3, match="architecture_id"):
        module.SequenceAuthorityScorerV3(architecture_id=architecture_id)


@pytest.mark.parametrize(
    ("audio", "geometry", "diagnostic"),
    (
        (torch.randn(2, 16, 768), torch.randn(2, 17, 80), None),
        (torch.randn(2, 17, 767), torch.randn(2, 17, 80), None),
        (torch.randn(2, 17, 768), torch.randn(2, 16, 80), None),
        (torch.randn(2, 17, 768), torch.randn(2, 17, 81), None),
        (torch.randn(2, 17, 768), torch.randn(2, 17, 80), torch.randn(2, 80)),
        (torch.tensor(float("nan")).expand(2, 17, 768), torch.randn(2, 17, 80), None),
        (torch.randn(2, 17, 768), torch.tensor(float("inf")).expand(2, 17, 80), None),
        (torch.randn(2, 17, 768), torch.randn(2, 17, 80), torch.tensor(float("nan")).expand(2, 81)),
        ("unsafe", torch.randn(2, 17, 80), None),
        (torch.randn(2, 17, 768), {"unsafe": True}, None),
    ),
)
def test_shape_nonfinite_and_unsafe_inputs_fail_closed(
    audio: torch.Tensor, geometry: torch.Tensor, diagnostic: torch.Tensor | None
) -> None:
    module = _module()
    with pytest.raises(module.AuthorityInputErrorV3):
        module.SequenceAuthorityScorerV3()(
            audio, geometry, diagnostic_geometry81=diagnostic
        )


def test_diagnostic_cannot_substitute_for_or_influence_geometry() -> None:
    module = _module()
    model = module.SequenceAuthorityScorerV3()
    audio = torch.randn(2, 17, 768)
    geometry = torch.randn(2, 17, 80)

    without_diagnostic = model(audio, geometry)
    with_diagnostic = model(audio, geometry, diagnostic_geometry81=torch.randn(2, 81))

    assert torch.equal(without_diagnostic, with_diagnostic)
    with pytest.raises(module.AuthorityInputErrorV3):
        model(audio, torch.randn(2, 81), diagnostic_geometry81=torch.randn(2, 81))


def test_v2_state_keys_fail_strict_v3_loading() -> None:
    module = _module()
    v2 = importlib.import_module(
        "lower_face_generator_v2.audio_authority_model_v2"
    ).SequenceAuthorityScorerV2()
    with pytest.raises(RuntimeError, match="Missing key|Unexpected key"):
        module.SequenceAuthorityScorerV3().load_state_dict(v2.state_dict(), strict=True)


def test_ranking_loss_preserves_margin_weights_and_finite_boundary() -> None:
    module = _module()
    distances = module.AuthorityDistancesV3(
        matched=torch.tensor([0.1, 0.2]),
        temporal=torch.tensor([0.3, 0.1]),
        cross=torch.tensor([0.4, 0.2]),
        order=torch.tensor([0.2, 0.3]),
        swap=torch.tensor([0.5, 0.1]),
    )

    first = module.authority_ranking_loss_v3(distances)
    second = module.authority_ranking_loss_v3(distances)
    expected = (
        torch.relu(torch.tensor(0.15) + distances.matched - distances.temporal).mean()
        + torch.relu(
            torch.tensor(0.15) + distances.matched - distances.cross
        ).mean()
        + 0.25
        * torch.relu(
            torch.tensor(0.15) + distances.matched - distances.order
        ).mean()
        + 0.25
        * torch.relu(
            torch.tensor(0.15) + distances.matched - distances.swap
        ).mean()
    )
    nonfinite = module.AuthorityDistancesV3(
        matched=torch.tensor([float("nan")]),
        temporal=torch.tensor([0.3]),
        cross=torch.tensor([0.4]),
        order=torch.tensor([0.2]),
        swap=torch.tensor([0.5]),
    )

    assert module.RANKING_MARGIN_V3 == 0.15
    assert torch.equal(first, second)
    assert torch.allclose(first, expected)
    with pytest.raises(module.AuthorityInputErrorV3, match="finite"):
        module.authority_ranking_loss_v3(nonfinite)
