from __future__ import annotations

import importlib
import importlib.util

import pytest
import torch
from torch.utils.data import Dataset


def _module(name: str):
    qualified = f"lower_face_generator_v2.{name}"
    assert importlib.util.find_spec(qualified) is not None, f"missing Task 8e module: {qualified}"
    return importlib.import_module(qualified)


class _AuthorityFixture(Dataset):
    def __init__(self, pairs_per_domain: int) -> None:
        generator = torch.Generator().manual_seed(523)
        self.samples = []
        for domain_index, domain in enumerate(("hdtf", "voxceleb2")):
            for index in range(pairs_per_domain):
                geometry = torch.randn(17, 80, generator=generator)
                audio = torch.zeros(17, 768)
                audio[:, :80] = geometry + domain_index * 0.01
                temporal = audio.roll(5 + index % 3, dims=0)
                cross = -audio
                self.samples.append({
                    "matched_audio": audio,
                    "matched_geometry_sequence": geometry,
                    "center_geometry81": torch.zeros(81),
                    "temporal_audio": temporal,
                    "temporal_geometry_sequence": geometry.roll(5, dims=0),
                    "cross_audio": cross,
                    "cross_geometry_sequence": -geometry,
                    "order_audio": audio.flip(0),
                    "geometry_swap_sequence": -geometry,
                    "domain": domain,
                    "sample_id": f"{domain}-{index}",
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]


def test_scoring_and_evaluation_are_finite_and_byte_deterministic() -> None:
    model_module = _module("audio_authority_model_v2")
    training = _module("audio_authority_training_v2")
    torch.manual_seed(1701)
    model = model_module.SequenceAuthorityScorerV2()
    dataset = _AuthorityFixture(4)

    first = training.evaluate_authority_v2(model, dataset, device=torch.device("cpu"), batch_size=4)
    second = training.evaluate_authority_v2(model, dataset, device=torch.device("cpu"), batch_size=4)

    assert first == second
    assert {metric.domain for metric in first} == {"hdtf", "voxceleb2"}
    assert all(metric.pair_count == 4 for metric in first)
    assert all(torch.isfinite(torch.tensor((
        metric.matched_mean, metric.temporal_mean, metric.cross_mean,
        metric.order_mean, metric.swap_mean, metric.win_rate, metric.aggregate_margin,
    ), dtype=torch.float64)).all() for metric in first)


def test_one_epoch_seed_training_returns_bound_repeatable_candidate() -> None:
    training = _module("audio_authority_training_v2")
    train = _AuthorityFixture(8)
    val = _AuthorityFixture(4)
    config = training.SeedTrainingConfigV2(
        device="cpu", model_seed=1701, epochs=1, batch_size=4, learning_rate=0.01
    )

    result = training.train_seed_authority_v2(train, val, config)

    assert result.model_seed == 1701
    assert result.fixed_val_repeat_equal is True
    assert len(result.history) == 1
    assert all(torch.isfinite(value).all() for value in result.model_state.values())


@pytest.mark.parametrize(
    "config",
    (
        lambda training: training.SeedTrainingConfigV2("cpu", 999, 1, 4, 0.01),
        lambda training: training.SeedTrainingConfigV2("cpu", 1701, 0, 4, 0.01),
        lambda training: training.SeedTrainingConfigV2("cpu", 1701, 1, 0, 0.01),
    ),
)
def test_training_rejects_unregistered_seed_and_empty_schedule(config) -> None:
    training = _module("audio_authority_training_v2")
    with pytest.raises(training.AuthorityTrainingV2Error):
        training.train_seed_authority_v2(
            _AuthorityFixture(2), _AuthorityFixture(2), config(training)
        )
