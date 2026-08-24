from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import Dataset


def _module(name: str):
    qualified = f"lower_face_generator_v2.{name}"
    assert importlib.util.find_spec(qualified) is not None, (
        f"missing Task 8k v3 trainer contract: {qualified}"
    )
    return importlib.import_module(qualified)


class _AuthorityFixture(Dataset[dict[str, torch.Tensor | str]]):
    def __init__(self, pairs_per_domain: int) -> None:
        generator = torch.Generator().manual_seed(523)
        self.samples: list[dict[str, torch.Tensor | str]] = []
        for domain_index, domain in enumerate(("hdtf", "voxceleb2")):
            for index in range(pairs_per_domain):
                geometry = torch.randn(17, 80, generator=generator)
                audio = torch.zeros(17, 768)
                audio[:, :80] = geometry + domain_index * 0.01
                self.samples.append({
                    "matched_audio": audio,
                    "matched_geometry_sequence": geometry,
                    "center_geometry81": torch.zeros(81),
                    "temporal_audio": audio.roll(5 + index % 3, dims=0),
                    "temporal_geometry_sequence": geometry.roll(5, dims=0),
                    "cross_audio": -audio,
                    "cross_geometry_sequence": -geometry,
                    "order_audio": audio.flip(0),
                    "geometry_swap_sequence": -geometry,
                    "domain": domain,
                    "sample_id": f"{domain}-{index}",
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        return self.samples[index]


def _profile():
    loader = _module("audio_authority_loader_v3")
    root = Path(__file__).parents[2]
    path = root / ".omo/evidence/ulw/lower-face-lnet-v1-training-20260822/G003/a1/task-8j-utilization/selected-profile.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return loader.parse_runtime_profile_v3(raw)


def test_scoring_and_fixed_validation_repeat_are_exact_and_finite() -> None:
    model_module = _module("audio_authority_model_v3")
    training = _module("audio_authority_training_v3")
    torch.manual_seed(1701)
    model = model_module.SequenceAuthorityScorerV3()
    dataset = _AuthorityFixture(4)

    first = training.evaluate_authority_v3(
        model, dataset, device=torch.device("cpu"), batch_size=4
    )
    second = training.evaluate_authority_v3(
        model, dataset, device=torch.device("cpu"), batch_size=4
    )

    assert first == second
    assert {metric.domain for metric in first} == {"hdtf", "voxceleb2"}
    assert all(metric.pair_count == 4 for metric in first)


def test_one_epoch_training_selects_minimum_domain_tuple_and_repeats() -> None:
    training = _module("audio_authority_training_v3")
    config = training.SeedTrainingConfigV3(
        device="cpu", model_seed=1701, epochs=1, batch_size=4,
        learning_rate=0.003, runtime_profile=_profile(),
    )

    result = training.train_seed_authority_v3(
        _AuthorityFixture(8), _AuthorityFixture(4), config
    )

    assert result.model_seed == 1701
    assert result.fixed_val_repeat_equal is True
    assert len(result.history) == 1
    assert result.selection_score == (
        min(metric.win_rate for metric in result.metrics),
        min(metric.aggregate_margin for metric in result.metrics),
    )
    assert all(torch.isfinite(value).all() for value in result.model_state.values())


@pytest.mark.parametrize("seed,epochs,batch_size", ((999, 1, 4), (1701, 0, 4), (1701, 1, 0)))
def test_training_rejects_unregistered_seed_or_empty_schedule(
    seed: int, epochs: int, batch_size: int
) -> None:
    training = _module("audio_authority_training_v3")
    config = training.SeedTrainingConfigV3(
        device="cpu", model_seed=seed, epochs=epochs, batch_size=batch_size,
        learning_rate=0.003, runtime_profile=_profile(),
    )
    with pytest.raises(training.AuthorityTrainingV3Error):
        training.train_seed_authority_v3(
            _AuthorityFixture(2), _AuthorityFixture(2), config
        )
