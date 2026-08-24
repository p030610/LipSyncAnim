from __future__ import annotations

import hashlib
import importlib
import importlib.util
from dataclasses import replace
from typing import TypedDict

import pytest
import torch
from torch.utils.data import DataLoader, Dataset


class _ToySample(TypedDict):
    sample_id: str
    value: torch.Tensor


class _ToyDataset(Dataset[_ToySample]):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> _ToySample:
        return {
            "sample_id": f"s{index}",
            "value": torch.tensor([index, index + 1], dtype=torch.float32),
        }


def _module():
    qualified = "lower_face_generator_v2.audio_authority_loader_v3"
    assert importlib.util.find_spec(qualified) is not None, (
        "missing Task 8j bound runtime-profile/loader replay seam"
    )
    return importlib.import_module(qualified)


def _tensor_sha(value: torch.Tensor) -> str:
    return hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()


def test_worker_zero_characterization_pins_v2_order_and_collation() -> None:
    loader = DataLoader(
        _ToyDataset(),
        batch_size=4,
        shuffle=True,
        generator=torch.Generator().manual_seed(1701),
        num_workers=0,
        pin_memory=False,
    )

    batches = tuple(loader)

    assert tuple(sample_id for batch in batches for sample_id in batch["sample_id"]) == (
        "s6", "s0", "s2", "s4", "s7", "s5", "s1", "s3",
    )
    assert tuple(_tensor_sha(batch["value"]) for batch in batches) == (
        "91fc386ae5bbb6afbca8da3f2d524b03eb9b53cb36aff3a587c0d5ee25219bae",
        "1027f1b39a3e564433f6a098d44d13b5eaf89ce7006ab51c6fde0e67755f8cda",
    )


def test_profiles_bind_exact_runtime_and_reject_unknown_drift() -> None:
    loader_v3 = _module()
    identity = loader_v3.RuntimeIdentityV3(
        python="3.10.11",
        torch="2.11.0+cu128",
        cuda="12.8",
        device="cuda",
        device_name="NVIDIA GeForce RTX 4070",
    )

    profiles = tuple(
        loader_v3.bind_runtime_profile_v3(settings, identity, "a" * 64)
        for settings in loader_v3.supported_loader_settings_v3()
    )

    assert tuple(profile.name for profile in profiles) == (
        "baseline", "w2p2", "w4p2", "w6p2",
    )
    assert all(profile.omp_threads == profile.mkl_threads == 12 for profile in profiles)
    assert all(profile.torch_intraop_threads == profile.torch_interop_threads == 12 for profile in profiles)
    assert all(profile.pin_memory and profile.nonblocking_cuda for profile in profiles)
    payload = loader_v3.runtime_profile_payload_v3(profiles[1])
    assert loader_v3.parse_runtime_profile_v3(payload) == profiles[1]
    with pytest.raises(loader_v3.RuntimeProfileV3Error):
        loader_v3.parse_runtime_profile_v3({**payload, "unknown": "drift"})


@pytest.mark.parametrize(
    "settings",
    (
        ("baseline", 0, 2, False),
        ("baseline", 0, None, True),
        ("w2p2", 2, None, True),
        ("w2p2", 2, 2, False),
    ),
)
def test_invalid_worker_prefetch_persistence_combinations_fail_closed(settings) -> None:
    loader_v3 = _module()
    candidate = loader_v3.LoaderSettingsV3(*settings)
    with pytest.raises(loader_v3.RuntimeProfileV3Error):
        loader_v3.bind_runtime_profile_v3(
            candidate,
            loader_v3.RuntimeIdentityV3("3.10.11", "2.11", "12.8", "cuda", "RTX"),
            "b" * 64,
        )


def test_loader_replays_worker_zero_characterization() -> None:
    loader_v3 = _module()
    settings = loader_v3.supported_loader_settings_v3()[0]

    batches = tuple(
        loader_v3.build_authority_loader_v3(
            _ToyDataset(), settings, generator=torch.Generator().manual_seed(1701)
        )
    )

    assert tuple(sample_id for batch in batches for sample_id in batch["sample_id"]) == (
        "s6", "s0", "s2", "s4", "s7", "s5", "s1", "s3",
    )


@pytest.mark.parametrize(
    ("field", "different"),
    (
        ("ordered_sample_ids_sha256", "1" * 64),
        ("batch_tensor_sha256", ("2" * 64,)),
        ("final_state_sha256", "3" * 64),
        ("fixed_val_metrics_sha256", "4" * 64),
    ),
)
def test_fast_semantically_different_candidate_cannot_qualify(field, different) -> None:
    loader_v3 = _module()
    identity = loader_v3.RuntimeIdentityV3("3.10.11", "2.11", "12.8", "cuda", "RTX")
    baseline_profile = loader_v3.bind_runtime_profile_v3(
        loader_v3.supported_loader_settings_v3()[0], identity, "a" * 64
    )
    candidate_profile = loader_v3.bind_runtime_profile_v3(
        loader_v3.supported_loader_settings_v3()[1], identity, "a" * 64
    )
    baseline = loader_v3.LoaderRunFingerprintV3(
        baseline_profile, 10.0, "a" * 64, ("b" * 64,), "c" * 64, "d" * 64
    )
    exact = loader_v3.LoaderRunFingerprintV3(
        candidate_profile, 5.0, "a" * 64, ("b" * 64,), "c" * 64, "d" * 64
    )
    changed = replace(exact, **{field: different})

    assert loader_v3.select_fastest_exact_profile_v3((baseline, changed)) == baseline
    assert loader_v3.select_fastest_exact_profile_v3((baseline, exact)) == exact


def test_precision_or_batch_drift_cannot_enter_profile() -> None:
    loader_v3 = _module()
    identity = loader_v3.RuntimeIdentityV3("3.10.11", "2.11", "12.8", "cuda", "RTX")
    profile = loader_v3.bind_runtime_profile_v3(
        loader_v3.supported_loader_settings_v3()[0], identity, "a" * 64
    )

    with pytest.raises(loader_v3.RuntimeProfileV3Error):
        loader_v3.parse_runtime_profile_v3(
            {**loader_v3.runtime_profile_payload_v3(profile), "batch_size": 64}
        )
    with pytest.raises(loader_v3.RuntimeProfileV3Error):
        loader_v3.parse_runtime_profile_v3(
            {**loader_v3.runtime_profile_payload_v3(profile), "precision": "float16"}
        )
