from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Final, TypeVar, TypedDict

import torch
from torch.utils.data import DataLoader, Dataset


RUNTIME_PROFILE_SCHEMA_V3: Final = "lower_face_audio_authority_runtime_profile_v3"
_HEX_DIGITS: Final = frozenset("0123456789abcdef")
_SampleT = TypeVar("_SampleT")
_JsonScalar = str | int | float | bool | None


@dataclass(frozen=True, slots=True)
class RuntimeProfileV3Error(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class RuntimeIdentityV3:
    python: str
    torch: str
    cuda: str
    device: str
    device_name: str


@dataclass(frozen=True, slots=True)
class LoaderSettingsV3:
    name: str
    num_workers: int
    prefetch_factor: int | None
    persistent_workers: bool


@dataclass(frozen=True, slots=True)
class BoundRuntimeProfileV3:
    schema: str
    name: str
    num_workers: int
    prefetch_factor: int | None
    persistent_workers: bool
    pin_memory: bool
    nonblocking_cuda: bool
    omp_threads: int
    mkl_threads: int
    torch_intraop_threads: int
    torch_interop_threads: int
    device: str
    device_name: str
    python: str
    torch: str
    cuda: str
    cohort_seed: int
    model_seed: int
    batch_size: int
    precision: str
    ordered_loader_sha256: str


class RuntimeProfilePayloadV3(TypedDict):
    schema: str
    name: str
    num_workers: int
    prefetch_factor: int | None
    persistent_workers: bool
    pin_memory: bool
    nonblocking_cuda: bool
    omp_threads: int
    mkl_threads: int
    torch_intraop_threads: int
    torch_interop_threads: int
    device: str
    device_name: str
    python: str
    torch: str
    cuda: str
    cohort_seed: int
    model_seed: int
    batch_size: int
    precision: str
    ordered_loader_sha256: str


@dataclass(frozen=True, slots=True)
class LoaderRunFingerprintV3:
    profile: BoundRuntimeProfileV3
    wall_seconds: float
    ordered_sample_ids_sha256: str
    batch_tensor_sha256: tuple[str, ...]
    final_state_sha256: str
    fixed_val_metrics_sha256: str


def supported_loader_settings_v3() -> tuple[LoaderSettingsV3, ...]:
    return (
        LoaderSettingsV3("baseline", 0, None, False),
        LoaderSettingsV3("w2p2", 2, 2, True),
        LoaderSettingsV3("w4p2", 4, 2, True),
        LoaderSettingsV3("w6p2", 6, 2, True),
    )


def _require_settings(settings: LoaderSettingsV3) -> None:
    supported = supported_loader_settings_v3()
    if settings not in supported:
        raise RuntimeProfileV3Error(reason="unsupported loader worker/prefetch profile")


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and set(value) <= _HEX_DIGITS


def bind_runtime_profile_v3(
    settings: LoaderSettingsV3,
    identity: RuntimeIdentityV3,
    ordered_loader_sha256: str,
) -> BoundRuntimeProfileV3:
    _require_settings(settings)
    if not _is_sha256(ordered_loader_sha256):
        raise RuntimeProfileV3Error(reason="ordered loader SHA-256 is malformed")
    if identity.device not in {"cpu", "cuda"} or not all(
        (identity.python, identity.torch, identity.device_name)
    ):
        raise RuntimeProfileV3Error(reason="runtime identity is incomplete")
    profile = BoundRuntimeProfileV3(
        schema=RUNTIME_PROFILE_SCHEMA_V3,
        name=settings.name,
        num_workers=settings.num_workers,
        prefetch_factor=settings.prefetch_factor,
        persistent_workers=settings.persistent_workers,
        pin_memory=True,
        nonblocking_cuda=True,
        omp_threads=12,
        mkl_threads=12,
        torch_intraop_threads=12,
        torch_interop_threads=12,
        device=identity.device,
        device_name=identity.device_name,
        python=identity.python,
        torch=identity.torch,
        cuda=identity.cuda,
        cohort_seed=523,
        model_seed=1701,
        batch_size=32,
        precision="float32",
        ordered_loader_sha256=ordered_loader_sha256,
    )
    _validate_profile(profile)
    return profile


def _validate_profile(profile: BoundRuntimeProfileV3) -> None:
    settings = LoaderSettingsV3(
        profile.name, profile.num_workers, profile.prefetch_factor, profile.persistent_workers
    )
    _require_settings(settings)
    if profile.schema != RUNTIME_PROFILE_SCHEMA_V3:
        raise RuntimeProfileV3Error(reason="runtime profile schema drift")
    if (
        not profile.pin_memory
        or not profile.nonblocking_cuda
        or profile.omp_threads != 12
        or profile.mkl_threads != 12
        or profile.torch_intraop_threads != 12
        or profile.torch_interop_threads != 12
    ):
        raise RuntimeProfileV3Error(reason="runtime utilization binding drift")
    if (
        profile.cohort_seed != 523
        or profile.model_seed != 1701
        or profile.batch_size != 32
        or profile.precision != "float32"
        or not _is_sha256(profile.ordered_loader_sha256)
    ):
        raise RuntimeProfileV3Error(reason="runtime semantic binding drift")
    if profile.device not in {"cpu", "cuda"} or not all(
        (profile.python, profile.torch, profile.device_name)
    ):
        raise RuntimeProfileV3Error(reason="runtime identity drift")


def runtime_profile_payload_v3(profile: BoundRuntimeProfileV3) -> RuntimeProfilePayloadV3:
    _validate_profile(profile)
    return RuntimeProfilePayloadV3(**asdict(profile))


def runtime_profile_sha256_v3(profile: BoundRuntimeProfileV3) -> str:
    payload = runtime_profile_payload_v3(profile)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def loader_settings_from_profile_v3(profile: BoundRuntimeProfileV3) -> LoaderSettingsV3:
    _validate_profile(profile)
    return LoaderSettingsV3(
        profile.name, profile.num_workers, profile.prefetch_factor, profile.persistent_workers
    )


def parse_runtime_profile_v3(
    payload: Mapping[str, _JsonScalar],
) -> BoundRuntimeProfileV3:
    expected = frozenset(RuntimeProfilePayloadV3.__required_keys__)
    if frozenset(payload) != expected:
        raise RuntimeProfileV3Error(reason="runtime profile fields are missing or unknown")
    try:
        profile = BoundRuntimeProfileV3(**payload)
    except TypeError as error:
        raise RuntimeProfileV3Error(reason="runtime profile field types are invalid") from error
    if any(
        type(value) is not int
        for value in (
            profile.num_workers,
            profile.omp_threads,
            profile.mkl_threads,
            profile.torch_intraop_threads,
            profile.torch_interop_threads,
            profile.cohort_seed,
            profile.model_seed,
            profile.batch_size,
        )
    ) or any(
        type(value) is not bool
        for value in (profile.persistent_workers, profile.pin_memory, profile.nonblocking_cuda)
    ):
        raise RuntimeProfileV3Error(reason="runtime profile scalar types are invalid")
    if profile.prefetch_factor is not None and type(profile.prefetch_factor) is not int:
        raise RuntimeProfileV3Error(reason="runtime profile prefetch type is invalid")
    if any(type(value) is not str for value in (
        profile.schema, profile.name, profile.device, profile.device_name, profile.python,
        profile.torch, profile.cuda, profile.precision, profile.ordered_loader_sha256,
    )):
        raise RuntimeProfileV3Error(reason="runtime profile text types are invalid")
    _validate_profile(profile)
    return profile


def build_authority_loader_v3(
    dataset: Dataset[_SampleT],
    settings: LoaderSettingsV3,
    *,
    generator: torch.Generator,
) -> DataLoader[_SampleT]:
    _require_settings(settings)
    return DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        generator=generator,
        num_workers=settings.num_workers,
        pin_memory=True,
        prefetch_factor=settings.prefetch_factor,
        persistent_workers=settings.persistent_workers,
    )


def select_fastest_exact_profile_v3(
    runs: Sequence[LoaderRunFingerprintV3],
) -> LoaderRunFingerprintV3:
    baseline = next((run for run in runs if run.profile.name == "baseline"), None)
    if baseline is None or baseline.wall_seconds <= 0:
        raise RuntimeProfileV3Error(reason="one valid baseline run is required")
    _validate_profile(baseline.profile)
    exact = [baseline]
    for run in runs:
        _validate_profile(run.profile)
        if run.profile.name == "baseline" or run.wall_seconds <= 0:
            continue
        if (
            run.profile.ordered_loader_sha256 == baseline.profile.ordered_loader_sha256
            and run.ordered_sample_ids_sha256 == baseline.ordered_sample_ids_sha256
            and run.batch_tensor_sha256 == baseline.batch_tensor_sha256
            and run.final_state_sha256 == baseline.final_state_sha256
            and run.fixed_val_metrics_sha256 == baseline.fixed_val_metrics_sha256
        ):
            exact.append(run)
    return min(exact, key=lambda run: run.wall_seconds)
