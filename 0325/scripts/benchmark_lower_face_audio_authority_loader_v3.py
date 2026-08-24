#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

# ─── How to run ───
# 1. Install uv (if not installed):
#      curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run directly:
#      uv run 0325/scripts/benchmark_lower_face_audio_authority_loader_v3.py --help
# 3. Or use the pinned project Python command recorded in the training plan.
# ──────────────────

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypeAlias

import psutil
import torch

from lower_face_generator_v2 import audio_authority_data_v2 as authority_data
from lower_face_generator_v2 import audio_authority_loader_v3 as authority_loader
from lower_face_generator_v2 import audio_authority_model_v3 as authority_model
from lower_face_generator_v2.audio_authority_training_v2 import evaluate_authority_v2
from lower_face_generator_v2.catalog_lnet_v1 import load_clip_catalog
from lower_face_generator_v2.checkpoint_lnet_v1 import file_sha256


EXPECTED_COHORT_SHA = "1758e60f4e5fd94de2b462f2e1252a3b71f80d5cb32267dd323d500f008f2ca9"
EXPECTED_VAL_IDS_SHA = "68bb4c953ccec6195b617e592cbe7bbada21f1ea4f119eb9e3e763111dc6c3ed"
TENSOR_KEYS = (
    "center_geometry81", "cross_audio", "cross_geometry_sequence", "geometry_swap_sequence",
    "matched_audio", "matched_geometry_sequence", "order_audio", "temporal_audio",
    "temporal_geometry_sequence",
)
JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


@dataclass(frozen=True, slots=True)
class BenchmarkError(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    manifest: Path
    catalog: Path
    output: Path
    device: str
    cohort_seed: int
    model_seed: int
    batch_size: int
    profiles: str


def _tensor(batch: dict[str, torch.Tensor | list[str]], name: str) -> torch.Tensor:
    value = batch[name]
    if not isinstance(value, torch.Tensor):
        raise BenchmarkError(reason=f"missing tensor {name}")
    return value


def _batch_sha(batch: dict[str, torch.Tensor | list[str]]) -> str:
    parts: list[bytes] = []
    for name in TENSOR_KEYS:
        value = _tensor(batch, name).contiguous().cpu()
        parts.extend((name.encode(), str(value.dtype).encode(), str(tuple(value.shape)).encode()))
        parts.append(value.numpy().tobytes())
    return hashlib.sha256(b"".join(parts)).hexdigest()


def _state_sha(model: torch.nn.Module) -> str:
    parts: list[bytes] = []
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().contiguous().cpu()
        parts.extend((name.encode(), str(tensor.dtype).encode(), str(tuple(tensor.shape)).encode()))
        parts.append(tensor.numpy().tobytes())
    return hashlib.sha256(b"".join(parts)).hexdigest()


def _distances(
    model: authority_model.SequenceAuthorityScorerV3,
    batch: dict[str, torch.Tensor | list[str]],
    device: torch.device,
) -> authority_model.AuthorityDistancesV3:
    moved = {
        name: _tensor(batch, name).to(device, non_blocking=True)
        for name in TENSOR_KEYS
    }
    return authority_model.AuthorityDistancesV3(
        matched=model(moved["matched_audio"], moved["matched_geometry_sequence"],
                      diagnostic_geometry81=moved["center_geometry81"]),
        temporal=model(moved["temporal_audio"], moved["matched_geometry_sequence"]),
        cross=model(moved["cross_audio"], moved["matched_geometry_sequence"]),
        order=model(moved["order_audio"], moved["matched_geometry_sequence"]),
        swap=model(moved["matched_audio"], moved["geometry_swap_sequence"]),
    )


def _telemetry(
    rows: list[dict[str, float | int]], stop: threading.Event, started: float
) -> None:
    psutil.cpu_percent(interval=None)
    while not stop.wait(0.5):
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
             "--format=csv,noheader,nounits", "--id=0"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip().split(", ")
        rows.append({
            "elapsed_seconds": time.perf_counter() - started,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "gpu_utilization_percent": int(query[0]),
            "gpu_memory_used_mib": int(query[1]),
            "gpu_power_watts": float(query[2]),
        })


def _run_profile(
    settings: authority_loader.LoaderSettingsV3,
    train: authority_data.AuthorityPairDatasetV2,
    val: authority_data.AuthorityPairDatasetV2,
    identity: authority_loader.RuntimeIdentityV3,
) -> tuple[authority_loader.LoaderRunFingerprintV3, dict[str, JsonValue]]:
    torch.manual_seed(1701)
    device = torch.device("cuda")
    model = authority_model.SequenceAuthorityScorerV3().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    loader = authority_loader.build_authority_loader_v3(
        train, settings, generator=torch.Generator().manual_seed(1701)
    )
    ordered_ids: list[str] = []
    batch_hashes: list[str] = []
    telemetry: list[dict[str, float | int]] = []
    stop = threading.Event()
    started = time.perf_counter()
    monitor = threading.Thread(target=_telemetry, args=(telemetry, stop, started), daemon=True)
    monitor.start()
    model.train()
    for batch in loader:
        sample_ids = batch["sample_id"]
        if not isinstance(sample_ids, list):
            raise BenchmarkError(reason="collated sample IDs are malformed")
        ordered_ids.extend(sample_ids)
        batch_hashes.append(_batch_sha(batch))
        loss = authority_model.authority_ranking_loss_v3(_distances(model, batch, device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    stop.set()
    monitor.join(timeout=10)
    if monitor.is_alive() or not telemetry:
        raise BenchmarkError(reason="500 ms utilization telemetry failed")
    order_sha = hashlib.sha256("\n".join(ordered_ids).encode()).hexdigest()
    state_sha = _state_sha(model)
    metrics = evaluate_authority_v2(model, val, device=device, batch_size=32)
    metric_payload = [asdict(metric) for metric in metrics]
    metric_sha = hashlib.sha256(json.dumps(
        metric_payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    profile = authority_loader.bind_runtime_profile_v3(settings, identity, order_sha)
    fingerprint = authority_loader.LoaderRunFingerprintV3(
        profile, wall, order_sha, tuple(batch_hashes), state_sha, metric_sha
    )
    report: dict[str, JsonValue] = {
        "profile": authority_loader.runtime_profile_payload_v3(profile),
        "profile_sha256": authority_loader.runtime_profile_sha256_v3(profile),
        "ordered_sample_ids": ordered_ids,
        "ordered_sample_ids_sha256": order_sha,
        "batch_tensor_sha256": batch_hashes,
        "final_state_sha256": state_sha,
        "fixed_val_metrics": metric_payload,
        "fixed_val_metrics_sha256": metric_sha,
        "wall_seconds": wall,
        "throughput_samples_per_second": len(ordered_ids) / wall,
        "telemetry_interval_seconds": 0.5,
        "telemetry": telemetry,
    }
    return fingerprint, report


def _parse() -> BenchmarkConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--cohort-seed", type=int, required=True)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--profiles", required=True)
    return BenchmarkConfig(**vars(parser.parse_args()))


def main() -> int:
    config = _parse()
    if (config.device, config.cohort_seed, config.model_seed, config.batch_size,
            config.profiles) != ("cuda", 523, 1701, 32, "baseline,w2p2,w4p2,w6p2"):
        raise BenchmarkError(reason="benchmark contract drift")
    if config.output.exists() or config.output.with_name("selected-profile.json").exists():
        raise BenchmarkError(reason="benchmark output already exists; retry is prohibited")
    if os.environ.get("OMP_NUM_THREADS") != "12" or os.environ.get("MKL_NUM_THREADS") != "12":
        raise BenchmarkError(reason="OMP_NUM_THREADS and MKL_NUM_THREADS must equal 12")
    torch.set_num_threads(12)
    torch.set_num_interop_threads(12)
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4070":
        raise BenchmarkError(reason="exact RTX 4070 runtime is unavailable")
    catalog = load_clip_catalog(config.manifest, config.catalog)
    cohort = authority_data.build_authority_cohort_v2(
        catalog, authority_data.AuthorityCohortBuildV2(4096, 256, 523)
    )
    authority_data.validate_authority_cohort_v2(cohort, catalog=catalog)
    val_sha = hashlib.sha256("\n".join(spec.sample_id for spec in cohort.val_specs).encode()).hexdigest()
    if (cohort.cohort_sha256, val_sha, len(cohort.train_specs), len(cohort.val_specs),
            cohort.test_count) != (EXPECTED_COHORT_SHA, EXPECTED_VAL_IDS_SHA, 8192, 512, 0):
        raise BenchmarkError(reason="frozen cohort or no-test contract drift")
    train = authority_data.AuthorityPairDatasetV2(catalog, cohort.train_specs)
    val = authority_data.AuthorityPairDatasetV2(catalog, cohort.val_specs)
    identity = authority_loader.RuntimeIdentityV3(
        platform.python_version(), torch.__version__, torch.version.cuda or "none", "cuda",
        torch.cuda.get_device_name(0),
    )
    fingerprints: list[authority_loader.LoaderRunFingerprintV3] = []
    reports: list[dict[str, JsonValue]] = []
    for settings in authority_loader.supported_loader_settings_v3():
        fingerprint, report = _run_profile(settings, train, val, identity)
        fingerprints.append(fingerprint)
        reports.append(report)
    selected = authority_loader.select_fastest_exact_profile_v3(fingerprints)
    repeated, repeat_report = _run_profile(
        authority_loader.loader_settings_from_profile_v3(selected.profile), train, val, identity
    )
    repeat_exact = (
        repeated.ordered_sample_ids_sha256 == selected.ordered_sample_ids_sha256
        and repeated.batch_tensor_sha256 == selected.batch_tensor_sha256
        and repeated.final_state_sha256 == selected.final_state_sha256
        and repeated.fixed_val_metrics_sha256 == selected.fixed_val_metrics_sha256
    )
    if not repeat_exact:
        raise BenchmarkError(reason="selected runtime profile exact repeat failed")
    baseline = fingerprints[0]
    for fingerprint, report in zip(fingerprints, reports):
        report["parity_to_baseline"] = {
            "ordered_ids": fingerprint.ordered_sample_ids_sha256 == baseline.ordered_sample_ids_sha256,
            "batch_tensors": fingerprint.batch_tensor_sha256 == baseline.batch_tensor_sha256,
            "final_state": fingerprint.final_state_sha256 == baseline.final_state_sha256,
            "fixed_val_metrics": fingerprint.fixed_val_metrics_sha256 == baseline.fixed_val_metrics_sha256,
        }
    payload = {
        "schema": "lower_face_audio_authority_loader_benchmark_v3",
        "manifest_sha256": file_sha256(config.manifest),
        "catalog_sha256": file_sha256(config.catalog),
        "cohort_sha256": cohort.cohort_sha256,
        "fixed_val_sample_ids_sha256": val_sha,
        "runs": reports,
        "selected_profile": authority_loader.runtime_profile_payload_v3(selected.profile),
        "selected_profile_sha256": authority_loader.runtime_profile_sha256_v3(selected.profile),
        "selected_repeat": repeat_report,
        "selected_exact_repeat": repeat_exact,
        "test_access_count": 0,
        "no_checkpoint_state_or_publication": True,
    }
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    selected_path = config.output.with_name("selected-profile.json")
    selected_path.write_text(json.dumps(authority_loader.runtime_profile_payload_v3(
        selected.profile
    ), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected.profile.name, "profile_sha256":
                      authority_loader.runtime_profile_sha256_v3(selected.profile)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
