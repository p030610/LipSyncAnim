from __future__ import annotations

import hashlib
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import torch

from .audio_authority_data_v2 import (
    AuthorityCohortBuildV2,
    AuthorityPairDatasetV2,
    build_authority_cohort_v2,
    validate_authority_cohort_v2,
)
from .audio_authority_loader_v3 import (
    BoundRuntimeProfileV3,
    LoaderSettingsV3,
    build_authority_loader_v3,
    parse_runtime_profile_v3,
    runtime_profile_sha256_v3,
)
from .audio_authority_report_v3 import JsonValue
from .audio_authority_training_v3 import (
    SeedTrainingConfigV3,
    train_seed_authority_v3,
)
from .audio_authority_transaction_v3 import (
    SELECTED_PROFILE_PAYLOAD_SHA256_V3,
    FailurePointV3,
    PublicationRequestV3,
    SeedQualificationV3,
    publish_qualified_bundle_v3,
    run_diagnostic_pilot_v3,
)
from .catalog_lnet_v1 import load_clip_catalog
from .checkpoint_lnet_v1 import file_sha256

MODEL_SEEDS_V3: Final = (1701, 2701)
SELECTED_ORDER_SHA256_V3: Final = "8d5d4d09c29f28886d863bdde118befe2b527bf7edf866882779859c30a28873"
SELECTED_RUNTIME_IDENTITY_V3: Final = (
    "3.10.11", "2.11.0+cu128", "12.8", "cuda", "NVIDIA GeForce RTX 4070",
    "12", "12", 12, 12,
)


@dataclass(frozen=True, slots=True)
class AuthorityCoordinatorV3Error(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class AuthorityCoordinatorConfigV3:
    manifest: Path
    catalog: Path
    output_dir: Path
    runtime_profile: Path
    device: str
    cohort_seed: int
    model_seeds: tuple[int, ...]
    pilot_seed: int | None
    diagnostic_only: bool
    train_pairs_per_domain: int
    val_pairs_per_domain: int
    epochs: int
    batch_size: int
    learning_rate: float
    inject_failure: FailurePointV3 | None = None


@dataclass(frozen=True, slots=True)
class _DatasetRunnerV3:
    train_dataset: AuthorityPairDatasetV2
    val_dataset: AuthorityPairDatasetV2
    config: AuthorityCoordinatorConfigV3
    profile: BoundRuntimeProfileV3

    def __call__(self, model_seed: int) -> SeedQualificationV3:
        return train_seed_authority_v3(
            self.train_dataset, self.val_dataset,
            SeedTrainingConfigV3(
                device=self.config.device, model_seed=model_seed,
                epochs=self.config.epochs, batch_size=self.config.batch_size,
                learning_rate=self.config.learning_rate,
                runtime_profile=self.profile,
            ),
        )


def _canonical_sha(payload: dict[str, JsonValue]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _runtime_profile(path: Path) -> BoundRuntimeProfileV3:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise AuthorityCoordinatorV3Error(reason="runtime profile must be a JSON object")
        profile = parse_runtime_profile_v3(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RuntimeError, TypeError) as error:
        raise AuthorityCoordinatorV3Error(reason=f"runtime profile is invalid: {error}") from error
    if (
        profile.name != "w2p2"
        or runtime_profile_sha256_v3(profile) != SELECTED_PROFILE_PAYLOAD_SHA256_V3
    ):
        raise AuthorityCoordinatorV3Error(reason="runtime profile is not selected w2p2")
    return profile


def _require_mode(config: AuthorityCoordinatorConfigV3) -> None:
    pilot = config.pilot_seed == 1701 and config.diagnostic_only
    production = (
        config.pilot_seed is None
        and not config.diagnostic_only
        and config.model_seeds == MODEL_SEEDS_V3
    )
    if not (pilot ^ production) or config.cohort_seed != 523:
        raise AuthorityCoordinatorV3Error(
            reason="choose diagnostic pilot seed 1701 or production seeds 1701,2701"
        )
    if pilot and config.model_seeds:
        raise AuthorityCoordinatorV3Error(reason="pilot and production seeds are exclusive")
    if (
        config.train_pairs_per_domain != 4096
        or config.val_pairs_per_domain != 256
        or config.epochs != 8
        or config.batch_size != 32
        or config.learning_rate != 0.003
    ):
        raise AuthorityCoordinatorV3Error(reason="qualification schedule is immutable")


def _attest_live_runtime(
    config: AuthorityCoordinatorConfigV3, profile: BoundRuntimeProfileV3,
) -> None:
    profile_identity = (
        profile.python, profile.torch, profile.cuda, profile.device, profile.device_name,
        str(profile.omp_threads), str(profile.mkl_threads),
        profile.torch_intraop_threads, profile.torch_interop_threads,
    )
    try:
        torch.set_num_threads(12)
        torch.set_num_interop_threads(12)
    except RuntimeError as error:
        raise AuthorityCoordinatorV3Error(
            reason=f"live runtime thread configuration failed: {error}"
        ) from error
    cuda_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    live_identity = (
        platform.python_version(), str(torch.__version__), torch.version.cuda or "",
        config.device if torch.cuda.is_available() else "cpu", cuda_name,
        os.environ.get("OMP_NUM_THREADS", ""), os.environ.get("MKL_NUM_THREADS", ""),
        torch.get_num_threads(), torch.get_num_interop_threads(),
    )
    if profile_identity != SELECTED_RUNTIME_IDENTITY_V3 or live_identity != SELECTED_RUNTIME_IDENTITY_V3:
        raise AuthorityCoordinatorV3Error(reason="live runtime identity/thread attestation failed")


def _attest_loader_order(
    profile: BoundRuntimeProfileV3, train_dataset: AuthorityPairDatasetV2,
) -> None:
    loader = build_authority_loader_v3(
        train_dataset, LoaderSettingsV3("w2p2", 2, 2, True),
        generator=torch.Generator().manual_seed(1701),
    )
    ordered_ids: list[str] = []
    for batch in loader:
        sample_ids = batch.get("sample_id")
        if not isinstance(sample_ids, (list, tuple)) or not all(
            isinstance(value, str) for value in sample_ids
        ):
            raise AuthorityCoordinatorV3Error(reason="live ordered loader sample IDs are invalid")
        ordered_ids.extend(sample_ids)
    observed = hashlib.sha256("\n".join(ordered_ids).encode()).hexdigest()
    if observed != SELECTED_ORDER_SHA256_V3 or profile.ordered_loader_sha256 != SELECTED_ORDER_SHA256_V3:
        raise AuthorityCoordinatorV3Error(reason="live ordered loader SHA attestation failed")


def _code_sha() -> str:
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in (
        "audio_authority_model_v3.py", "audio_authority_checkpoint_v3.py",
        "audio_authority_report_v3.py", "audio_authority_bundle_v3.py",
        "audio_authority_loader_v3.py", "audio_authority_training_v3.py",
        "audio_authority_transaction_v3.py", "audio_authority_qualification_v3.py",
        "audio_authority_data_v2.py", "audio_authority_mapping_v2.py",
        "audio_authority_metrics_v2.py",
    ):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def _dependency_sha() -> str:
    return _canonical_sha({
        "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "model_seeds": list(MODEL_SEEDS_V3),
        "runtime_profile_payload_sha256": SELECTED_PROFILE_PAYLOAD_SHA256_V3,
    })


def _h9_hashes() -> tuple[str, str]:
    root = Path(__file__).parents[3]
    debug = root / ".omo/evidence/ulw/lower-face-lnet-v1-training-20260822/G003/a1/debug/round2"
    return (
        file_sha256(debug / "h9-token-local-alignment-probe.py"),
        file_sha256(debug / "h9-token-local-alignment.json"),
    )


def qualify_authority_v3(
    config: AuthorityCoordinatorConfigV3,
) -> Path | dict[str, JsonValue]:
    _require_mode(config)
    profile = _runtime_profile(config.runtime_profile)
    _attest_live_runtime(config, profile)
    catalog = load_clip_catalog(config.manifest, config.catalog)
    cohort = build_authority_cohort_v2(
        catalog,
        AuthorityCohortBuildV2(
            train_pairs_per_domain=config.train_pairs_per_domain,
            val_pairs_per_domain=config.val_pairs_per_domain,
            cohort_seed=config.cohort_seed,
        ),
    )
    validate_authority_cohort_v2(cohort, catalog=catalog)
    train_dataset = AuthorityPairDatasetV2(catalog, cohort.train_specs)
    _attest_loader_order(profile, train_dataset)
    runner = _DatasetRunnerV3(
        train_dataset,
        AuthorityPairDatasetV2(catalog, cohort.val_specs), config, profile,
    )
    config_sha = _canonical_sha({
        "architecture_id": "lower_face_audio_authority_scorer_v3_token_local_alignment17",
        "device": config.device, "cohort_seed": 523,
        "model_seeds": list(config.model_seeds), "pilot_seed": config.pilot_seed,
        "train_pairs_per_domain": config.train_pairs_per_domain,
        "val_pairs_per_domain": config.val_pairs_per_domain,
        "epochs": config.epochs, "batch_size": config.batch_size,
        "window_tokens": 17, "learning_rate": config.learning_rate,
        "adamw_weight_decay": 0.0001, "ranking_margin": 0.15,
        "temporal_weight": 1.0, "cross_weight": 1.0,
        "order_weight": 0.25, "swap_weight": 0.25,
        "min_domain_win": 0.70, "min_domain_margin": 0.05,
        "selector": "min_domain_win_then_min_domain_margin",
        "runtime_profile_payload_sha256": SELECTED_PROFILE_PAYLOAD_SHA256_V3,
    })
    fixed_val_ids = hashlib.sha256(
        "\n".join(spec.sample_id for spec in cohort.val_specs).encode()
    ).hexdigest()
    h9_source, h9_json = _h9_hashes()
    request = PublicationRequestV3(
        output_dir=config.output_dir, runtime_profile_path=config.runtime_profile,
        manifest_sha256=file_sha256(config.manifest),
        catalog_sha256=catalog.catalog_sha256,
        preflight_binding_sha256=cohort.preflight_binding_sha256,
        mapping_contract_sha256=cohort.mapping_contract_sha256,
        cohort_sha256=cohort.cohort_sha256, config_sha256=config_sha,
        code_sha256=_code_sha(), dependency_sha256=_dependency_sha(),
        h9_source_sha256=h9_source, h9_json_sha256=h9_json,
        cohort_seed=523, fixed_val_sample_ids_sha256=fixed_val_ids,
        train_count=len(cohort.train_specs), val_count=len(cohort.val_specs),
        test_count=cohort.test_count,
    )
    if config.diagnostic_only:
        return dict(run_diagnostic_pilot_v3(
            request, runner=runner, inject_failure=config.inject_failure
        ))
    return publish_qualified_bundle_v3(
        request, runner=runner, inject_failure=config.inject_failure
    )


__all__ = ["AuthorityCoordinatorConfigV3", "AuthorityCoordinatorV3Error", "qualify_authority_v3"]
