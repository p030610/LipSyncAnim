from __future__ import annotations

import hashlib
import json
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
from .audio_authority_training_v2 import SeedTrainingConfigV2, train_seed_authority_v2
from .audio_authority_transaction_v2 import (
    FailurePointV2,
    PublicationRequestV2,
    SeedQualificationV2,
    publish_qualified_bundle_v2,
)
from .catalog_lnet_v1 import load_clip_catalog
from .checkpoint_lnet_v1 import file_sha256


MODEL_SEEDS_V2: Final = (1701, 2701)


@dataclass(frozen=True, slots=True)
class AuthorityCoordinatorV2Error(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class AuthorityCoordinatorConfigV2:
    manifest: Path
    catalog: Path
    output_dir: Path
    device: str
    cohort_seed: int
    model_seeds: tuple[int, ...]
    train_pairs_per_domain: int
    val_pairs_per_domain: int
    epochs: int
    batch_size: int
    learning_rate: float
    inject_failure: FailurePointV2 | None = None


@dataclass(frozen=True, slots=True)
class _DatasetRunnerV2:
    train_dataset: AuthorityPairDatasetV2
    val_dataset: AuthorityPairDatasetV2
    config: AuthorityCoordinatorConfigV2

    def __call__(self, model_seed: int) -> SeedQualificationV2:
        return train_seed_authority_v2(
            self.train_dataset,
            self.val_dataset,
            SeedTrainingConfigV2(
                device=self.config.device,
                model_seed=model_seed,
                epochs=self.config.epochs,
                batch_size=self.config.batch_size,
                learning_rate=self.config.learning_rate,
            ),
        )


def _canonical_sha(payload: dict[str, str | int | float | list[int]]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _code_sha() -> str:
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in (
        "audio_authority_model_v2.py", "audio_authority_metrics_v2.py",
        "audio_authority_checkpoint_v2.py", "audio_authority_training_v2.py",
        "audio_authority_transaction_v2.py", "audio_authority_qualification_v2.py",
        "audio_authority_data_v2.py", "audio_authority_mapping_v2.py",
    ):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def _dependency_sha() -> str:
    return _canonical_sha({
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "model_seeds": list(MODEL_SEEDS_V2),
    })


def qualify_authority_v2(config: AuthorityCoordinatorConfigV2) -> Path:
    if config.cohort_seed != 523 or config.model_seeds != MODEL_SEEDS_V2:
        raise AuthorityCoordinatorV2Error(
            reason="authority v2 requires cohort_seed=523 and model seeds 1701,2701"
        )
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
    val_dataset = AuthorityPairDatasetV2(catalog, cohort.val_specs)
    config_sha = _canonical_sha({
        "device": config.device,
        "cohort_seed": config.cohort_seed,
        "model_seeds": list(config.model_seeds),
        "train_pairs_per_domain": config.train_pairs_per_domain,
        "val_pairs_per_domain": config.val_pairs_per_domain,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "ranking_margin": 0.15,
        "matched_weight": 1.0,
        "temporal_weight": 1.0,
        "cross_weight": 1.0,
        "order_weight": 0.25,
        "swap_weight": 0.25,
    })
    fixed_val_ids = hashlib.sha256(
        "\n".join(spec.sample_id for spec in cohort.val_specs).encode()
    ).hexdigest()
    request = PublicationRequestV2(
        output_dir=config.output_dir,
        manifest_sha256=file_sha256(config.manifest),
        catalog_sha256=catalog.catalog_sha256,
        preflight_binding_sha256=cohort.preflight_binding_sha256,
        mapping_contract_sha256=cohort.mapping_contract_sha256,
        cohort_sha256=cohort.cohort_sha256,
        config_sha256=config_sha,
        code_sha256=_code_sha(),
        dependency_sha256=_dependency_sha(),
        cohort_seed=cohort.cohort_seed,
        fixed_val_sample_ids_sha256=fixed_val_ids,
        train_count=len(cohort.train_specs),
        val_count=len(cohort.val_specs),
        test_count=cohort.test_count,
    )
    return publish_qualified_bundle_v2(
        request,
        runner=_DatasetRunnerV2(train_dataset, val_dataset, config),
        inject_failure=config.inject_failure,
    )


__all__ = ["AuthorityCoordinatorConfigV2", "qualify_authority_v2"]
