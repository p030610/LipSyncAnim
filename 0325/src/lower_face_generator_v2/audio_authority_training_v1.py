from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .audio_authority_checkpoint_v1 import (
    QualificationMetrics,
    save_qualified_authority_checkpoint,
)
from .audio_authority_data_v1 import (
    AuthorityPairDataset,
    AuthorityPairSpec,
    build_pair_specs,
    load_authority_catalog,
)
from .checkpoint_lnet_v1 import file_sha256
from .losses_lnet_v1 import AudioAuthorityScorerV1


REPORT_SCHEMA: Final = "lower_face_audio_authority_qualification_v1"


class AuthorityTrainingError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class AuthorityTrainingConfig:
    manifest: Path
    catalog: Path
    output_dir: Path
    device: str
    seed: int
    embedding_dim: int = 64
    train_pairs_per_domain: int = 4096
    val_pairs_per_domain: int = 256
    epochs: int = 8
    batch_size: int = 64
    learning_rate: float = 0.001
    ranking_margin: float = 0.15


def _canonical_sha(payload: dict[str, str | int | float]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _cohort_sha(specs: tuple[AuthorityPairSpec, ...]) -> str:
    encoded = json.dumps(
        [spec.to_dict() for spec in specs], sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _code_sha() -> str:
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in (
        "audio_authority_checkpoint_v1.py", "audio_authority_data_v1.py",
        "audio_authority_training_v1.py", "losses_lnet_v1.py",
    ):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def _dependency_sha() -> str:
    versions = {
        "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "opencv": cv2.__version__,
    }
    return _canonical_sha(versions)


@torch.inference_mode()
def evaluate_authority(
    model: AudioAuthorityScorerV1,
    dataset: AuthorityPairDataset,
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[QualificationMetrics, ...]:
    model.eval()
    values: dict[str, list[tuple[float, float, float]]] = {"hdtf": [], "voxceleb2": []}
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for batch in loader:
        frame = batch["frame"].to(device)
        matched = model(frame, batch["matched"].to(device))
        temporal = model(frame, batch["temporal"].to(device))
        cross = model(frame, batch["cross"].to(device))
        for index, domain in enumerate(batch["domain"]):
            values[domain].append((
                float(matched[index].cpu()), float(temporal[index].cpu()),
                float(cross[index].cpu()),
            ))
    metrics: list[QualificationMetrics] = []
    for domain in ("hdtf", "voxceleb2"):
        domain_values = np.asarray(values[domain], dtype=np.float64)
        if domain_values.ndim != 2 or domain_values.shape[1] != 3:
            raise AuthorityTrainingError(f"fixed val is missing required domain {domain}")
        wins = (domain_values[:, 0] < domain_values[:, 1]) & (
            domain_values[:, 0] < domain_values[:, 2]
        )
        margin = ((domain_values[:, 1] + domain_values[:, 2]) * 0.5 - domain_values[:, 0])
        metrics.append(QualificationMetrics(
            domain=domain, pair_count=len(domain_values), win_count=int(wins.sum()),
            matched_mean=float(domain_values[:, 0].mean()),
            temporal_mean=float(domain_values[:, 1].mean()),
            cross_mean=float(domain_values[:, 2].mean()), win_rate=float(wins.mean()),
            aggregate_margin=float(margin.mean()),
        ))
    return tuple(metrics)


def _train_epoch(
    model: AudioAuthorityScorerV1,
    loader: DataLoader[dict[str, torch.Tensor | list[str]]],
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    margin: float,
) -> float:
    model.train()
    losses: list[float] = []
    for batch in loader:
        frame = batch["frame"].to(device)
        matched = model(frame, batch["matched"].to(device))
        temporal = model(frame, batch["temporal"].to(device))
        cross = model(frame, batch["cross"].to(device))
        loss = (
            F.relu(margin + matched - temporal).mean()
            + F.relu(margin + matched - cross).mean()
        )
        if not torch.isfinite(loss):
            raise AuthorityTrainingError("nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def train_and_qualify(config: AuthorityTrainingConfig) -> Path:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if config.device == "cuda" and not torch.cuda.is_available():
        raise AuthorityTrainingError("CUDA was requested but is unavailable")
    device = torch.device(config.device)
    catalog = load_authority_catalog(config.manifest, config.catalog)
    if any(row.split == "test" for row in catalog.clips) is False:
        raise AuthorityTrainingError("catalog must bind all splits before train/val filtering")
    train_specs = build_pair_specs(
        catalog, split="train", seed=config.seed,
        pairs_per_domain=config.train_pairs_per_domain,
    )
    val_specs = build_pair_specs(
        catalog, split="val", seed=config.seed + 1,
        pairs_per_domain=config.val_pairs_per_domain,
    )
    if {spec.split for spec in train_specs} != {"train"} or {spec.split for spec in val_specs} != {"val"}:
        raise AuthorityTrainingError("split enforcement failed")
    train_dataset = AuthorityPairDataset(catalog, train_specs)
    val_dataset = AuthorityPairDataset(catalog, val_specs)
    model = AudioAuthorityScorerV1(config.embedding_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, generator=generator,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    history: list[dict[str, int | float]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: tuple[QualificationMetrics, ...] | None = None
    best_score = float("-inf")
    for epoch in range(config.epochs):
        loss = _train_epoch(
            model, loader, optimizer, device=device, margin=config.ranking_margin,
        )
        metrics = evaluate_authority(
            model, val_dataset, device=device, batch_size=config.batch_size,
        )
        score = min(metric.win_rate for metric in metrics) + min(
            metric.aggregate_margin for metric in metrics
        )
        history.append({"epoch": epoch + 1, "train_loss": loss, "selection_score": score})
        if score > best_score:
            best_score = score
            best_metrics = metrics
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        print(json.dumps({
            "epoch": epoch + 1, "train_loss": loss,
            "metrics": [asdict(metric) for metric in metrics],
        }, sort_keys=True), flush=True)
    if best_state is None or best_metrics is None:
        raise AuthorityTrainingError("training produced no fixed-val selection")
    model.load_state_dict(best_state, strict=True)
    deterministic_metrics = evaluate_authority(
        model, val_dataset, device=device, batch_size=config.batch_size,
    )
    if deterministic_metrics != best_metrics:
        raise AuthorityTrainingError("fixed-val evaluation is nondeterministic")
    config_payload = {
        "seed": config.seed, "embedding_dim": config.embedding_dim,
        "train_pairs_per_domain": config.train_pairs_per_domain,
        "val_pairs_per_domain": config.val_pairs_per_domain, "epochs": config.epochs,
        "batch_size": config.batch_size, "learning_rate": config.learning_rate,
        "ranking_margin": config.ranking_margin,
    }
    provenance = {
        "manifest_sha256": file_sha256(config.manifest),
        "catalog_sha256": catalog.catalog_sha256,
        "cohort_sha256": _cohort_sha(train_specs + val_specs),
        "config_sha256": _canonical_sha(config_payload), "code_sha256": _code_sha(),
        "dependency_sha256": _dependency_sha(),
    }
    config.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": REPORT_SCHEMA, "qualified": False,
        "architecture_id": AudioAuthorityScorerV1.architecture_id,
        "provenance": provenance, "config": config_payload, "history": history,
        "fixed_val_metrics": [asdict(metric) for metric in best_metrics],
        "fixed_val_sample_ids": [spec.sample_id for spec in val_specs],
        "split_counts": {"train": len(train_specs), "val": len(val_specs), "test": 0},
        "negative_provenance": [spec.to_dict() for spec in train_specs + val_specs],
    }
    report_path = config.output_dir / "qualification.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    checkpoint = config.output_dir / "lower_face_audio_authority_scorer_v1.pth"
    save_qualified_authority_checkpoint(
        checkpoint, model=model.cpu(), metrics=best_metrics, provenance=provenance,
    )
    report["qualified"] = True
    report["checkpoint_sha256"] = file_sha256(checkpoint)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return checkpoint


__all__ = [
    "AuthorityTrainingConfig", "AuthorityTrainingError", "evaluate_authority", "train_and_qualify",
]
