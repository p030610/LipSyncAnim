from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import torch
from torch.utils.data import DataLoader, Dataset

from .audio_authority_loader_v3 import (
    BoundRuntimeProfileV3,
    loader_settings_from_profile_v3,
)
from .audio_authority_metrics_v2 import DomainMetricsV2
from .audio_authority_model_v3 import (
    AuthorityDistancesV3,
    SequenceAuthorityScorerV3,
    authority_ranking_loss_v3,
)
from .audio_authority_transaction_v3 import SeedQualificationV3
from .audio_authority_types_v2 import AuthorityTensorSampleV2

MODEL_SEEDS_V3: Final = frozenset({1701, 2701})


@dataclass(frozen=True, slots=True)
class AuthorityTrainingV3Error(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class SeedTrainingConfigV3:
    device: str
    model_seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    runtime_profile: BoundRuntimeProfileV3


def _tensor(
    batch: Mapping[str, torch.Tensor | Sequence[str]], name: str
) -> torch.Tensor:
    value = batch.get(name)
    if not isinstance(value, torch.Tensor):
        raise AuthorityTrainingV3Error(reason=f"missing authority tensor: {name}")
    return value


def score_authority_batch_v3(
    model: SequenceAuthorityScorerV3,
    batch: Mapping[str, torch.Tensor | Sequence[str]],
    *,
    device: torch.device,
    nonblocking: bool = False,
) -> AuthorityDistancesV3:
    def move(name: str) -> torch.Tensor:
        return _tensor(batch, name).to(device, non_blocking=nonblocking)

    audio = move("matched_audio")
    geometry = move("matched_geometry_sequence")
    return AuthorityDistancesV3(
        matched=model(audio, geometry, diagnostic_geometry81=move("center_geometry81")),
        temporal=model(move("temporal_audio"), geometry),
        cross=model(move("cross_audio"), geometry),
        order=model(move("order_audio"), geometry),
        swap=model(audio, move("geometry_swap_sequence")),
    )


def _domain_metrics(
    domain: str, values: list[tuple[float, float, float, float, float]]
) -> DomainMetricsV2:
    tensor = torch.tensor(values, dtype=torch.float64)
    if tensor.ndim != 2 or tensor.shape[0] == 0 or tensor.shape[1] != 5:
        raise AuthorityTrainingV3Error(reason=f"fixed val is missing domain: {domain}")
    matched, temporal, cross, order, swap = tensor.unbind(dim=1)
    wins = (matched < temporal) & (matched < cross)
    margins = (temporal + cross) * 0.5 - matched
    return DomainMetricsV2(
        domain=domain, pair_count=len(values), win_count=int(wins.sum()),
        matched_mean=float(matched.mean()), temporal_mean=float(temporal.mean()),
        cross_mean=float(cross.mean()), order_mean=float(order.mean()),
        swap_mean=float(swap.mean()),
        win_rate=float(wins.to(torch.float64).mean()),
        aggregate_margin=float(margins.mean()),
    )


@torch.inference_mode()
def evaluate_authority_v3(
    model: SequenceAuthorityScorerV3,
    dataset: Dataset[AuthorityTensorSampleV2],
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[DomainMetricsV2, ...]:
    if batch_size <= 0:
        raise AuthorityTrainingV3Error(reason="evaluation batch size must be positive")
    model.eval()
    values: dict[str, list[tuple[float, float, float, float, float]]] = {
        "hdtf": [], "voxceleb2": [],
    }
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for batch in loader:
        distances = score_authority_batch_v3(model, batch, device=device)
        domains = batch.get("domain")
        if not isinstance(domains, Sequence) or isinstance(domains, (str, bytes)):
            raise AuthorityTrainingV3Error(reason="fixed val domains are malformed")
        for index, domain in enumerate(domains):
            if not isinstance(domain, str) or domain not in values:
                raise AuthorityTrainingV3Error(reason=f"unexpected fixed val domain: {domain}")
            values[domain].append((
                float(distances.matched[index].detach().cpu()),
                float(distances.temporal[index].detach().cpu()),
                float(distances.cross[index].detach().cpu()),
                float(distances.order[index].detach().cpu()),
                float(distances.swap[index].detach().cpu()),
            ))
    return tuple(_domain_metrics(domain, values[domain]) for domain in ("hdtf", "voxceleb2"))


def _train_epoch(
    model: SequenceAuthorityScorerV3,
    loader: DataLoader[AuthorityTensorSampleV2],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    nonblocking: bool,
) -> float:
    model.train()
    values: list[float] = []
    for batch in loader:
        distances = score_authority_batch_v3(
            model, batch, device=device, nonblocking=nonblocking
        )
        loss = authority_ranking_loss_v3(distances)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        values.append(float(loss.detach().cpu()))
    history = torch.tensor(values, dtype=torch.float64)
    if history.numel() == 0 or not torch.isfinite(history).all():
        raise AuthorityTrainingV3Error(reason="training loss history is empty or nonfinite")
    return float(history.mean())


def train_seed_authority_v3(
    train_dataset: Dataset[AuthorityTensorSampleV2],
    val_dataset: Dataset[AuthorityTensorSampleV2],
    config: SeedTrainingConfigV3,
) -> SeedQualificationV3:
    if (
        config.model_seed not in MODEL_SEEDS_V3 or config.epochs <= 0
        or config.batch_size <= 0 or config.learning_rate <= 0
    ):
        raise AuthorityTrainingV3Error(reason="schedule or registered model seed is invalid")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise AuthorityTrainingV3Error(reason="CUDA was requested but is unavailable")
    settings = loader_settings_from_profile_v3(config.runtime_profile)
    torch.manual_seed(config.model_seed)
    device = torch.device(config.device)
    model = SequenceAuthorityScorerV3().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=1e-4
    )
    generator = torch.Generator().manual_seed(config.model_seed)
    loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        generator=generator, num_workers=settings.num_workers, pin_memory=True,
        prefetch_factor=settings.prefetch_factor,
        persistent_workers=settings.persistent_workers,
    )
    best_score = (float("-inf"), float("-inf"))
    best_state: Mapping[str, torch.Tensor] | None = None
    best_metrics: tuple[DomainMetricsV2, ...] | None = None
    history: list[float] = []
    for _epoch in range(config.epochs):
        history.append(_train_epoch(
            model, loader, optimizer, device, config.runtime_profile.nonblocking_cuda
        ))
        metrics = evaluate_authority_v3(
            model, val_dataset, device=device, batch_size=config.batch_size
        )
        score = (
            min(metric.win_rate for metric in metrics),
            min(metric.aggregate_margin for metric in metrics),
        )
        if score > best_score:
            best_score, best_metrics = score, metrics
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
    if best_state is None or best_metrics is None:
        raise AuthorityTrainingV3Error(reason="training produced no fixed-val candidate")
    model.load_state_dict(best_state, strict=True)
    repeated = evaluate_authority_v3(
        model, val_dataset, device=device, batch_size=config.batch_size
    )
    return SeedQualificationV3(
        model_seed=config.model_seed, model_state=best_state,
        metrics=best_metrics, history=tuple(history),
        fixed_val_repeat_equal=repeated == best_metrics,
        selection_score=best_score,
    )


__all__ = [
    "AuthorityTrainingV3Error", "SeedTrainingConfigV3", "evaluate_authority_v3",
    "score_authority_batch_v3", "train_seed_authority_v3",
]
