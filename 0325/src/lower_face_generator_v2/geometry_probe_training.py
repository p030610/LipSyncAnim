from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .geometry_probe_qualification import GeometryDomainMetrics


@dataclass(frozen=True, slots=True)
class GeometryProbeTrainingError(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class TrainEpochMetrics:
    total_loss: float
    point_loss: float
    teeth_loss: float
    optimizer_steps: int


def canonical_sha256(payload: Mapping[str, str | int | float | bool]) -> str:
    encoded = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def cohort_sha256(sample_ids: Sequence[str]) -> str:
    return hashlib.sha256(("\n".join(sample_ids) + "\n").encode()).hexdigest()


def _move(batch: Mapping[str, torch.Tensor | list[str]], device: torch.device) -> dict[str, torch.Tensor | list[str]]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def train_geometry_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp: bool,
) -> TrainEpochMetrics:
    model.train()
    totals = torch.zeros(3, dtype=torch.float64)
    steps = 0
    for raw_batch in loader:
        batch = _move(raw_batch, device)
        image = batch["image"]
        points_target = batch["points_normalized"]
        teeth_target = batch["teeth_score"]
        if not all(torch.is_tensor(value) for value in (image, points_target, teeth_target)):
            raise GeometryProbeTrainingError(reason="train batch tensors are malformed")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            prediction = model(image)
            point_loss = F.smooth_l1_loss(prediction["points_normalized"], points_target, beta=0.01)
            teeth_loss = F.smooth_l1_loss(prediction["teeth_score"], teeth_target.clamp(0.0, 1.0), beta=0.05)
            loss = point_loss + 0.1 * teeth_loss
        if not torch.isfinite(loss):
            raise GeometryProbeTrainingError(reason="nonfinite geometry probe training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        totals += torch.tensor((float(loss.detach()), float(point_loss.detach()), float(teeth_loss.detach())))
        steps += 1
    if steps == 0:
        raise GeometryProbeTrainingError(reason="train loader produced zero optimizer steps")
    return TrainEpochMetrics(*(float(value / steps) for value in totals), optimizer_steps=steps)


@torch.no_grad()
def evaluate_geometry_probe(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
) -> tuple[GeometryDomainMetrics, ...]:
    model.eval()
    targets: dict[str, list[torch.Tensor]] = {"hdtf": [], "voxceleb2": []}
    predictions: dict[str, list[torch.Tensor]] = {"hdtf": [], "voxceleb2": []}
    teeth_targets: dict[str, list[torch.Tensor]] = {"hdtf": [], "voxceleb2": []}
    teeth_predictions: dict[str, list[torch.Tensor]] = {"hdtf": [], "voxceleb2": []}
    for raw_batch in loader:
        batch = _move(raw_batch, device)
        image = batch["image"]
        point_target = batch["points_normalized"]
        teeth_target = batch["teeth_score"]
        domains = batch["domain"]
        if not all(torch.is_tensor(value) for value in (image, point_target, teeth_target)) or not isinstance(domains, list):
            raise GeometryProbeTrainingError(reason="validation batch is malformed")
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            prediction = model(image)
        for index, domain in enumerate(domains):
            if domain not in targets:
                raise GeometryProbeTrainingError(reason=f"unexpected validation domain: {domain}")
            targets[domain].append(point_target[index].detach().float().cpu())
            predictions[domain].append(prediction["points_normalized"][index].detach().float().cpu())
            teeth_targets[domain].append(teeth_target[index].detach().float().cpu())
            teeth_predictions[domain].append(prediction["teeth_score"][index].detach().float().cpu())
    scale = torch.tensor((319.0, 255.0))
    metrics: list[GeometryDomainMetrics] = []
    for domain in ("hdtf", "voxceleb2"):
        if not targets[domain]:
            raise GeometryProbeTrainingError(reason=f"missing validation domain: {domain}")
        target = torch.stack(targets[domain])
        predicted = torch.stack(predictions[domain])
        teeth_target = torch.stack(teeth_targets[domain]).flatten()
        teeth_predicted = torch.stack(teeth_predictions[domain]).flatten()
        mean_points = target.mean(0, keepdim=True)
        mean_teeth = teeth_target.mean()
        point_error = ((predicted - target) * scale).square().sum(-1).sqrt().mean().item()
        baseline_point = ((mean_points - target) * scale).square().sum(-1).sqrt().mean().item()
        teeth_error = (teeth_predicted - teeth_target).abs().mean().item()
        baseline_teeth = (mean_teeth - teeth_target).abs().mean().item()
        values = (point_error, baseline_point, teeth_error, baseline_teeth)
        if not all(math.isfinite(value) for value in values):
            raise GeometryProbeTrainingError(reason=f"nonfinite validation metric: {domain}")
        metrics.append(GeometryDomainMetrics(
            domain=domain, samples=len(target), mean_point_error_px=point_error,
            mean_point_baseline_error_px=baseline_point, teeth_mae=teeth_error,
            mean_teeth_baseline_mae=baseline_teeth,
        ))
    return tuple(metrics)


__all__ = [
    "GeometryProbeTrainingError",
    "TrainEpochMetrics",
    "canonical_sha256",
    "cohort_sha256",
    "evaluate_geometry_probe",
    "train_geometry_epoch",
]
