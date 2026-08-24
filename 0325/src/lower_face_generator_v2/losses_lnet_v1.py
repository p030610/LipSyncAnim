from __future__ import annotations
# noqa: SIZE_OK - staged loss contracts intentionally remain in the assigned module.

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .checkpoint_lnet_v1 import SafeCheckpointError, load_safe_checkpoint
from .geometry_probe_checkpoint import GeometryProbeCheckpointError, load_geometry_probe_checkpoint


StageId = Literal["M0", "M1", "M2", "M3", "M4", "M5"]
STAGE_TERMS: Final = {
    "M0": frozenset({"regional_rgb"}),
    "M1": frozenset({"regional_rgb", "oral_detail"}),
    "M2": frozenset({"regional_rgb", "oral_detail", "geometry_cycle", "geometry_ranking", "reference_invariance"}),
    "M3": frozenset({"regional_rgb", "oral_detail", "geometry_cycle", "geometry_ranking", "reference_invariance", "audio_ranking"}),
    "M4": frozenset({"regional_rgb", "oral_detail", "geometry_cycle", "geometry_ranking", "reference_invariance", "audio_ranking", "syncnet", "temporal"}),
    "M5": frozenset({"regional_rgb", "oral_detail", "geometry_cycle", "geometry_ranking", "reference_invariance", "audio_ranking", "syncnet", "temporal"}),
}


class LossContractError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class LNetV1LossConfig:
    stage_id: StageId
    direct_weight: float = 2.0
    reference_weight: float = 1.0
    transition_weight: float = 1.5
    composite_weight: float = 1.0
    oral_detail_weight: float = 0.25
    geometry_cycle_weight: float = 0.5
    geometry_ranking_weight: float = 0.25
    reference_invariance_weight: float = 0.2
    audio_ranking_weight: float = 0.3
    temporal_weight: float = 0.1
    syncnet_weight: float = 0.1
    ranking_margin: float = 0.05
    geometry_probe_enabled: bool = False
    geometry_probe_checkpoint: str = ""
    geometry_probe_checkpoint_sha256: str = ""
    geometry_probe_architecture_id: str = ""
    geometry_probe_manifest_sha256: str = ""
    geometry_probe_catalog_sha256: str = ""
    geometry_probe_cohort_sha256: str = ""
    geometry_probe_config_sha256: str = ""
    geometry_probe_code_sha256: str = ""
    audio_authority_checkpoint: str = ""
    audio_authority_checkpoint_sha256: str = ""
    syncnet_enabled: bool = False
    syncnet_checkpoint: str = ""
    syncnet_checkpoint_sha256: str = ""
    epsilon: float = 1e-6

    def to_dict(self) -> dict[str, str | float | bool]:
        return asdict(self)


def enabled_terms(stage_id: str) -> frozenset[str]:
    try:
        return STAGE_TERMS[stage_id]
    except KeyError as error:
        raise LossContractError(f"Unknown explicit stage id {stage_id!r}; expected M0-M5") from error


def _row_mask(batch: Mapping[str, torch.Tensor | list[str]], name: str, rows: int, device: torch.device) -> torch.Tensor:
    value = batch.get(name)
    if not isinstance(value, torch.Tensor) or value.shape != (rows,) or value.dtype != torch.bool:
        raise LossContractError(f"{name} must be a bool tensor with shape [{rows}]")
    return value.to(device=device)


def _tensor(mapping: Mapping[str, torch.Tensor | list[str]], name: str) -> torch.Tensor:
    value = mapping.get(name)
    if not isinstance(value, torch.Tensor):
        raise LossContractError(f"Missing tensor {name!r}")
    return value


def _masked_l1(value: torch.Tensor, support: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, float]:
    mask = support * valid[:, None, None, None].to(support.dtype)
    pixels = mask.sum()
    if pixels.item() <= 0:
        return value.sum() * 0, 0.0
    return (value.abs() * mask).sum() / (pixels * value.shape[1]), float(pixels.detach())


def _laplacian(value: torch.Tensor) -> torch.Tensor:
    channels = value.shape[1]
    kernel = value.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]]).view(1, 1, 3, 3)
    return F.conv2d(value, kernel.expand(channels, 1, 3, 3), padding=1, groups=channels)


def _appearance_feature(image: torch.Tensor) -> torch.Tensor:
    return image.mean(dim=(2, 3))


class AudioAuthorityScorerV1(nn.Module):
    architecture_id: Final = "lower_face_audio_authority_scorer_v1"

    def __init__(self, embedding_dim: int = 64) -> None:
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(3, 16, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(16, 32, 5, 2, 2),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, embedding_dim),
        )
        self.audio = nn.Sequential(
            nn.Linear(768, 128),
            nn.SiLU(),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, frames: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        visual_embedding = F.normalize(self.visual(frames), dim=1)
        audio_embedding = F.normalize(self.audio(audio.mean(dim=1)), dim=1)
        return 1 - F.cosine_similarity(visual_embedding, audio_embedding, dim=1)


class LNetV1Loss(nn.Module):
    def __init__(
        self,
        config: LNetV1LossConfig,
        *,
        geometry_probe: nn.Module | None = None,
        authority_scorer: nn.Module | None = None,
        syncnet: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.terms = enabled_terms(config.stage_id)
        self.geometry_probe = geometry_probe
        self.authority_scorer = authority_scorer
        self.syncnet = syncnet
        if "geometry_cycle" in self.terms and self.geometry_probe is None:
            if not config.geometry_probe_enabled or not config.geometry_probe_checkpoint:
                raise LossContractError("M2-M5 geometry losses require a compatible frozen geometry probe checkpoint")
            self.geometry_probe = self._load_geometry_probe(Path(config.geometry_probe_checkpoint), config)
        if "audio_ranking" in self.terms:
            if self.authority_scorer is None:
                if not config.audio_authority_checkpoint:
                    raise LossContractError("M3-M5 require a compatible frozen output-conditioned audio authority scorer")
                self.authority_scorer = self._load_authority_scorer(
                    Path(config.audio_authority_checkpoint),
                    config.audio_authority_checkpoint_sha256,
                )
            if getattr(self.authority_scorer, "architecture_id", None) != "lower_face_audio_authority_scorer_v1":
                raise LossContractError("incompatible audio authority scorer module")
            if not config.audio_authority_checkpoint and not getattr(self.authority_scorer, "controlled_test_component", False):
                raise LossContractError("production audio authority scorer requires a checkpoint identity")
        if "syncnet" in self.terms:
            if not config.syncnet_enabled or self.syncnet is None:
                raise LossContractError("M4/M5 require enabled compatible frozen SyncNet")
            compatible = getattr(self.syncnet, "num_frames", None) == 16 and (
                getattr(self.syncnet, "architecture_id", None) == "stable_syncnet_v1"
                or self.syncnet.__class__.__name__ == "StableSyncNetLoss"
            )
            if not compatible:
                raise LossContractError("incompatible SyncNet module; Stable SyncNet sequence16 interface is required")
            if not config.syncnet_checkpoint and not getattr(self.syncnet, "controlled_test_component", False):
                raise LossContractError("production SyncNet requires a checkpoint identity")
        elif config.syncnet_enabled:
            raise LossContractError("Stable SyncNet can only be enabled in M4 or M5")
        for component in (self.geometry_probe, self.authority_scorer, self.syncnet):
            if component is not None:
                component.requires_grad_(False).eval()

    @staticmethod
    def _load_geometry_probe(path: Path, config: LNetV1LossConfig) -> nn.Module:
        if not path.is_file():
            raise LossContractError(f"geometry probe checkpoint does not exist: {path}")
        try:
            return load_geometry_probe_checkpoint(
                path,
                expected_sha256=config.geometry_probe_checkpoint_sha256,
                expected_architecture_id=config.geometry_probe_architecture_id,
                expected_manifest_sha256=config.geometry_probe_manifest_sha256,
                expected_catalog_sha256=config.geometry_probe_catalog_sha256,
                expected_cohort_sha256=config.geometry_probe_cohort_sha256,
                expected_config_sha256=config.geometry_probe_config_sha256,
                expected_code_sha256=config.geometry_probe_code_sha256,
            )
        except GeometryProbeCheckpointError as error:
            raise LossContractError(f"incompatible geometry probe checkpoint rejected: {error}") from error

    @staticmethod
    def _load_authority_scorer(path: Path, expected_sha256: str) -> nn.Module:
        if not path.is_file():
            raise LossContractError(f"audio authority scorer checkpoint does not exist: {path}")
        try:
            payload = load_safe_checkpoint(path, expected_sha256=expected_sha256)
        except SafeCheckpointError as error:
            raise LossContractError(f"audio authority scorer checkpoint rejected: {error}") from error
        if not isinstance(payload, dict) or payload.get("architecture_id") != AudioAuthorityScorerV1.architecture_id:
            raise LossContractError(f"incompatible audio authority scorer checkpoint: {path}")
        model = AudioAuthorityScorerV1(int(payload.get("embedding_dim", 64)))
        state = payload.get("model")
        if not isinstance(state, dict):
            raise LossContractError(f"incompatible audio authority scorer checkpoint state: {path}")
        model.load_state_dict(state, strict=True)
        return model

    def train(self, mode: bool = True) -> LNetV1Loss:
        super().train(mode)
        if self.geometry_probe is not None:
            self.geometry_probe.eval()
        if self.authority_scorer is not None:
            self.authority_scorer.eval()
        if self.syncnet is not None:
            self.syncnet.eval()
        return self

    def forward(
        self,
        prediction: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor | list[str]],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        final = _tensor(prediction, "final_output")
        target = _tensor(batch, "target_rgb").to(final)
        rows = final.shape[0]
        valid_rgb = _row_mask(batch, "aligned_target_rgb_valid", rows, final.device)
        if not valid_rgb.any():
            raise LossContractError("zero valid aligned RGB rows for regional reconstruction")
        cfg = self.config
        metrics: dict[str, float] = {
            "valid_rgb_rows": int(valid_rgb.sum()),
            "audio_authority_enabled": float("audio_ranking" in self.terms),
            "syncnet_enabled": float("syncnet" in self.terms),
        }
        total = final.sum() * 0
        branches = (
            ("direct_mouth_rgb", "direct_rgb_ownership_mask", "direct_rgb", cfg.direct_weight),
            ("reference_skin_rgb", "safe_reference_skin_mask", "reference_rgb", cfg.reference_weight),
            ("transition_rgb", "mouth_skin_transition_mask", "transition_rgb", cfg.transition_weight),
            ("final_output", "edit_union_mask", "composite_rgb", cfg.composite_weight),
        )
        for output_name, support_name, metric_name, weight in branches:
            term, pixels = _masked_l1(_tensor(prediction, output_name) - target, _tensor(batch, support_name).to(final), valid_rgb)
            total = total + weight * term
            metrics[metric_name] = float(term.detach())
            metrics[metric_name.replace("_rgb", "_support_pixels")] = pixels
        ownership = torch.cat(tuple(_tensor(batch, name).to(final) for name in (
            "direct_rgb_ownership_mask", "safe_reference_skin_mask", "mouth_skin_transition_mask"
        )), dim=1).sum(dim=1, keepdim=True)
        edit = _tensor(batch, "edit_union_mask").to(final)
        alpha = _tensor(prediction, "alpha").to(final)
        nose = _tensor(batch, "nose_exclusion_mask").to(final)
        metrics.update(
            ownership_overlap=float(F.relu(ownership - 1).max().detach()),
            ownership_unassigned=float(((edit > 0.5) & (ownership < 0.999)).float().mean().detach()),
            nose_error=float((alpha * nose).abs().max().detach()),
            exterior_error=float(((final - _tensor(batch, "source_rgb").to(final)) * (1 - edit)).abs().max().detach()),
        )
        if "oral_detail" in self.terms:
            detail, _ = _masked_l1(_laplacian(final) - _laplacian(target), _tensor(batch, "oral_cavity_mask").to(final), valid_rgb)
            total = total + cfg.oral_detail_weight * detail
            metrics["local_laplacian_detail"] = float(detail.detach())
        if "geometry_cycle" in self.terms:
            total = self._geometry_terms(total, metrics, final, batch)
            total = self._reference_terms(total, metrics, prediction, batch)
        if "audio_ranking" in self.terms:
            valid_audio = _row_mask(batch, "audio_supervision_valid", rows, final.device)
            if not valid_audio.any():
                raise LossContractError("zero valid audio authority rows")
            assert self.authority_scorer is not None
            matched_audio = _tensor(batch, "audio_window").to(final)[valid_audio]
            shifted_output = _tensor(prediction, "audio_shifted_final_output").to(final)[valid_audio]
            shuffled_output = _tensor(prediction, "audio_shuffled_final_output").to(final)[valid_audio]
            matched_score = self.authority_scorer(final[valid_audio], matched_audio).mean()
            shifted_score = self.authority_scorer(shifted_output, matched_audio).mean()
            shuffled_score = self.authority_scorer(shuffled_output, matched_audio).mean()
            corrupt_score = 0.5 * (shifted_score + shuffled_score)
            response_delta = 0.5 * (
                (final[valid_audio] - shifted_output).abs().mean()
                + (final[valid_audio] - shuffled_output).abs().mean()
            )
            ranking = F.relu(cfg.ranking_margin + matched_score - corrupt_score)
            total = total + cfg.audio_ranking_weight * ranking
            metrics.update(audio_matched_score=float(matched_score.detach()), audio_corrupt_score=float(corrupt_score.detach()), audio_authority_margin=float((corrupt_score - matched_score).detach()), audio_response_delta=float(response_delta.detach()), valid_audio_rows=int(valid_audio.sum()))
        if "temporal" in self.terms:
            temporal_valid = _row_mask(batch, "temporal_supervision_valid", rows, final.device)
            sequence_shape = batch.get("sequence_shape")
            if isinstance(sequence_shape, torch.Tensor) and sequence_shape.numel() == 2 and temporal_valid.any():
                batch_size, frames = (int(value) for value in sequence_shape.tolist())
                clip = final.view(batch_size, frames, *final.shape[1:])
                temporal = (clip[:, 1:] - clip[:, :-1]).abs().mean()
            else:
                temporal = final.sum() * 0
            total = total + cfg.temporal_weight * temporal
            metrics["temporal"] = float(temporal.detach())
        if "syncnet" in self.terms:
            sequence_shape = batch.get("sequence_shape")
            if not isinstance(sequence_shape, torch.Tensor) or sequence_shape.numel() != 2:
                raise LossContractError("M4/M5 require sequence16 data")
            batch_size, frames = (int(value) for value in sequence_shape.tolist())
            if frames != 16 or final.shape[0] != batch_size * frames:
                raise LossContractError("M4/M5 require sequence16 data")
            if self.syncnet is None or "syncnet_mel" not in batch:
                raise LossContractError("enabled Stable SyncNet requires sequence16 face clip and mel inputs")
            face_clip = final.view(batch_size, frames, *final.shape[1:])
            sync_loss, similarity = self.syncnet(face_clip, _tensor(batch, "syncnet_mel").to(final))
            total = total + cfg.syncnet_weight * sync_loss
            metrics.update(syncnet_loss=float(sync_loss.detach()), syncnet_similarity=float(similarity.detach()), valid_syncnet_rows=batch_size)
        if not torch.isfinite(total):
            raise LossContractError("non-finite total loss")
        metrics["total"] = float(total.detach())
        return total, metrics

    def _geometry_terms(self, total: torch.Tensor, metrics: dict[str, float], final: torch.Tensor, batch: Mapping[str, torch.Tensor | list[str]]) -> torch.Tensor:
        assert self.geometry_probe is not None
        valid = _row_mask(batch, "geometry_supervision_valid", len(final), final.device)
        observed = self.geometry_probe(final)
        height, width = final.shape[-2:]
        scale = final.new_tensor((width - 1, height - 1))
        target = _tensor(batch, "target_points_px").to(final) / scale
        corrupt = _tensor(batch, "counterfactual_target_points_px").to(final) / scale
        points = observed["points_normalized"]
        matched = (points[valid] - target[valid]).abs().mean()
        corrupt_score = (points[valid] - corrupt[valid]).abs().mean()
        ranking = F.relu(self.config.ranking_margin + matched - corrupt_score)
        teeth = F.l1_loss(observed["teeth_score"][valid], _tensor(batch, "teeth_score").to(final)[valid])
        total = total + self.config.geometry_cycle_weight * (matched + teeth) + self.config.geometry_ranking_weight * ranking
        metrics.update(geometry_cycle=float(matched.detach()), teeth_raster_consistency=float(teeth.detach()), geometry_matched_score=float(matched.detach()), geometry_corrupt_score=float(corrupt_score.detach()), geometry_authority_margin=float((corrupt_score - matched).detach()), valid_geometry_rows=int(valid.sum()))
        return total

    def _reference_terms(self, total: torch.Tensor, metrics: dict[str, float], prediction: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor | list[str]]) -> torch.Tensor:
        final = _tensor(prediction, "final_output")
        permuted = _tensor(prediction, "reference_permuted_final_output")
        counter = _tensor(prediction, "reference_counterfactual_final_output")
        valid = _row_mask(batch, "counterfactual_supervision_valid", len(final), final.device)
        if not valid.any():
            raise LossContractError("reference counterfactual has zero valid rows")
        identity = _tensor(batch, "references_rgb").to(final).mean(dim=(1, 3, 4))
        matched = F.l1_loss(_appearance_feature(final)[valid], identity[valid])
        corrupt = F.l1_loss(_appearance_feature(counter)[valid], identity[valid])
        permutation = F.l1_loss(final[valid], permuted[valid])
        counter_delta = (counter[valid] - final[valid]).abs().mean()
        contrast = F.relu(self.config.ranking_margin + matched - corrupt)
        term = permutation + contrast
        metrics.update(reference_invariance=float(permutation.detach()), reference_identity_matched=float(matched.detach()), reference_identity_corrupt=float(corrupt.detach()), reference_counterfactual_delta=float(counter_delta.detach()), valid_reference_counterfactual_rows=int(valid.sum()))
        return total + self.config.reference_invariance_weight * term


__all__ = ["AudioAuthorityScorerV1", "LNetV1Loss", "LNetV1LossConfig", "LossContractError", "StageId", "enabled_terms"]
