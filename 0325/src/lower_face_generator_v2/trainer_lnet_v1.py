from __future__ import annotations
# noqa: SIZE_OK - trainer, gate, and checkpoint contracts share one assigned module.

import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import copy
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, TypedDict

import numpy as np
import torch
import torch.nn as nn
from pydantic import ValidationError

from .contract_lnet_v1 import ARCHITECTURE_ID
from .checkpoint_lnet_v1 import (
    CHECKPOINT_SCHEMA,
    SafeCheckpointError,
    file_sha256,
    load_safe_checkpoint,
    save_safe_checkpoint,
)
from .losses_lnet_v1 import LNetV1Loss, LossContractError, StageId, enabled_terms
from .sampler_lnet_v1 import (
    BalancedCatalogSampler,
    SamplerError,
    SamplerRestoreBinding,
    SamplerState,
)
from .stage_policy_lnet_v1 import CandidateGateConfig, candidate_eligibility
from .promotion_lnet_v1 import PromotionContractError, load_promotion_model


MODEL_INPUT_NAMES: Final = frozenset({
    "source_rgb", "source_masked", "references_rgb", "references_skin_rgb", "target_rgb",
    "target_points_px", "reference_points_px", "geometry81", "source_lip_support_mask",
    "target_lip_support_mask", "direct_rgb_ownership_mask", "safe_reference_skin_mask",
    "mouth_skin_transition_mask", "edit_union_mask", "alpha_target_mask",
    "nose_exclusion_mask", "audio_window",
})
ROW_VALIDITY_NAMES: Final = frozenset({
    "aligned_target_rgb_valid", "geometry_supervision_valid", "audio_supervision_valid",
    "counterfactual_supervision_valid", "temporal_supervision_valid",
})
ConfigValue = str | int | float | bool
CANDIDATE_GATE_SCHEMA = "lower_face_lnet_v1_candidate_gate_v1"


class CheckpointContractError(RuntimeError):
    pass


class TrainingContractError(RuntimeError):
    pass


class NumpyRngState(TypedDict):
    bit_generator: str
    keys: torch.Tensor
    position: int
    has_gauss: int
    cached_gaussian: float


class RngStates(TypedDict):
    python: tuple[int, tuple[int, ...], float | None]
    numpy: NumpyRngState
    torch: torch.Tensor
    cuda: list[torch.Tensor]


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    stage_id: StageId
    model_config: Mapping[str, ConfigValue]
    source_manifest_sha256: str
    index_file_sha256: str
    output_dir: str
    seed: int = 523
    amp: bool = True
    channels_last: bool = False
    gradient_accumulation_steps: int = 1
    gradient_clip_norm: float = 1.0

    def __post_init__(self) -> None:
        enabled_terms(self.stage_id)
        for name, value in (
            ("source_manifest_sha256", self.source_manifest_sha256),
            ("index_file_sha256", self.index_file_sha256),
        ):
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise TrainingContractError(f"{name} must be a lowercase SHA-256")
        if self.gradient_accumulation_steps < 1 or self.gradient_clip_norm <= 0:
            raise TrainingContractError("gradient accumulation and clipping values must be positive")


@dataclass(frozen=True, slots=True)
class TrainerSamplerResume:
    sampler: BalancedCatalogSampler
    cursor: int

    def __post_init__(self) -> None:
        self.sampler.state(self.cursor)


def _canonical_hash(value: Mapping[str, ConfigValue]) -> str:
    payload = json.dumps(dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _rng_states() -> RngStates:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "keys": torch.from_numpy(numpy_state[1].copy()),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(states: RngStates) -> None:
    random.setstate(states["python"])
    numpy_state = states["numpy"]
    np.random.set_state((
        numpy_state["bit_generator"],
        numpy_state["keys"].cpu().numpy().astype(np.uint32, copy=False),
        int(numpy_state["position"]),
        int(numpy_state["has_gauss"]),
        float(numpy_state["cached_gaussian"]),
    ))
    torch.set_rng_state(states["torch"])
    if torch.cuda.is_available() and states["cuda"]:
        torch.cuda.set_rng_state_all(states["cuda"])


def _provenance() -> dict[str, str | bool]:
    def git(*args: str) -> str:
        completed = subprocess.run(("git", *args), check=False, capture_output=True, text=True)
        return completed.stdout.strip() if completed.returncode == 0 else "unavailable"

    return {"git_commit": git("rev-parse", "HEAD"), "worktree_dirty": bool(git("status", "--porcelain")), "platform": platform.platform(), "python": platform.python_version()}


def _dependencies() -> dict[str, str]:
    result = {"torch": str(torch.__version__), "numpy": str(np.__version__)}
    for name in ("tqdm", "pytest"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


class LNetV1Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: LNetV1Loss,
        config: TrainerConfig,
        *,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        scaler: torch.amp.GradScaler | None = None,
        sampler_resume: TrainerSamplerResume | None = None,
    ) -> None:
        if getattr(model, "architecture_id", None) != ARCHITECTURE_ID:
            raise TrainingContractError(f"model architecture must be {ARCHITECTURE_ID}")
        if criterion.config.stage_id != config.stage_id:
            raise TrainingContractError("loss and trainer stage ids must match explicitly")
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.scheduler = scheduler
        self.device = next(model.parameters()).device
        self.criterion = criterion.to(self.device)
        self.scaler = scaler or torch.amp.GradScaler("cuda", enabled=config.amp and self.device.type == "cuda")
        self.sampler_resume = sampler_resume
        self.epoch, self.global_step, self._accumulation_step = 0, 0, 0
        self.best_ranking_value: float | None = None
        self.validations_without_improvement = 0
        self._initial_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        self._initial_scaler_state = copy.deepcopy(self.scaler.state_dict())
        self._initial_scheduler_state = (
            copy.deepcopy(self.scheduler.state_dict()) if self.scheduler is not None else None
        )
        if config.channels_last:
            self.model.to(memory_format=torch.channels_last)

    @property
    def model_config_sha256(self) -> str:
        return _canonical_hash(self.config.model_config)

    @property
    def loss_config_sha256(self) -> str:
        return _canonical_hash(self.criterion.config.to_dict())

    @property
    def component_identities(self) -> dict[str, str]:
        authority = self.criterion.authority_scorer
        syncnet = self.criterion.syncnet
        authority_path = self.criterion.config.audio_authority_checkpoint
        syncnet_path = self.criterion.config.syncnet_checkpoint
        return {
            "audio_authority_scorer_id": str(getattr(authority, "architecture_id", "disabled")),
            "audio_authority_checkpoint_sha256": file_sha256(authority_path) if authority_path else "controlled-test" if authority is not None else "disabled",
            "syncnet_id": str(getattr(syncnet, "architecture_id", syncnet.__class__.__name__ if syncnet is not None else "disabled")),
            "syncnet_checkpoint_sha256": file_sha256(syncnet_path) if syncnet_path else "controlled-test" if syncnet is not None else "disabled",
        }

    def _move(self, batch: Mapping[str, torch.Tensor | list[str]]) -> dict[str, torch.Tensor | list[str]]:
        return {name: value.to(self.device, non_blocking=self.device.type == "cuda") if isinstance(value, torch.Tensor) else value for name, value in batch.items()}

    def _condition_predictions(self, batch: dict[str, torch.Tensor | list[str]]) -> dict[str, torch.Tensor]:
        model_inputs = {
            name: value for name, value in batch.items()
            if name in MODEL_INPUT_NAMES and isinstance(value, torch.Tensor)
        }
        prediction = self.model(**model_inputs)
        terms = self.criterion.terms
        if "geometry_cycle" in terms and "counterfactual_target_points_px" not in batch:
            points = model_inputs["target_points_px"]
            batch["counterfactual_target_points_px"] = points.flip(1)
        if "reference_invariance" in terms:
            permuted = dict(model_inputs)
            counter = dict(model_inputs)
            for name in ("references_rgb", "references_skin_rgb", "reference_points_px"):
                if name in model_inputs:
                    permuted[name] = model_inputs[name].roll(1, 1)
                    counter_name = f"counterfactual_{name}"
                    counter_value = batch.get(counter_name)
                    if not isinstance(counter_value, torch.Tensor):
                        raise LossContractError(f"reference counterfactual requires explicitly supplied {counter_name}")
                    counter[name] = counter_value.to(self.device)
            references = model_inputs["references_rgb"]
            counter_references = counter["references_rgb"]
            pairwise = (references[:, :, None] - counter_references[:, None, :]).abs().mean(dim=(3, 4, 5))
            set_delta = torch.maximum(pairwise.min(dim=2).values.max(dim=1).values, pairwise.min(dim=1).values.max(dim=1).values)
            valid_counter = _tensor_or(batch.get("counterfactual_supervision_valid"), torch.zeros(len(references), dtype=torch.bool, device=self.device)).bool()
            if not valid_counter.any():
                raise LossContractError("reference counterfactual has zero valid rows")
            if torch.any(set_delta[valid_counter] <= self.criterion.config.epsilon):
                raise LossContractError("counterfactual references must be semantically different, not a permutation")
            prediction["reference_permuted_final_output"] = self.model(**permuted)["final_output"]
            prediction["reference_counterfactual_final_output"] = self.model(**counter)["final_output"]
        if "audio_ranking" in terms:
            audio = model_inputs["audio_window"]
            shifted = _tensor_or(batch.get("shifted_audio_window"), audio.roll(3, 1)).to(self.device)
            shuffled = _tensor_or(batch.get("shuffled_audio_window"), audio.flip(1)).to(self.device)
            batch["shifted_audio_window"] = shifted
            batch["shuffled_audio_window"] = shuffled
            shifted_inputs, shuffled_inputs = dict(model_inputs), dict(model_inputs)
            shifted_inputs["audio_window"], shuffled_inputs["audio_window"] = shifted, shuffled
            prediction["audio_shifted_final_output"] = self.model(**shifted_inputs)["final_output"]
            prediction["audio_shuffled_final_output"] = self.model(**shuffled_inputs)["final_output"]
        return prediction

    def _flatten_sequence(self, batch: dict[str, torch.Tensor | list[str]]) -> dict[str, torch.Tensor | list[str]]:
        source = batch.get("source_rgb")
        if not isinstance(source, torch.Tensor) or source.ndim != 5:
            return batch
        batch_size, frames = source.shape[:2]
        flattened: dict[str, torch.Tensor | list[str]] = {}
        for name, value in batch.items():
            if isinstance(value, torch.Tensor) and value.shape[:2] == (batch_size, frames):
                flattened[name] = value.flatten(0, 1)
            elif name in ROW_VALIDITY_NAMES and isinstance(value, torch.Tensor) and value.shape == (batch_size,):
                flattened[name] = value.repeat_interleave(frames)
            else:
                flattened[name] = value
        flattened["sequence_shape"] = torch.tensor((batch_size, frames), device=self.device)
        return flattened

    def train_step(self, batch: Mapping[str, torch.Tensor | list[str]]) -> dict[str, float]:
        self.model.train()
        moved = self._flatten_sequence(self._move(batch))
        if self._accumulation_step == 0:
            self.optimizer.zero_grad(set_to_none=True)
        amp_enabled = self.config.amp and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, enabled=amp_enabled):
            prediction = self._condition_predictions(moved)
            loss, metrics = self.criterion(prediction, moved)
            scaled_loss = loss / self.config.gradient_accumulation_steps
        if not torch.isfinite(loss):
            raise TrainingContractError("non-finite loss")
        self.scaler.scale(scaled_loss).backward()
        self._accumulation_step += 1
        if self._accumulation_step == self.config.gradient_accumulation_steps:
            self.scaler.unscale_(self.optimizer)
            gradients = [parameter.grad for parameter in self.model.parameters() if parameter.grad is not None]
            if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
                raise TrainingContractError("missing or non-finite gradients")
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_norm)
            if not torch.isfinite(norm):
                raise TrainingContractError("non-finite gradient norm")
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scheduler is not None:
                self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self._accumulation_step = 0
            self.global_step += 1
            metrics["gradient_norm"] = float(norm.detach())
        metrics["global_step"] = self.global_step
        return metrics

    def validation_step(self, batch: Mapping[str, torch.Tensor | list[str]]) -> dict[str, float]:
        self.model.eval()
        moved = self._flatten_sequence(self._move(batch))
        amp_enabled = self.config.amp and self.device.type == "cuda"
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type, enabled=amp_enabled
        ):
            prediction = self._condition_predictions(moved)
            loss, metrics = self.criterion(prediction, moved)
        if not torch.isfinite(loss):
            raise TrainingContractError("non-finite validation loss")
        metrics["global_step"] = self.global_step
        return metrics

    def save_checkpoint(self, path: str | Path, *, metrics: Mapping[str, float]) -> Path:
        if self._accumulation_step != 0:
            raise CheckpointContractError("checkpoint save requires an optimizer boundary")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"architecture_id": ARCHITECTURE_ID, "stage_id": self.config.stage_id, "model_config_sha256": self.model_config_sha256, "source_manifest_sha256": self.config.source_manifest_sha256, "index_file_sha256": self.config.index_file_sha256, "loss_config_sha256": self.loss_config_sha256, **self.component_identities}
        gate_config = asdict(CandidateGateConfig())
        candidate_eligible, _ = candidate_eligibility(
            metrics, CandidateGateConfig(), stage_id=self.config.stage_id
        )
        candidate_gate = {"schema_version": CANDIDATE_GATE_SCHEMA, "decision": candidate_eligible, "metrics": dict(metrics), "config": gate_config, "config_sha256": _canonical_hash(gate_config)}
        payload = {"schema_version": CHECKPOINT_SCHEMA, "metadata": metadata, "model_config": dict(self.config.model_config), "loss_config": self.criterion.config.to_dict(), "model": dict(self.model.state_dict()), "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(), "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None, "epoch": self.epoch, "global_step": self.global_step, "accumulation_step": self._accumulation_step, "best_ranking_value": self.best_ranking_value, "validations_without_improvement": self.validations_without_improvement, "rng_states": _rng_states(), "metrics": dict(metrics), "candidate_gate": candidate_gate, "provenance": _provenance(), "dependencies": _dependencies()}
        if self.sampler_resume is not None:
            sampler_state = self.sampler_resume.sampler.state(self.sampler_resume.cursor)
            sampler_binding = self.sampler_resume.sampler.restore_binding(self.sampler_resume.cursor)
            payload["sampler_state"] = sampler_state.model_dump(mode="json")
            metadata["sampler_restore_binding"] = sampler_binding.model_dump(mode="json")
        return save_safe_checkpoint(
            destination,
            payload,
            architecture_id=ARCHITECTURE_ID,
            stage_id=self.config.stage_id,
            source_manifest_sha256=self.config.source_manifest_sha256,
            index_file_sha256=self.config.index_file_sha256,
            model_config_sha256=self.model_config_sha256,
        )

    def promote_from_previous_stage(
        self,
        path: str | Path,
        *,
        expected_sha256: str,
        gate_path: str | Path,
        expected_gate_sha256: str,
    ) -> None:
        history = Path(self.config.output_dir) / "history.jsonl"
        if history.exists() and history.stat().st_size:
            raise CheckpointContractError("promotion target contains stage-local history")
        try:
            model_state = load_promotion_model(
                path,
                expected_checkpoint_sha256=expected_sha256,
                gate_path=gate_path,
                expected_gate_sha256=expected_gate_sha256,
                target_stage=self.config.stage_id,
                target_model_config_sha256=self.model_config_sha256,
                target_state=dict(self.model.state_dict()),
            )
        except PromotionContractError as error:
            raise CheckpointContractError(str(error)) from error
        self.model.load_state_dict(model_state, strict=True)
        self.optimizer.load_state_dict(copy.deepcopy(self._initial_optimizer_state))
        self.scaler.load_state_dict(copy.deepcopy(self._initial_scaler_state))
        if self.scheduler is not None:
            if self._initial_scheduler_state is None:
                raise CheckpointContractError("promotion scheduler reset state is unavailable")
            self.scheduler.load_state_dict(copy.deepcopy(self._initial_scheduler_state))
        self.epoch = 0
        self.global_step = 0
        self._accumulation_step = 0
        self.best_ranking_value = None
        self.validations_without_improvement = 0
        seed_everything(self.config.seed)
        if self.sampler_resume is not None:
            self.sampler_resume = TrainerSamplerResume(
                sampler=self.sampler_resume.sampler,
                cursor=0,
            )

    def load_checkpoint(
        self, path: str | Path, *, expected_sha256: str | None = None
    ) -> None:
        try:
            payload = load_safe_checkpoint(path, expected_sha256=expected_sha256)
        except SafeCheckpointError as error:
            raise CheckpointContractError(str(error)) from error
        if not isinstance(payload, dict) or payload.get("schema_version") != CHECKPOINT_SCHEMA:
            raise CheckpointContractError(
                "checkpoint schema is incompatible; rebuild or migrate the unsafe legacy LNet checkpoint"
            )
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict):
            raise CheckpointContractError("checkpoint metadata is malformed")
        expected = {"architecture_id": ARCHITECTURE_ID, "stage_id": self.config.stage_id, "model_config_sha256": self.model_config_sha256, "source_manifest_sha256": self.config.source_manifest_sha256, "index_file_sha256": self.config.index_file_sha256, "loss_config_sha256": self.loss_config_sha256, **self.component_identities}
        labels = {"architecture_id": "architecture", "stage_id": "stage", "model_config_sha256": "model config", "source_manifest_sha256": "source manifest", "index_file_sha256": "index file", "loss_config_sha256": "loss config", "audio_authority_scorer_id": "audio authority scorer", "audio_authority_checkpoint_sha256": "audio authority checkpoint", "syncnet_id": "SyncNet", "syncnet_checkpoint_sha256": "SyncNet checkpoint"}
        for field, value in expected.items():
            if metadata.get(field) != value:
                raise CheckpointContractError(f"checkpoint {labels[field]} is incompatible")
        required = ("model", "optimizer", "scaler", "rng_states", "epoch", "global_step", "accumulation_step")
        if any(field not in payload for field in required):
            raise CheckpointContractError("checkpoint state is incomplete")
        epoch = payload["epoch"]
        if type(epoch) is not int or epoch < 0:
            raise CheckpointContractError("checkpoint epoch must be a non-negative Python integer")
        global_step = payload["global_step"]
        if type(global_step) is not int or global_step < 0:
            raise CheckpointContractError("checkpoint global_step must be a non-negative Python integer")
        accumulation_step = payload["accumulation_step"]
        if (
            type(accumulation_step) is not int
            or accumulation_step < 0
            or accumulation_step >= self.config.gradient_accumulation_steps
        ):
            raise CheckpointContractError(
                "checkpoint accumulation_step must be a Python integer in "
                f"[0, {self.config.gradient_accumulation_steps})"
            )
        best_ranking_value = payload.get("best_ranking_value")
        if best_ranking_value is not None and type(best_ranking_value) is not float:
            raise CheckpointContractError("checkpoint best_ranking_value must be a float or None")
        validations_without_improvement = payload.get("validations_without_improvement", 0)
        if type(validations_without_improvement) is not int or validations_without_improvement < 0:
            raise CheckpointContractError(
                "checkpoint validations_without_improvement must be a non-negative integer"
            )
        restored_sampler_cursor: int | None = None
        if self.sampler_resume is not None:
            try:
                sampler_state = SamplerState.model_validate(
                    payload.get("sampler_state"), strict=True
                )
                sampler_binding = SamplerRestoreBinding.model_validate(
                    metadata.get("sampler_restore_binding"), strict=True
                )
                restored_sampler_cursor = self.sampler_resume.sampler.require_compatible_state(
                    sampler_state, sampler_binding
                )
            except (ValidationError, SamplerError) as error:
                raise CheckpointContractError(
                    f"checkpoint sampler resume state is incompatible: {error}"
                ) from error
        elif "sampler_state" in payload or "sampler_restore_binding" in metadata:
            raise CheckpointContractError(
                "checkpoint sampler resume requires a configured production sampler"
            )
        self.model.load_state_dict(payload["model"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scaler.load_state_dict(payload["scaler"])
        if self.scheduler is not None:
            if payload.get("scheduler") is None:
                raise CheckpointContractError("checkpoint scheduler state is missing")
            self.scheduler.load_state_dict(payload["scheduler"])
        self.epoch = epoch
        self.global_step = global_step
        self._accumulation_step = accumulation_step
        self.best_ranking_value = best_ranking_value
        self.validations_without_improvement = validations_without_improvement
        _restore_rng(payload["rng_states"])
        if restored_sampler_cursor is not None and self.sampler_resume is not None:
            self.sampler_resume = TrainerSamplerResume(
                sampler=self.sampler_resume.sampler,
                cursor=restored_sampler_cursor,
            )


def _tensor_or(value: torch.Tensor | list[str] | None, fallback: torch.Tensor) -> torch.Tensor:
    return value if isinstance(value, torch.Tensor) else fallback


__all__ = ["CANDIDATE_GATE_SCHEMA", "CHECKPOINT_SCHEMA", "CandidateGateConfig", "CheckpointContractError", "LNetV1Trainer", "TrainerConfig", "TrainerSamplerResume", "TrainingContractError", "candidate_eligibility", "file_sha256", "seed_everything"]
