from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from typing_extensions import Self

from .checkpoint_lnet_v1 import (
    CHECKPOINT_SCHEMA,
    SafeCheckpointError,
    file_sha256,
    load_safe_checkpoint,
)
from .contract_lnet_v1 import ARCHITECTURE_ID
from .losses_lnet_v1 import StageId


STAGES: tuple[StageId, ...] = ("M0", "M1", "M2", "M3", "M4", "M5")


class PromotionContractError(RuntimeError):
    pass


class PromotionGate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    schema_version: Literal["lower_face_lnet_v1_promotion_gate_v1"]
    decision: Literal[True]
    stage_id: StageId
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    architecture_id: Literal["lower_face_lnet_v1_wav2vec_exclusive"]
    model_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def require_authority_architecture(self) -> Self:
        if self.architecture_id != ARCHITECTURE_ID:
            raise PromotionContractError("promotion architecture is incompatible")
        return self


def load_promotion_model(
    checkpoint_path: str | Path,
    *,
    expected_checkpoint_sha256: str,
    gate_path: str | Path,
    expected_gate_sha256: str,
    target_stage: StageId,
    target_model_config_sha256: str,
    target_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    checkpoint = Path(checkpoint_path)
    if checkpoint.name != "checkpoint_best.pth":
        raise PromotionContractError("promotion requires immutable checkpoint_best.pth")
    if file_sha256(gate_path) != expected_gate_sha256:
        raise PromotionContractError("promotion gate SHA-256 mismatch")
    try:
        gate = PromotionGate.model_validate_json(Path(gate_path).read_text(encoding="utf-8"), strict=True)
    except (OSError, UnicodeDecodeError, ValidationError) as error:
        raise PromotionContractError(f"promotion gate is malformed: {error}") from error
    target_index = STAGES.index(target_stage)
    if target_index == 0 or STAGES[target_index - 1] != gate.stage_id:
        raise PromotionContractError("promotion source must be the immediately previous stage")
    if gate.checkpoint_sha256 != expected_checkpoint_sha256:
        raise PromotionContractError("promotion gate checkpoint hash is stale")
    if gate.model_config_sha256 != target_model_config_sha256:
        raise PromotionContractError("promotion model config is incompatible")
    sidecar_path = checkpoint.with_name(checkpoint.name + ".json")
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PromotionContractError("promotion checkpoint sidecar is missing or malformed") from error
    expected_sidecar = {
        "checkpoint_sha256": expected_checkpoint_sha256,
        "architecture_id": ARCHITECTURE_ID,
        "stage_id": gate.stage_id,
        "model_config_sha256": target_model_config_sha256,
        "schema_version": CHECKPOINT_SCHEMA,
    }
    if any(sidecar.get(name) != value for name, value in expected_sidecar.items()):
        raise PromotionContractError("promotion checkpoint sidecar is incompatible or stale")
    try:
        payload = load_safe_checkpoint(checkpoint, expected_sha256=expected_checkpoint_sha256)
    except SafeCheckpointError as error:
        raise PromotionContractError(str(error)) from error
    metadata = payload.get("metadata")
    model = payload.get("model")
    candidate_gate = payload.get("candidate_gate")
    provenance = payload.get("provenance")
    if not isinstance(metadata, dict) or not isinstance(model, dict):
        raise PromotionContractError("promotion checkpoint model state is incomplete")
    if (
        not isinstance(candidate_gate, dict)
        or candidate_gate.get("decision") is not True
        or candidate_gate.get("schema_version") != "lower_face_lnet_v1_candidate_gate_v1"
    ):
        raise PromotionContractError("promotion checkpoint does not contain a passing candidate gate")
    if not isinstance(provenance, dict) or not {
        "git_commit", "worktree_dirty", "platform", "python"
    } <= provenance.keys():
        raise PromotionContractError("promotion checkpoint provenance is incomplete")
    if any(metadata.get(name) != value for name, value in (
        ("architecture_id", ARCHITECTURE_ID),
        ("stage_id", gate.stage_id),
        ("model_config_sha256", target_model_config_sha256),
    )):
        raise PromotionContractError("promotion checkpoint metadata is incompatible")
    if model.keys() != target_state.keys():
        raise PromotionContractError("promotion model parameter names are incompatible")
    parsed: dict[str, torch.Tensor] = {}
    for name, expected in target_state.items():
        observed = model.get(name)
        if not isinstance(observed, torch.Tensor) or observed.shape != expected.shape or observed.dtype != expected.dtype:
            raise PromotionContractError(f"promotion model tensor is incompatible: {name}")
        parsed[name] = observed
    return parsed


__all__ = ["PromotionContractError", "PromotionGate", "load_promotion_model"]
