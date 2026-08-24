from __future__ import annotations
# noqa: SIZE_OK - T4 training regressions are intentionally kept in the assigned test module.

import copy
import json
import random
from pathlib import Path
from typing import Literal
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn
from typing_extensions import assert_never

from lower_face_generator_v2.contract_lnet_v1 import ARCHITECTURE_ID
from lower_face_generator_v2.catalog_lnet_v1 import CatalogBuildConfig, build_clip_catalog
from lower_face_generator_v2.losses_lnet_v1 import (
    AudioAuthorityScorerV1,
    LNetV1Loss,
    LNetV1LossConfig,
    LossContractError,
    enabled_terms,
)
from lower_face_generator_v2.trainer_lnet_v1 import (
    CANDIDATE_GATE_SCHEMA,
    CHECKPOINT_SCHEMA,
    CandidateGateConfig,
    CheckpointContractError,
    LNetV1Trainer,
    TrainerConfig,
    TrainerSamplerResume,
    candidate_eligibility,
    file_sha256,
    seed_everything,
)
from lower_face_generator_v2.sampler_lnet_v1 import BalancedCatalogSampler, SamplerConfig, StageId


class TinyRenderer(nn.Module):
    architecture_id = ARCHITECTURE_ID

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.25))

    def forward(self, **batch: torch.Tensor) -> dict[str, torch.Tensor]:
        source = batch["source_rgb"]
        edit = batch["edit_union_mask"]
        value = torch.sigmoid(self.weight) * torch.ones_like(source)
        final = source * (1 - edit) + value * edit
        return {
            "direct_mouth_rgb": value,
            "reference_skin_rgb": value,
            "transition_rgb": value,
            "completed_lower_face": value * edit,
            "final_output": final,
            "alpha": edit,
            "identity_token": value.mean((2, 3)),
        }


class ControlledProbe(nn.Module):
    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        value = image.mean((1, 2, 3))
        points = value[:, None, None].expand(-1, 93, 2)
        return {"points_normalized": points, "teeth_score": value[:, None]}


class ControlledAuthorityScorer(nn.Module):
    architecture_id = "lower_face_audio_authority_scorer_v1"
    controlled_test_component = True

    def forward(self, frames: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        visual = frames.mean(dim=(1, 2, 3))
        acoustic = audio[:, :, :3].mean(dim=(1, 2))
        return (visual - acoustic).abs()


class ControlledSyncNet(nn.Module):
    architecture_id = "stable_syncnet_v1"
    controlled_test_component = True
    num_frames = 16

    def forward(self, frames: torch.Tensor, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        similarity = 1 - (frames.mean() - mel.mean()).abs()
        return 1 - similarity, similarity


class AudioResponsiveRenderer(TinyRenderer):
    def forward(self, **batch: torch.Tensor) -> dict[str, torch.Tensor]:
        source = batch["source_rgb"]
        edit = batch["edit_union_mask"]
        acoustic = batch["audio_window"][:, :, :3].mean(dim=(1, 2))
        value = (acoustic + self.weight * 0)[:, None, None, None].expand_as(source)
        final = source * (1 - edit) + value * edit
        return {
            "direct_mouth_rgb": value,
            "reference_skin_rgb": value,
            "transition_rgb": value,
            "completed_lower_face": value * edit,
            "final_output": final,
            "alpha": edit,
            "identity_token": value.mean((2, 3)),
        }


class RecordingRenderer(TinyRenderer):
    def __init__(self) -> None:
        super().__init__()
        self.seen_inputs: list[frozenset[str]] = []

    def forward(self, **batch: torch.Tensor) -> dict[str, torch.Tensor]:
        self.seen_inputs.append(frozenset(batch))
        return super().forward(**batch)


class ReferenceResponsiveRenderer(TinyRenderer):
    def forward(self, **batch: torch.Tensor) -> dict[str, torch.Tensor]:
        source = batch["source_rgb"]
        edit = batch["edit_union_mask"]
        references = batch["references_rgb"].mean(dim=1)
        value = references + self.weight * 0
        final = source * (1 - edit) + value * edit
        return {
            "direct_mouth_rgb": value,
            "reference_skin_rgb": value,
            "transition_rgb": value,
            "completed_lower_face": value * edit,
            "final_output": final,
            "alpha": edit,
            "identity_token": value.mean((2, 3)),
        }


def batch(rows: int = 2, valid: tuple[bool, ...] = (True, False)) -> dict[str, torch.Tensor | list[str]]:
    source = torch.zeros(rows, 3, 8, 8)
    target = torch.stack([torch.full((3, 8, 8), float(i + 1) / 4) for i in range(rows)])
    direct = torch.zeros(rows, 1, 8, 8)
    direct[:, :, 2:6, 2:6] = 1
    reference = torch.zeros_like(direct)
    reference[:, :, :2, :] = 1
    transition = torch.zeros_like(direct)
    transition[:, :, 6:, :] = 1
    edit = (direct + reference + transition).clamp_max(1)
    audio = torch.zeros(rows, 17, 768)
    audio[:, :, :3] = target.mean((1, 2, 3))[:, None, None]
    return {
        "source_rgb": source,
        "target_rgb": target,
        "references_rgb": target[:, None].repeat(1, 5, 1, 1, 1),
        "audio_window": audio,
        "shifted_audio_window": audio.roll(1, 0) + 0.5,
        "shuffled_audio_window": audio.flip(0) + 0.75,
        "target_points_px": target.mean((1, 2, 3))[:, None, None].expand(-1, 93, 2) * 7,
        "counterfactual_target_points_px": (1 - target.mean((1, 2, 3)))[:, None, None].expand(-1, 93, 2) * 7,
        "teeth_score": target.mean((1, 2, 3))[:, None],
        "direct_rgb_ownership_mask": direct,
        "safe_reference_skin_mask": reference,
        "mouth_skin_transition_mask": transition,
        "edit_union_mask": edit,
        "alpha_target_mask": edit,
        "target_lip_support_mask": direct,
        "oral_cavity_mask": direct,
        "nose_exclusion_mask": torch.zeros_like(edit),
        "aligned_target_rgb_valid": torch.tensor(valid[:rows]),
        "geometry_supervision_valid": torch.ones(rows, dtype=torch.bool),
        "audio_supervision_valid": torch.ones(rows, dtype=torch.bool),
        "counterfactual_supervision_valid": torch.ones(rows, dtype=torch.bool),
        "temporal_supervision_valid": torch.zeros(rows, dtype=torch.bool),
        "tuple_type": ["reconstruction", "cross_articulation"][:rows],
    }


def with_counterfactual_references(data: dict[str, torch.Tensor | list[str]]) -> dict[str, torch.Tensor | list[str]]:
    result = copy.deepcopy(data)
    references = result["references_rgb"]
    assert isinstance(references, torch.Tensor)
    result["counterfactual_references_rgb"] = 1 - references
    return result


def predictions(data: dict[str, torch.Tensor | list[str]]) -> dict[str, torch.Tensor]:
    target = data["target_rgb"]
    assert isinstance(target, torch.Tensor)
    alternate = 1 - target
    return {
        "direct_mouth_rgb": target.clone().requires_grad_(),
        "reference_skin_rgb": target.clone().requires_grad_(),
        "transition_rgb": target.clone().requires_grad_(),
        "completed_lower_face": target.clone().requires_grad_(),
        "final_output": target.clone().requires_grad_(),
        "alpha": data["alpha_target_mask"],
        "reference_permuted_final_output": target.clone(),
        "reference_counterfactual_final_output": alternate,
        "audio_shifted_final_output": alternate,
        "audio_shuffled_final_output": alternate,
    }


def test_stage_terms_are_explicit_and_monotonic() -> None:
    assert enabled_terms("M0") == frozenset({"regional_rgb"})
    assert "oral_detail" in enabled_terms("M1")
    assert {"geometry_cycle", "geometry_ranking", "reference_invariance"} <= enabled_terms("M2")
    assert "audio_ranking" in enabled_terms("M3")
    assert {"syncnet", "temporal"} <= enabled_terms("M4")
    assert enabled_terms("M4") <= enabled_terms("M5")
    with pytest.raises(LossContractError, match="stage"):
        enabled_terms("m3")


def test_syncnet_mel_never_reaches_renderer_or_changes_renderer_output(tmp_path: Path) -> None:
    data = batch(rows=1, valid=(True,))
    model = RecordingRenderer()
    configured = TrainerConfig(
        stage_id="M0",
        model_config={"kind": "recording", "width": 1},
        source_manifest_sha256="a" * 64,
        index_file_sha256="b" * 64,
        output_dir=str(tmp_path),
    )
    trainer = LNetV1Trainer(
        model,
        torch.optim.AdamW(model.parameters()),
        LNetV1Loss(LNetV1LossConfig(stage_id="M0")),
        configured,
    )
    data["syncnet_mel"] = torch.zeros(1, 1, 80, 52)
    first = trainer._condition_predictions(trainer._move(data))["final_output"].detach().clone()
    data["syncnet_mel"] = torch.ones(1, 1, 80, 52)
    second = trainer._condition_predictions(trainer._move(data))["final_output"].detach().clone()

    assert torch.equal(first, second)
    assert all("syncnet_mel" not in names for names in model.seen_inputs)
    assert all("audio_window" in names for names in model.seen_inputs)


def test_rgb_uses_only_valid_rows_and_support_pixels() -> None:
    data = batch()
    pred = predictions(data)
    pred["direct_mouth_rgb"] = torch.zeros_like(pred["direct_mouth_rgb"], requires_grad=True)
    loss, metrics = LNetV1Loss(LNetV1LossConfig(stage_id="M0"))(pred, data)
    assert metrics["valid_rgb_rows"] == 1
    assert metrics["direct_support_pixels"] == 16
    assert metrics["direct_rgb"] == pytest.approx(0.25, abs=2e-3)
    changed = copy.deepcopy(data)
    changed["target_rgb"][1].fill_(1000)
    changed_loss, _ = LNetV1Loss(LNetV1LossConfig(stage_id="M0"))(pred, changed)
    torch.testing.assert_close(loss, changed_loss)


def test_zero_valid_and_nonfinite_supervision_fail_clearly() -> None:
    data = batch(valid=(False, False))
    with pytest.raises(LossContractError, match="zero valid aligned RGB"):
        LNetV1Loss(LNetV1LossConfig(stage_id="M0"))(predictions(data), data)
    data = batch()
    pred = predictions(data)
    pred["final_output"] = pred["final_output"] * torch.tensor(float("nan"))
    with pytest.raises(LossContractError, match="non-finite"):
        LNetV1Loss(LNetV1LossConfig(stage_id="M0"))(pred, data)


def test_controlled_geometry_and_audio_conditions_rank_matched_better() -> None:
    data = batch()
    criterion = LNetV1Loss(
        LNetV1LossConfig(stage_id="M3"),
        geometry_probe=ControlledProbe(),
        authority_scorer=ControlledAuthorityScorer(),
    )
    loss, metrics = criterion(predictions(data), data)
    loss.backward()
    assert metrics["geometry_matched_score"] < metrics["geometry_corrupt_score"]
    assert metrics["audio_matched_score"] < metrics["audio_corrupt_score"]
    assert torch.isfinite(loss)


def test_m4_sequence_temporal_and_sync_run_with_controlled_components() -> None:
    data = with_counterfactual_references(batch(rows=16, valid=(True,) * 16))
    data["temporal_supervision_valid"] = torch.ones(16, dtype=torch.bool)
    data["sequence_shape"] = torch.tensor((1, 16))
    data["syncnet_mel"] = torch.full((1, 1, 1, 1), 0.25)
    loss, metrics = LNetV1Loss(
        LNetV1LossConfig(stage_id="M4", syncnet_enabled=True),
        geometry_probe=ControlledProbe(),
        authority_scorer=ControlledAuthorityScorer(),
        syncnet=ControlledSyncNet(),
    )(predictions(data), data)
    assert torch.isfinite(loss)
    assert metrics["temporal"] > 0
    assert metrics["syncnet_enabled"] == 1
    assert metrics["valid_syncnet_rows"] == 1


def test_enabled_frozen_losses_require_compatible_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(LossContractError, match="geometry probe checkpoint"):
        LNetV1Loss(LNetV1LossConfig(stage_id="M2", geometry_probe_enabled=True))
    with pytest.raises(LossContractError, match="SyncNet"):
        LNetV1Loss(
            LNetV1LossConfig(stage_id="M4", syncnet_enabled=True),
            geometry_probe=ControlledProbe(),
            authority_scorer=ControlledAuthorityScorer(),
        )
    malformed = tmp_path / "probe.pth"
    torch.save({"architecture_id": "wrong"}, malformed)
    with pytest.raises(LossContractError, match="incompatible"):
        LNetV1Loss(LNetV1LossConfig(stage_id="M2", geometry_probe_enabled=True, geometry_probe_checkpoint=str(malformed), geometry_probe_checkpoint_sha256=file_sha256(malformed)))


def trainer(
    tmp_path: Path,
    *,
    stage: str = "M0",
    seed: int = 523,
    sampler_resume: TrainerSamplerResume | None = None,
) -> LNetV1Trainer:
    model = TinyRenderer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    config = TrainerConfig(
        stage_id=stage,
        seed=seed,
        model_config={"kind": "tiny", "width": 1},
        source_manifest_sha256="a" * 64,
        index_file_sha256="b" * 64,
        output_dir=str(tmp_path),
    )
    return LNetV1Trainer(
        model,
        optimizer,
        LNetV1Loss(LNetV1LossConfig(stage_id=stage)),
        config,
        sampler_resume=sampler_resume,
    )


def _checkpoint_sampler(tmp_path: Path, *, stage: StageId = "M0") -> BalancedCatalogSampler:
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, identity in enumerate(("a", "b")):
        root = f"C:/fixture/train/{identity}/{identity}_0"
        audio_path = tmp_path / f"audio-{index}.npy"
        np.save(audio_path, np.zeros((176, 768), dtype=np.float32), allow_pickle=False)
        rows.append({
            "version": "lower_face_completion_dataset_v2",
            "version_v5": "lower_face_mask_cache_v5_2",
            "mask_cache_format_v5": "lower_face_mask_cache_v5_chunked_bitpack",
            "domain": "hdtf",
            "identity": identity,
            "clip_id": f"{identity}_0",
            "split": "train",
            "frame_count": 80,
            "fps": 25.0,
            "root": root,
            "lower_face_points": f"{root}/points.npy",
            "geometry81": f"{root}/geometry.npy",
            "audio_features": str(audio_path),
            "mask_cache_v5": f"{root}/masks",
        })
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    catalog = build_clip_catalog(CatalogBuildConfig(manifest=manifest, output=tmp_path / "index.json"))
    return BalancedCatalogSampler(
        catalog, SamplerConfig(split="train", seed=523, stage=stage, epoch=0, sample_count=100)
    )


def test_cpu_step_checkpoint_and_exact_resume_equivalence(tmp_path: Path) -> None:
    seed_everything(523)
    first = trainer(tmp_path / "first")
    metrics = first.train_step(batch(rows=1, valid=(True,)))
    checkpoint = first.save_checkpoint(tmp_path / "first" / "checkpoint_last.pth", metrics=metrics)
    expected_python = random.random()
    expected_numpy = float(np.random.random())
    expected_torch = torch.rand(4)
    uninterrupted = first.train_step(batch(rows=1, valid=(True,)))
    expected = copy.deepcopy(first.model.state_dict())

    resumed = trainer(tmp_path / "resumed")
    resumed.load_checkpoint(checkpoint, expected_sha256=file_sha256(checkpoint))
    assert random.random() == expected_python
    assert float(np.random.random()) == expected_numpy
    torch.testing.assert_close(torch.rand(4), expected_torch, rtol=0, atol=0)
    observed = resumed.train_step(batch(rows=1, valid=(True,)))
    assert resumed.global_step == 2
    assert observed["total"] == uninterrupted["total"]
    for name, value in expected.items():
        torch.testing.assert_close(value, resumed.model.state_dict()[name], rtol=0, atol=0)


def test_checkpoint_restore_rejects_serialized_sampler_cursor_tamper_before_mutation(
    tmp_path: Path,
) -> None:
    # Given
    sampler = _checkpoint_sampler(tmp_path / "sampler")
    source = trainer(
        tmp_path / "source", sampler_resume=TrainerSamplerResume(sampler=sampler, cursor=17)
    )
    path = source.save_checkpoint(tmp_path / "source" / "valid.pth", metrics={})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["metadata"]["sampler_restore_binding"]["expected_cursor"] == 17
    payload["sampler_state"]["cursor"] = 18
    bad = tmp_path / "cursor_tampered.pth"
    torch.save(payload, bad)
    target = trainer(
        tmp_path / "target", sampler_resume=TrainerSamplerResume(sampler=sampler, cursor=0)
    )
    model_before = copy.deepcopy(target.model.state_dict())
    optimizer_before = copy.deepcopy(target.optimizer.state_dict())
    progress_before = (target.epoch, target.global_step, target.sampler_resume)

    # When / Then
    with pytest.raises(CheckpointContractError, match="sampler"):
        target.load_checkpoint(bad, expected_sha256=file_sha256(bad))
    for name, tensor in model_before.items():
        torch.testing.assert_close(target.model.state_dict()[name], tensor, rtol=0, atol=0)
    assert target.optimizer.state_dict() == optimizer_before
    assert (target.epoch, target.global_step, target.sampler_resume) == progress_before


def test_checkpoint_sampler_restore_roundtrip_preserves_next_ids(tmp_path: Path) -> None:
    # Given
    sampler = _checkpoint_sampler(tmp_path / "sampler")
    source = trainer(
        tmp_path / "source", sampler_resume=TrainerSamplerResume(sampler=sampler, cursor=17)
    )
    path = source.save_checkpoint(tmp_path / "source" / "valid.pth", metrics={})
    expected = [sampler.token_at(offset).sample_id for offset in range(17, 20)]
    target = trainer(
        tmp_path / "target", sampler_resume=TrainerSamplerResume(sampler=sampler, cursor=0)
    )

    # When
    target.load_checkpoint(path, expected_sha256=file_sha256(path))

    # Then
    assert target.sampler_resume is not None
    assert target.sampler_resume.cursor == 17
    assert [
        target.sampler_resume.sampler.token_at(offset).sample_id for offset in range(17, 20)
    ] == expected


@pytest.mark.parametrize("stage", ["M0", "M1", "M2"])
def test_checkpoint_sampler_early_stages_remain_visual_only(
    tmp_path: Path, stage: StageId
) -> None:
    sampler = _checkpoint_sampler(tmp_path / "sampler", stage=stage)
    source = trainer(
        tmp_path / "source", sampler_resume=TrainerSamplerResume(sampler=sampler, cursor=17)
    )
    path = source.save_checkpoint(tmp_path / "source" / "valid.pth", metrics={})
    target = trainer(
        tmp_path / "target", sampler_resume=TrainerSamplerResume(sampler=sampler, cursor=0)
    )

    target.load_checkpoint(path, expected_sha256=file_sha256(path))

    assert target.sampler_resume is not None
    assert all(
        target.sampler_resume.sampler.token_at(offset).audio_supervision_valid == (False,)
        for offset in range(17, 20)
    )


SamplerCheckpointMutation = Literal[
    "missing_state", "missing_binding", "binding_cursor", "binding_digest",
    "state_catalog", "state_seed", "state_stage", "state_epoch",
]


@pytest.mark.parametrize(
    "mutation",
    (
        "missing_state", "missing_binding", "binding_cursor", "binding_digest",
        "state_catalog", "state_seed", "state_stage", "state_epoch",
    ),
)
def test_checkpoint_sampler_drift_rejects_before_any_state_load(
    tmp_path: Path, mutation: SamplerCheckpointMutation
) -> None:
    # Given
    sampler = _checkpoint_sampler(tmp_path / "sampler")
    source = trainer(
        tmp_path / "source", sampler_resume=TrainerSamplerResume(sampler=sampler, cursor=17)
    )
    path = source.save_checkpoint(tmp_path / "source" / "valid.pth", metrics={})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    match mutation:
        case "missing_state":
            del payload["sampler_state"]
        case "missing_binding":
            del payload["metadata"]["sampler_restore_binding"]
        case "binding_cursor":
            payload["metadata"]["sampler_restore_binding"]["expected_cursor"] = 18
        case "binding_digest":
            payload["metadata"]["sampler_restore_binding"]["state_sha256"] = "0" * 64
        case "state_catalog":
            payload["sampler_state"]["catalog_sha256"] = "0" * 64
        case "state_seed":
            payload["sampler_state"]["seed"] = 524
        case "state_stage":
            payload["sampler_state"]["stage"] = "M1"
        case "state_epoch":
            payload["sampler_state"]["epoch"] = 1
        case unreachable:
            assert_never(unreachable)
    bad = tmp_path / f"bad_{mutation}.pth"
    torch.save(payload, bad)
    target = trainer(
        tmp_path / "target", sampler_resume=TrainerSamplerResume(sampler=sampler, cursor=0)
    )
    progress_before = (target.epoch, target.global_step, target.sampler_resume)

    # When / Then
    with (
        mock.patch.object(target.model, "load_state_dict") as model_load,
        mock.patch.object(target.optimizer, "load_state_dict") as optimizer_load,
        mock.patch.object(target.scaler, "load_state_dict") as scaler_load,
        mock.patch("lower_face_generator_v2.trainer_lnet_v1._restore_rng") as rng_restore,
        pytest.raises(CheckpointContractError, match="sampler"),
    ):
        target.load_checkpoint(bad, expected_sha256=file_sha256(bad))
    assert model_load.call_count == 0
    assert optimizer_load.call_count == 0
    assert scaler_load.call_count == 0
    assert rng_restore.call_count == 0
    assert (target.epoch, target.global_step, target.sampler_resume) == progress_before


@pytest.mark.parametrize("field,value,pattern", [
    ("stage_id", "M1", "stage"),
    ("architecture_id", "wrong", "architecture"),
    ("model_config_sha256", "e" * 64, "model config"),
    ("source_manifest_sha256", "c" * 64, "source manifest"),
    ("index_file_sha256", "f" * 64, "index file"),
    ("loss_config_sha256", "d" * 64, "loss config"),
])
def test_resume_rejects_incompatible_metadata_before_optimizer_load(
    tmp_path: Path, field: str, value: str, pattern: str
) -> None:
    source = trainer(tmp_path / "source")
    path = source.save_checkpoint(tmp_path / "source" / "valid.pth", metrics={})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["metadata"][field] = value
    bad = tmp_path / f"bad_{field}.pth"
    torch.save(payload, bad)
    target = trainer(tmp_path / "target")
    optimizer_before = copy.deepcopy(target.optimizer.state_dict())
    with pytest.raises(CheckpointContractError, match=pattern):
        target.load_checkpoint(bad, expected_sha256=file_sha256(bad))
    assert target.optimizer.state_dict() == optimizer_before


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("epoch", True),
        ("global_step", False),
        ("accumulation_step", True),
        ("epoch", -1),
        ("global_step", -1),
        ("accumulation_step", -1),
        ("accumulation_step", 1),
    ],
)
def test_resume_rejects_invalid_progress_before_trainer_state_mutation(
    tmp_path: Path, field: str, value: int
) -> None:
    source = trainer(tmp_path / "source")
    metrics = source.train_step(batch(rows=1, valid=(True,)))
    path = source.save_checkpoint(tmp_path / "source" / "valid.pth", metrics=metrics)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload[field] = value
    bad = tmp_path / f"bad_{field}.pth"
    torch.save(payload, bad)

    target = trainer(tmp_path / "target")
    model_before = copy.deepcopy(target.model.state_dict())
    optimizer_before = copy.deepcopy(target.optimizer.state_dict())
    scaler_before = copy.deepcopy(target.scaler.state_dict())
    progress_before = (target.epoch, target.global_step, target._accumulation_step)

    with (
        mock.patch.object(target.model, "load_state_dict", wraps=target.model.load_state_dict) as model_load,
        mock.patch.object(
            target.optimizer,
            "load_state_dict",
            wraps=target.optimizer.load_state_dict,
        ) as optimizer_load,
        mock.patch.object(target.scaler, "load_state_dict", wraps=target.scaler.load_state_dict) as scaler_load,
        pytest.raises(CheckpointContractError, match=field),
    ):
        target.load_checkpoint(bad, expected_sha256=file_sha256(bad))

    assert model_load.call_count == 0
    assert optimizer_load.call_count == 0
    assert scaler_load.call_count == 0
    for name, tensor in model_before.items():
        torch.testing.assert_close(target.model.state_dict()[name], tensor, rtol=0, atol=0)
    assert target.optimizer.state_dict() == optimizer_before
    assert target.scaler.state_dict() == scaler_before
    assert (target.epoch, target.global_step, target._accumulation_step) == progress_before


def test_resume_rejects_malformed_schema(tmp_path: Path) -> None:
    target = trainer(tmp_path / "target")
    malformed = tmp_path / "malformed.pth"
    torch.save({"schema_version": "stale"}, malformed)
    with pytest.raises(CheckpointContractError, match="schema"):
        target.load_checkpoint(malformed, expected_sha256=file_sha256(malformed))


def test_checkpoint_is_atomic_complete_and_deterministic_seed(tmp_path: Path) -> None:
    first = trainer(tmp_path / "run")
    path = first.save_checkpoint(tmp_path / "run" / "checkpoint.pth", metrics={"total": 1.0})
    assert path.exists() and path.stat().st_size > 0
    assert not list(path.parent.glob("*.tmp"))
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["schema_version"] == CHECKPOINT_SCHEMA
    candidate_gate = payload["candidate_gate"]
    assert candidate_gate["schema_version"] == CANDIDATE_GATE_SCHEMA
    assert candidate_gate["decision"] is False
    assert path.with_name(f"{path.name}.json").is_file()
    assert {"model", "optimizer", "scaler", "scheduler", "rng_states", "provenance", "dependencies"} <= set(payload)
    seed_everything(9)
    a = torch.rand(4)
    seed_everything(9)
    torch.testing.assert_close(a, torch.rand(4), rtol=0, atol=0)


def test_candidate_gate_is_not_psnr_only() -> None:
    metrics = {
        "reconstruction_support": 0.01,
        "geometry_authority_margin": 0.2,
        "audio_authority_margin": -0.1,
        "audio_response_delta": 0.2,
        "reference_invariance": 0.0,
        "reference_counterfactual_delta": 0.2,
        "ownership_overlap": 0.0,
        "ownership_unassigned": 0.0,
        "nose_error": 0.0,
        "exterior_error": 0.0,
        "psnr": 99.0,
    }
    eligible, reasons = candidate_eligibility(metrics, CandidateGateConfig())
    assert not eligible
    assert any("audio" in reason for reason in reasons)
    metrics["audio_authority_margin"] = 0.2
    metrics["audio_response_delta"] = 0.2
    assert candidate_eligibility(metrics, CandidateGateConfig())[0]


def test_audio_ignoring_renderer_fails_response_and_candidate_gate(tmp_path: Path) -> None:
    data = with_counterfactual_references(batch(rows=1, valid=(True,)))
    model = TinyRenderer()
    criterion = LNetV1Loss(
        LNetV1LossConfig(stage_id="M3"),
        geometry_probe=ControlledProbe(),
        authority_scorer=ControlledAuthorityScorer(),
    )
    configured = TrainerConfig(
        stage_id="M3",
        seed=523,
        model_config={"kind": "tiny", "width": 1},
        source_manifest_sha256="a" * 64,
        index_file_sha256="b" * 64,
        output_dir=str(tmp_path),
    )
    trained = LNetV1Trainer(model, torch.optim.AdamW(model.parameters()), criterion, configured)
    metrics = trained.train_step(data)
    assert metrics["audio_authority_margin"] == pytest.approx(0.0)
    assert metrics["audio_response_delta"] == pytest.approx(0.0)
    candidate = {
        "reconstruction_support": metrics["composite_rgb"],
        "geometry_authority_margin": metrics["geometry_authority_margin"],
        "audio_authority_margin": metrics["audio_authority_margin"],
        "audio_response_delta": metrics["audio_response_delta"],
        "reference_invariance": metrics["reference_invariance"],
        "reference_counterfactual_delta": metrics["reference_counterfactual_delta"],
        "ownership_overlap": 0.0,
        "ownership_unassigned": 0.0,
        "nose_error": 0.0,
        "exterior_error": 0.0,
    }
    eligible, reasons = candidate_eligibility(candidate, CandidateGateConfig())
    assert not eligible
    assert "audio response delta below gate" in reasons


def test_controlled_authority_scorer_uses_output_and_audio(tmp_path: Path) -> None:
    data = with_counterfactual_references(batch(rows=1, valid=(True,)))
    model = AudioResponsiveRenderer()
    scorer = ControlledAuthorityScorer()
    criterion = LNetV1Loss(
        LNetV1LossConfig(stage_id="M3"),
        geometry_probe=ControlledProbe(),
        authority_scorer=scorer,
    )
    configured = TrainerConfig(
        stage_id="M3",
        seed=523,
        model_config={"kind": "audio-responsive", "width": 1},
        source_manifest_sha256="a" * 64,
        index_file_sha256="b" * 64,
        output_dir=str(tmp_path),
    )
    trained = LNetV1Trainer(model, torch.optim.AdamW(model.parameters()), criterion, configured)
    metrics = trained.train_step(data)
    assert metrics["audio_matched_score"] < metrics["audio_corrupt_score"]
    assert metrics["audio_authority_margin"] > 0.05
    assert metrics["audio_response_delta"] > 0.05
    assert not any(parameter.requires_grad for parameter in scorer.parameters())


def test_m3_requires_output_conditioned_authority_scorer() -> None:
    with pytest.raises(LossContractError, match="audio authority scorer"):
        LNetV1Loss(LNetV1LossConfig(stage_id="M3"), geometry_probe=ControlledProbe())


def test_candidate_gate_rejects_missing_and_nonfinite_metrics() -> None:
    eligible, reasons = candidate_eligibility({"reconstruction_support": 0.0}, CandidateGateConfig())
    assert not eligible
    assert "missing geometry_authority_margin" in reasons
    assert "missing ownership_overlap" in reasons
    complete = {
        "reconstruction_support": 0.0,
        "geometry_authority_margin": 0.2,
        "audio_authority_margin": 0.2,
        "audio_response_delta": 0.2,
        "reference_invariance": 0.0,
        "reference_counterfactual_delta": 0.2,
        "ownership_overlap": 0.0,
        "ownership_unassigned": 0.0,
        "nose_error": float("nan"),
        "exterior_error": 0.0,
    }
    assert "non-finite nose_error" in candidate_eligibility(complete, CandidateGateConfig())[1]


def test_reference_counterfactual_rejects_permutation_only(tmp_path: Path) -> None:
    data = batch(rows=1, valid=(True,))
    references = torch.stack([torch.full((3, 8, 8), index / 10) for index in range(5)])[None]
    data["references_rgb"] = references
    data["counterfactual_references_rgb"] = references.roll(1, 1)
    model = ReferenceResponsiveRenderer()
    criterion = LNetV1Loss(LNetV1LossConfig(stage_id="M2"), geometry_probe=ControlledProbe())
    configured = TrainerConfig(
        stage_id="M2",
        model_config={"kind": "reference-responsive", "width": 1},
        source_manifest_sha256="a" * 64,
        index_file_sha256="b" * 64,
        output_dir=str(tmp_path),
    )
    trained = LNetV1Trainer(model, torch.optim.AdamW(model.parameters()), criterion, configured)
    with pytest.raises(LossContractError, match="semantically different"):
        trained.train_step(data)


def test_real_different_references_use_production_condition_path(tmp_path: Path) -> None:
    data = with_counterfactual_references(batch(rows=1, valid=(True,)))
    model = ReferenceResponsiveRenderer()
    criterion = LNetV1Loss(LNetV1LossConfig(stage_id="M2"), geometry_probe=ControlledProbe())
    configured = TrainerConfig(
        stage_id="M2",
        model_config={"kind": "reference-responsive", "width": 1},
        source_manifest_sha256="a" * 64,
        index_file_sha256="b" * 64,
        output_dir=str(tmp_path),
    )
    trained = LNetV1Trainer(model, torch.optim.AdamW(model.parameters()), criterion, configured)
    metrics = trained.train_step(data)
    assert metrics["valid_reference_counterfactual_rows"] == 1
    assert metrics["reference_counterfactual_delta"] > 0.05


@pytest.mark.parametrize("stage", ["M4", "M5"])
def test_m4_m5_require_compatible_syncnet(stage: str) -> None:
    with pytest.raises(LossContractError, match="SyncNet"):
        LNetV1Loss(
            LNetV1LossConfig(stage_id=stage),
            geometry_probe=ControlledProbe(),
            authority_scorer=ControlledAuthorityScorer(),
        )


def test_incompatible_authority_and_sync_modules_are_rejected() -> None:
    incompatible = nn.Identity()
    with pytest.raises(LossContractError, match="incompatible audio authority"):
        LNetV1Loss(
            LNetV1LossConfig(stage_id="M3"),
            geometry_probe=ControlledProbe(),
            authority_scorer=incompatible,
        )
    with pytest.raises(LossContractError, match="incompatible SyncNet"):
        LNetV1Loss(
            LNetV1LossConfig(stage_id="M4", syncnet_enabled=True),
            geometry_probe=ControlledProbe(),
            authority_scorer=ControlledAuthorityScorer(),
            syncnet=incompatible,
        )


def test_incompatible_authority_checkpoint_is_rejected(tmp_path: Path) -> None:
    malformed = tmp_path / "authority.pth"
    torch.save({"architecture_id": "audio-only-easy-path", "model": {}}, malformed)
    with pytest.raises(LossContractError, match="incompatible audio authority scorer checkpoint"):
        LNetV1Loss(
            LNetV1LossConfig(stage_id="M3", audio_authority_checkpoint=str(malformed), audio_authority_checkpoint_sha256=file_sha256(malformed)),
            geometry_probe=ControlledProbe(),
        )


def test_frozen_authority_checkpoint_requires_trusted_digest(tmp_path: Path) -> None:
    checkpoint = tmp_path / "authority.pth"
    torch.save({"architecture_id": AudioAuthorityScorerV1.architecture_id, "model": {}}, checkpoint)

    with pytest.raises(LossContractError, match="expected SHA-256 is required"):
        LNetV1Loss(
            LNetV1LossConfig(stage_id="M3", audio_authority_checkpoint=str(checkpoint)),
            geometry_probe=ControlledProbe(),
        )


def test_production_authority_checkpoint_loads_frozen(tmp_path: Path) -> None:
    checkpoint = tmp_path / "authority.pth"
    scorer = AudioAuthorityScorerV1(embedding_dim=8)
    torch.save(
        {"architecture_id": scorer.architecture_id, "embedding_dim": 8, "model": scorer.state_dict()},
        checkpoint,
    )
    criterion = LNetV1Loss(
        LNetV1LossConfig(stage_id="M3", audio_authority_checkpoint=str(checkpoint), audio_authority_checkpoint_sha256=file_sha256(checkpoint)),
        geometry_probe=ControlledProbe(),
    )
    assert criterion.authority_scorer is not None
    assert not criterion.authority_scorer.training
    assert not any(parameter.requires_grad for parameter in criterion.authority_scorer.parameters())


def test_checkpoint_records_and_enforces_frozen_component_identities(tmp_path: Path) -> None:
    model = TinyRenderer()
    criterion = LNetV1Loss(
        LNetV1LossConfig(stage_id="M3"),
        geometry_probe=ControlledProbe(),
        authority_scorer=ControlledAuthorityScorer(),
    )
    configured = TrainerConfig(
        stage_id="M3",
        model_config={"kind": "tiny", "width": 1},
        source_manifest_sha256="a" * 64,
        index_file_sha256="b" * 64,
        output_dir=str(tmp_path),
    )
    source = LNetV1Trainer(model, torch.optim.AdamW(model.parameters()), criterion, configured)
    path = source.save_checkpoint(tmp_path / "components.pth", metrics={})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["metadata"]["audio_authority_scorer_id"] == "lower_face_audio_authority_scorer_v1"
    assert payload["metadata"]["audio_authority_checkpoint_sha256"] == "controlled-test"
    payload["metadata"]["audio_authority_scorer_id"] = "wrong"
    torch.save(payload, path)
    target_model = TinyRenderer()
    target = LNetV1Trainer(
        target_model,
        torch.optim.AdamW(target_model.parameters()),
        LNetV1Loss(
            LNetV1LossConfig(stage_id="M3"),
            geometry_probe=ControlledProbe(),
            authority_scorer=ControlledAuthorityScorer(),
        ),
        configured,
    )
    with pytest.raises(CheckpointContractError, match="audio authority scorer"):
        target.load_checkpoint(path, expected_sha256=file_sha256(path))
