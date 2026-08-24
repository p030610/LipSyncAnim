# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "torch", "tqdm"]
# ///
# --- How to run ---
# python -u 0325/scripts/train_lower_face_lnet_v1.py --help
# noqa: SIZE_OK - launcher and bounded QA smoke share the assigned script.

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2.dataset_lnet_v1 import LowerFaceLNetV1Dataset
from lower_face_generator_v2.checkpoint_lnet_v1 import (
    SafeCheckpointError,
    file_sha256,
    require_sha256,
)
from lower_face_generator_v2.lnet_v1 import LowerFaceLNetV1, LowerFaceLNetV1Config
from lower_face_generator_v2.losses_lnet_v1 import LNetV1Loss, LNetV1LossConfig
from lower_face_generator_v2.trainer_lnet_v1 import (
    CandidateGateConfig,
    LNetV1Trainer,
    TrainerConfig,
    candidate_eligibility,
    seed_everything,
)
from lower_face_generator_v2.training_lifecycle_lnet_v1 import (
    TrainingArtifactStore,
    TrainingSchedule,
    ValidationProvenance,
    ValidationReport,
)


class LauncherContractError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lower_face_lnet_v1 with explicit M0-M5 contracts")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=[f"M{i}" for i in range(6)], required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=36)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=523)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-sha256")
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--init-checkpoint-sha256")
    parser.add_argument("--init-gate", type=Path)
    parser.add_argument("--init-gate-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-optimizer-steps", type=int)
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--minimum-optimizer-steps", type=int, default=0)
    parser.add_argument("--geometry-probe-checkpoint", default="")
    parser.add_argument("--geometry-probe-checkpoint-sha256", default="")
    parser.add_argument("--geometry-probe-architecture-id", default="")
    parser.add_argument("--geometry-probe-manifest-sha256", default="")
    parser.add_argument("--geometry-probe-catalog-sha256", default="")
    parser.add_argument("--geometry-probe-cohort-sha256", default="")
    parser.add_argument("--geometry-probe-config-sha256", default="")
    parser.add_argument("--geometry-probe-code-sha256", default="")
    parser.add_argument("--audio-authority-checkpoint", default="")
    parser.add_argument("--audio-authority-checkpoint-sha256", default="")
    parser.add_argument("--syncnet-checkpoint", default="")
    parser.add_argument("--syncnet-checkpoint-sha256", default="")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--qa-smoke", action="store_true")
    return parser.parse_args()


def _resolve_data_paths(args: argparse.Namespace) -> None:
    if args.catalog is not None:
        try:
            descriptor = json.loads(args.catalog.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise LauncherContractError(f"training catalog descriptor is malformed: {error}") from error
        if not isinstance(descriptor, dict):
            raise LauncherContractError("training catalog descriptor must be a JSON mapping")
        manifest = descriptor.get("training_manifest")
        index = descriptor.get("training_index")
        if not isinstance(manifest, str) or not isinstance(index, str):
            raise LauncherContractError(
                "--catalog must bind training_manifest and training_index paths"
            )
        args.manifest = Path(manifest)
        args.index = Path(index)
        fixture_channels = descriptor.get("base_channels")
        if fixture_channels is not None:
            if type(fixture_channels) is not int or fixture_channels <= 0:
                raise LauncherContractError("catalog base_channels must be a positive integer")
            args.base_channels = fixture_channels
    if args.manifest is None or args.index is None:
        raise LauncherContractError("provide --catalog or both --manifest and --index")
    if args.resume and args.init_checkpoint:
        raise LauncherContractError("--resume and --init-checkpoint are mutually exclusive")


def _aligned_loader(dataset: LowerFaceLNetV1Dataset, args: argparse.Namespace) -> DataLoader:
    tuple_type = "sequence16" if args.stage in {"M4", "M5"} else "reconstruction"
    indices = [index for index, record in enumerate(dataset.records) if record["tuple_type"] == tuple_type]
    if not indices:
        raise LauncherContractError(f"No {tuple_type} rows are available for stage {args.stage}")
    selected = indices[: max(1, min(args.samples, len(indices)))]
    return DataLoader(
        Subset(dataset, selected),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )


def _criterion(args: argparse.Namespace, device: torch.device) -> LNetV1Loss:
    geometry_enabled = args.stage in {"M2", "M3", "M4", "M5"}
    authority_enabled = args.stage in {"M3", "M4", "M5"}
    sync_enabled = args.stage in {"M4", "M5"}
    if authority_enabled and not args.audio_authority_checkpoint:
        raise LauncherContractError(f"{args.stage} requires --audio-authority-checkpoint")
    if sync_enabled and not args.syncnet_checkpoint:
        raise LauncherContractError(f"{args.stage} requires --syncnet-checkpoint")
    config = LNetV1LossConfig(
        stage_id=args.stage,
        geometry_probe_enabled=geometry_enabled,
        geometry_probe_checkpoint=args.geometry_probe_checkpoint,
        geometry_probe_checkpoint_sha256=args.geometry_probe_checkpoint_sha256,
        geometry_probe_architecture_id=args.geometry_probe_architecture_id,
        geometry_probe_manifest_sha256=args.geometry_probe_manifest_sha256,
        geometry_probe_catalog_sha256=args.geometry_probe_catalog_sha256,
        geometry_probe_cohort_sha256=args.geometry_probe_cohort_sha256,
        geometry_probe_config_sha256=args.geometry_probe_config_sha256,
        geometry_probe_code_sha256=args.geometry_probe_code_sha256,
        audio_authority_checkpoint=args.audio_authority_checkpoint,
        audio_authority_checkpoint_sha256=args.audio_authority_checkpoint_sha256,
        syncnet_enabled=sync_enabled,
        syncnet_checkpoint=args.syncnet_checkpoint,
        syncnet_checkpoint_sha256=args.syncnet_checkpoint_sha256,
    )
    syncnet = None
    if sync_enabled:
        try:
            expected_syncnet = require_sha256(
                args.syncnet_checkpoint_sha256, "SyncNet checkpoint"
            )
        except SafeCheckpointError as error:
            raise LauncherContractError(str(error)) from error
        observed_syncnet = file_sha256(args.syncnet_checkpoint)
        if observed_syncnet != expected_syncnet:
            raise LauncherContractError(
                f"SyncNet checkpoint SHA-256 mismatch: expected={expected_syncnet}; observed={observed_syncnet}"
            )
        from pose_aware_roi_generator.stable_syncnet_loss import StableSyncNetLoss

        syncnet = StableSyncNetLoss(args.syncnet_checkpoint, device)
    return LNetV1Loss(config, syncnet=syncnet)


def _trainer(args: argparse.Namespace, device: torch.device) -> LNetV1Trainer:
    model_config = LowerFaceLNetV1Config(base_channels=args.base_channels)
    model = LowerFaceLNetV1(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    config = TrainerConfig(
        stage_id=args.stage,
        model_config=asdict(model_config),
        source_manifest_sha256=file_sha256(args.manifest),
        index_file_sha256=file_sha256(args.index),
        output_dir=str(args.output_dir),
        seed=args.seed,
        amp=not args.no_amp,
        channels_last=args.channels_last,
        gradient_accumulation_steps=args.gradient_accumulation,
        gradient_clip_norm=args.gradient_clip,
    )
    stage_maximum_steps = {
        "M0": 100_000, "M1": 50_000, "M2": 25_000,
        "M3": 25_000, "M4": 10_000, "M5": 5_000,
    }
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=stage_maximum_steps[args.stage], eta_min=min(1e-6, args.learning_rate)
    )
    return LNetV1Trainer(model, optimizer, _criterion(args, device), config, scheduler=scheduler)


def _gate_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {
        **metrics,
        "reconstruction_support": metrics.get("composite_rgb", float("inf")),
    }


def _state_exact(expected: dict[str, torch.Tensor], observed: dict[str, torch.Tensor]) -> bool:
    return expected.keys() == observed.keys() and all(torch.equal(expected[name].cpu(), observed[name].cpu()) for name in expected)


def _batch_sample_ids(data: dict[str, torch.Tensor | list[str]]) -> tuple[str, ...]:
    clips = data.get("clip_id")
    frames = data.get("frame_index")
    clip_values = clips if isinstance(clips, list) else [str(clips)]
    if isinstance(frames, torch.Tensor):
        frame_values = [int(value) for value in frames.reshape(-1).tolist()]
    else:
        frame_values = list(range(len(clip_values)))
    return tuple(
        f"{clip}:{frame_values[min(index, len(frame_values) - 1)]}"
        for index, clip in enumerate(clip_values)
    )


def _validate_fixed(
    trainer: LNetV1Trainer,
    loader: DataLoader,
    *,
    checkpoint_sha256: str,
) -> ValidationReport:
    totals: dict[str, float] = {}
    observed: list[str] = []
    batches = 0
    for data in loader:
        metrics = trainer.validation_step(data)
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + float(value)
        observed.extend(_batch_sample_ids(data))
        batches += 1
    if batches == 0:
        raise LauncherContractError("fixed validation loader is empty")
    averaged = {name: value / batches for name, value in totals.items()}
    gate_metrics = _gate_metrics(averaged)
    eligible, _ = candidate_eligibility(
        gate_metrics, CandidateGateConfig(), stage_id=trainer.config.stage_id
    )
    sample_ids = tuple(observed)
    cohort_sha256 = hashlib.sha256("\n".join(sample_ids).encode()).hexdigest()
    return ValidationReport(
        schema_version="lower_face_lnet_v1_fixed_validation_v1",
        status="complete",
        source="fixed_validation",
        split="val",
        stage_id=trainer.config.stage_id,
        optimizer_step=trainer.global_step,
        checkpoint_sha256=checkpoint_sha256,
        catalog_sha256=trainer.config.index_file_sha256,
        cohort_sha256=cohort_sha256,
        protocol_sha256=trainer.loss_config_sha256,
        quality_surface="completed_lower_face",
        support_surface="edit_union_mask",
        provenance=ValidationProvenance(
            producer="fixed_validation_loader",
            stage_id=trainer.config.stage_id,
            optimizer_step=trainer.global_step,
            checkpoint_sha256=checkpoint_sha256,
            catalog_sha256=trainer.config.index_file_sha256,
            cohort_sha256=cohort_sha256,
            protocol_sha256=trainer.loss_config_sha256,
        ),
        expected_sample_ids=sample_ids,
        observed_sample_ids=sample_ids,
        ranking_metric="total",
        ranking_value=averaged["total"],
        gate_passed=eligible,
        metrics={**gate_metrics, "total": averaged["total"]},
    )


class _ControlledGeometryProbe(nn.Module):
    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        value = image.mean(dim=(1, 2, 3))
        return {
            "points_normalized": value[:, None, None].expand(-1, 93, 2),
            "teeth_score": value[:, None],
        }


class _ControlledAuthorityScorer(nn.Module):
    architecture_id = "lower_face_audio_authority_scorer_v1"
    controlled_test_component = True

    def forward(self, frames: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        return (frames.mean(dim=(1, 2, 3)) - audio[:, :, :3].mean(dim=(1, 2))).abs()


def _condition_probe() -> dict[str, dict[str, float]]:
    target = torch.full((1, 3, 8, 8), 0.25)
    direct = torch.zeros(1, 1, 8, 8)
    direct[:, :, 2:6, 2:6] = 1
    reference = torch.zeros_like(direct)
    reference[:, :, :2] = 1
    transition = torch.zeros_like(direct)
    transition[:, :, 6:] = 1
    edit = (direct + reference + transition).clamp_max(1)
    audio = torch.zeros(1, 17, 768)
    audio[:, :, :3] = 0.25
    references = target[:, None].repeat(1, 5, 1, 1, 1)
    batch = {"source_rgb": torch.zeros_like(target), "target_rgb": target, "references_rgb": references, "counterfactual_references_rgb": 1 - references, "audio_window": audio, "shifted_audio_window": audio + 0.5, "shuffled_audio_window": audio + 0.75, "target_points_px": torch.full((1, 93, 2), 1.75), "counterfactual_target_points_px": torch.full((1, 93, 2), 5.25), "teeth_score": torch.full((1, 1), 0.25), "direct_rgb_ownership_mask": direct, "safe_reference_skin_mask": reference, "mouth_skin_transition_mask": transition, "edit_union_mask": edit, "alpha_target_mask": edit, "target_lip_support_mask": direct, "oral_cavity_mask": direct, "nose_exclusion_mask": torch.zeros_like(edit), "aligned_target_rgb_valid": torch.ones(1, dtype=torch.bool), "geometry_supervision_valid": torch.ones(1, dtype=torch.bool), "audio_supervision_valid": torch.ones(1, dtype=torch.bool), "counterfactual_supervision_valid": torch.ones(1, dtype=torch.bool), "temporal_supervision_valid": torch.zeros(1, dtype=torch.bool)}
    result: dict[str, dict[str, float]] = {}
    for stage in ("M0", "M1", "M2", "M3"):
        output = target.clone().requires_grad_()
        prediction = {"direct_mouth_rgb": output, "reference_skin_rgb": output, "transition_rgb": output, "completed_lower_face": output * edit, "final_output": output, "alpha": edit, "reference_permuted_final_output": output, "reference_counterfactual_final_output": 1 - output, "audio_shifted_final_output": 1 - output, "audio_shuffled_final_output": 1 - output}
        probe = _ControlledGeometryProbe() if stage in {"M2", "M3"} else None
        authority = _ControlledAuthorityScorer() if stage == "M3" else None
        loss, metrics = LNetV1Loss(LNetV1LossConfig(stage_id=stage), geometry_probe=probe, authority_scorer=authority)(prediction, batch)
        loss.backward()
        metrics["gradient_finite"] = float(output.grad is not None and torch.isfinite(output.grad).all())
        result[stage] = metrics
    identical = target.clone().requires_grad_()
    identical_prediction = {"direct_mouth_rgb": identical, "reference_skin_rgb": identical, "transition_rgb": identical, "completed_lower_face": identical * edit, "final_output": identical, "alpha": edit, "reference_permuted_final_output": identical, "reference_counterfactual_final_output": 1 - identical, "audio_shifted_final_output": identical, "audio_shuffled_final_output": identical}
    _, identical_metrics = LNetV1Loss(
        LNetV1LossConfig(stage_id="M3"),
        geometry_probe=_ControlledGeometryProbe(),
        authority_scorer=_ControlledAuthorityScorer(),
    )(identical_prediction, batch)
    result["M3_identical_audio_outputs"] = identical_metrics
    return result


def run_qa_smoke(args: argparse.Namespace, dataset: LowerFaceLNetV1Dataset, loader: DataLoader) -> Path:
    if args.stage != "M0":
        raise LauncherContractError("--qa-smoke is intentionally bounded to M0; M2-M5 frozen components are tested separately")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = next(iter(loader))
    seed_everything(args.seed)
    cpu = torch.device("cpu")
    first = _trainer(args, cpu)
    step1 = first.train_step(data)
    step1_path = first.save_checkpoint(args.output_dir / "checkpoint_step1.pth", metrics=step1)
    uninterrupted_metrics = first.train_step(data)
    uninterrupted_state = copy.deepcopy(first.model.state_dict())

    seed_everything(args.seed + 1)
    resumed = _trainer(args, cpu)
    resumed.load_checkpoint(step1_path, expected_sha256=file_sha256(step1_path))
    resumed_metrics = resumed.train_step(data)
    resume_exact = _state_exact(uninterrupted_state, resumed.model.state_dict()) and uninterrupted_metrics["total"] == resumed_metrics["total"]
    last_path = resumed.save_checkpoint(args.output_dir / "checkpoint_last.pth", metrics=resumed_metrics)
    gate_input = _gate_metrics(resumed_metrics)
    eligible, reasons = candidate_eligibility(gate_input, CandidateGateConfig())
    if eligible:
        resumed.save_checkpoint(args.output_dir / "checkpoint_best.pth", metrics=gate_input)

    cuda_report: dict[str, str | bool | float] = {"available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        seed_everything(args.seed)
        torch.cuda.reset_peak_memory_stats()
        cuda_trainer = _trainer(args, torch.device("cuda"))
        cuda_metrics = cuda_trainer.train_step(data)
        cuda_report.update(ran=True, amp_enabled=not args.no_amp, total=cuda_metrics["total"], peak_allocated_bytes=torch.cuda.max_memory_allocated())
        del cuda_trainer
        torch.cuda.empty_cache()
    else:
        cuda_report.update(ran=False, skip_reason="torch.cuda.is_available() is false")

    counts = Counter(str(record["tuple_type"]) for record in dataset.records)
    trainable = sum(parameter.numel() for parameter in resumed.model.parameters() if parameter.requires_grad)
    total_parameters = sum(parameter.numel() for parameter in resumed.model.parameters())
    report = {
        "schema_version": "lower_face_lnet_v1_t4_qa_v2",
        "architecture_id": resumed.model.architecture_id,
        "stage": args.stage,
        "config": {**vars(args), "manifest": str(args.manifest), "index": str(args.index), "output_dir": str(args.output_dir), "resume": str(args.resume) if args.resume else ""},
        "parameter_count": total_parameters,
        "trainable_parameter_count": trainable,
        "tuple_counts": dict(sorted(counts.items())),
        "loss_metrics": resumed_metrics,
        "valid_counts": {name: value for name, value in resumed_metrics.items() if name.startswith("valid_") or name.endswith("support_pixels")},
        "gradient_norm": resumed_metrics.get("gradient_norm"),
        "resume_comparison": {"exact": resume_exact, "expected_step": 2, "observed_step": resumed.global_step, "uninterrupted_total": uninterrupted_metrics["total"], "resumed_total": resumed_metrics["total"]},
        "checkpoints": {"step1": str(step1_path), "step1_sha256": file_sha256(step1_path), "last": str(last_path), "last_sha256": file_sha256(last_path)},
        "candidate": {"eligible": eligible, "reasons": reasons, "gate_fields": gate_input},
        "frozen_component_identities": resumed.component_identities,
        "condition_probes_m0_m3": _condition_probe(),
        "cpu": {"ran": True, "amp_enabled": False, "device": "cpu"},
        "cuda": cuda_report,
        "commands": [" ".join(sys.argv)],
    }
    if not resume_exact:
        raise LauncherContractError("CPU save/resume next-step state is not exactly equivalent")
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    json.loads(report_path.read_text(encoding="utf-8"))
    print(json.dumps({"qa_report": str(report_path), "resume_exact": resume_exact, "candidate_eligible": eligible}))
    return report_path


def run_training(args: argparse.Namespace, loader: DataLoader, validation_loader: DataLoader) -> None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise LauncherContractError("--device cuda requested but CUDA is unavailable")
    trainer = _trainer(args, device)
    if args.resume:
        trainer.load_checkpoint(args.resume, expected_sha256=args.resume_sha256)
    if args.init_checkpoint:
        if not all((args.init_checkpoint_sha256, args.init_gate, args.init_gate_sha256)):
            raise LauncherContractError(
                "--init-checkpoint requires its SHA plus --init-gate and gate SHA"
            )
        trainer.promote_from_previous_stage(
            args.init_checkpoint,
            expected_sha256=args.init_checkpoint_sha256,
            gate_path=args.init_gate,
            expected_gate_sha256=args.init_gate_sha256,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    schedule = TrainingSchedule(
        validate_every=args.validate_every,
        checkpoint_every=args.checkpoint_every,
        patience=args.patience,
        minimum_optimizer_steps=args.minimum_optimizer_steps,
    )
    fixed_validation_ids = tuple(
        sample_id
        for data in validation_loader
        for sample_id in _batch_sample_ids(data)
    )
    fixed_cohort_sha256 = hashlib.sha256(
        "\n".join(fixed_validation_ids).encode()
    ).hexdigest()
    artifacts = TrainingArtifactStore(
        args.output_dir, schedule, fixed_cohort_sha256=fixed_cohort_sha256
    )
    stop = False
    latest: dict[str, float] = {}
    resume_skip = (
        trainer.global_step * trainer.config.gradient_accumulation_steps
    ) % len(loader)
    for epoch in range(trainer.epoch, args.epochs if args.max_optimizer_steps is None else 1_000_000):
        trainer.epoch = epoch
        for batch_index, data in enumerate(
            tqdm(loader, desc=f"{args.stage} epoch {epoch + 1}/{args.epochs}")
        ):
            if epoch == trainer.epoch and batch_index < resume_skip:
                continue
            before = trainer.global_step
            latest = trainer.train_step(data)
            if trainer.global_step == before:
                continue
            history = {
                "event": "optimizer_step", "optimizer_step": trainer.global_step,
                "epoch": trainer.epoch, "sample_ids": "|".join(_batch_sample_ids(data)),
                "loss": latest["total"], "lr": trainer.optimizer.param_groups[0]["lr"],
            }
            artifacts.append_history(history)
            if schedule.checkpoint_due(trainer.global_step):
                artifacts.save_periodic(trainer, latest)
            if schedule.validation_due(trainer.global_step):
                last = args.output_dir / "checkpoint_last.pth"
                if not last.exists():
                    trainer.save_checkpoint(last, metrics=latest)
                report = _validate_fixed(
                    trainer, validation_loader, checkpoint_sha256=file_sha256(last)
                )
                report_path = args.output_dir / f"validation_step_{trainer.global_step:06d}.json"
                report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
                improved = (
                    trainer.best_ranking_value is None
                    or report.ranking_value < trainer.best_ranking_value
                )
                if improved and report.gate_passed:
                    artifacts.save_best(trainer, report)
                    trainer.best_ranking_value = report.ranking_value
                    trainer.validations_without_improvement = 0
                else:
                    trainer.validations_without_improvement += 1
                artifacts.append_history({
                    "event": "validation", "optimizer_step": trainer.global_step,
                    "complete": True, "gate_passed": report.gate_passed,
                    "ranking_value": report.ranking_value,
                })
                if schedule.patience_exhausted(
                    trainer.global_step, trainer.validations_without_improvement
                ):
                    stop = True
            if args.max_optimizer_steps is not None and trainer.global_step >= args.max_optimizer_steps:
                stop = True
            if stop:
                break
        if stop:
            break
        trainer.epoch = epoch + 1
        resume_skip = 0
    path = trainer.save_checkpoint(args.output_dir / "checkpoint_last.pth", metrics=latest)
    print(json.dumps({"epoch": trainer.epoch, "global_step": trainer.global_step, "checkpoint": str(path), "metrics": latest}, sort_keys=True))


def main() -> None:
    args = parse_args()
    _resolve_data_paths(args)
    seed_everything(args.seed)
    dataset = LowerFaceLNetV1Dataset(args.manifest, args.index, "train")
    loader = _aligned_loader(dataset, args)
    validation_dataset = LowerFaceLNetV1Dataset(args.manifest, args.index, "val")
    validation_loader = _aligned_loader(validation_dataset, args)
    if args.stage in {"M4", "M5"}:
        sample = next(iter(loader))
        if "syncnet_mel" not in sample:
            raise LauncherContractError(f"{args.stage} sequence16 data must supply syncnet_mel")
    if args.qa_smoke:
        run_qa_smoke(args, dataset, loader)
    else:
        run_training(args, loader, validation_loader)


if __name__ == "__main__":
    main()
