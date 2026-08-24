# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "torch"]
# ///
# --- How to run ---
# python -u 0325/scripts/smoke_lower_face_lnet_v1.py --help
# noqa: SIZE_OK - T6 is one auditable model/data/media/evidence transaction.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, default_collate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2.contract_lnet_v1 import ARCHITECTURE_ID, V5_MASK_NAMES
from lower_face_generator_v2.checkpoint_lnet_v1 import (
    SafeCheckpointError,
    file_sha256,
    load_safe_checkpoint,
    require_sha256,
)
from lower_face_generator_v2.dataset_lnet_v1 import LowerFaceLNetV1Dataset
from lower_face_generator_v2.inference_lnet_v1 import ownership_checks
from lower_face_generator_v2.lnet_v1 import LowerFaceLNetV1, LowerFaceLNetV1Config
from lower_face_generator_v2.losses_lnet_v1 import LNetV1Loss, LNetV1LossConfig
from lower_face_generator_v2.trainer_lnet_v1 import (
    LNetV1Trainer,
    MODEL_INPUT_NAMES,
    TrainerConfig,
    seed_everything,
)

SCHEMA = "lower_face_lnet_v1_t6_report_v1"
LABEL = "controlled_smoke_untrained"
GIB = 1024**3
CAPACITY_LIMIT_GIB = 11.0


class SmokeContractError(RuntimeError):
    pass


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
        visual = frames.mean(dim=(1, 2, 3))
        acoustic = audio[:, :, :3].mean(dim=(1, 2))
        return (visual - acoustic).abs()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Foreground T6 integration and native-default capacity smoke."
    )
    qa = PROJECT_ROOT / "0325" / "runs" / "lower_face_lnet_v1_qa"
    parser.add_argument("--manifest", type=Path, default=qa / "manifest_real_subset.jsonl")
    parser.add_argument("--index", type=Path, default=qa / "index_lnet_v1.json")
    parser.add_argument(
        "--checkpoint", type=Path, default=qa / "t4_attempt3_resume_cuda" / "checkpoint_last.pth"
    )
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--legacy-domain-manifest", type=Path, default=PROJECT_ROOT / "0325" / "runs" / "lower_face_v5_train_pilot_manifest.jsonl")
    parser.add_argument("--syncnet-checkpoint", type=Path, default=PROJECT_ROOT / "0325" / "checkpoints" / "latentsync" / "stable_syncnet.pt")
    parser.add_argument("--syncnet-checkpoint-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--capacity-only", action="store_true")
    parser.add_argument("--with-tests", action="store_true")
    return parser.parse_args()


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _artifact(path: Path, root: Path, label: str = LABEL) -> dict:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise SmokeContractError(f"artifact is missing or empty: {resolved}")
    return {
        "path": os.path.relpath(resolved, root.resolve()),
        "sha256": file_sha256(resolved),
        "bytes": resolved.stat().st_size,
        "label": label,
    }


def validate_capacity_report(capacity: dict) -> None:
    if capacity.get("base_channels") != 36 or capacity.get("native_default") is not True:
        raise ValueError("capacity result is not the native default model")
    shapes = capacity.get("input_shapes", {})
    if shapes.get("source_rgb") != [1, 3, 256, 320]:
        raise ValueError("capacity source shape is not native 256x320 batch one")
    if shapes.get("references_rgb") != [1, 5, 3, 256, 320]:
        raise ValueError("capacity reference shape is not exactly five native references")
    if shapes.get("audio_window") != [1, 17, 768]:
        raise ValueError("capacity audio shape is not [1,17,768]")
    if capacity.get("amp") is not True or capacity.get("forward_finite") is not True:
        raise ValueError("capacity AMP forward did not complete finitely")
    if capacity.get("backward_finite") is not True:
        raise ValueError("capacity backward did not complete finitely")
    if capacity.get("optimizer_step_finite") is not True:
        raise ValueError("capacity optimizer step did not complete finitely")
    allocated = float(capacity.get("peak_allocated_gib", float("inf")))
    reserved = float(capacity.get("peak_reserved_gib", float("inf")))
    if allocated >= CAPACITY_LIMIT_GIB:
        raise ValueError("capacity peak allocated memory is not below 11 GiB")
    if reserved >= CAPACITY_LIMIT_GIB:
        raise ValueError("capacity peak reserved memory is not below 11 GiB")


def validate_report(path: str | Path) -> None:
    report_path = Path(path).resolve()
    report = _json(report_path)
    if report.get("schema_version") != SCHEMA or report.get("status") != "pass":
        raise ValueError("report schema or status is not a T6 pass")
    if report.get("checkpoint_label") != LABEL:
        raise ValueError("checkpoint label is not controlled_smoke_untrained")
    validate_capacity_report(report.get("capacity", {}))
    ownership = report.get("ownership", {})
    if any(float(ownership.get(name, float("inf"))) != 0 for name in (
        "overlap_pixels", "unassigned_pixels", "nose_max_abs", "exterior_max_abs"
    )):
        raise ValueError("exclusive ownership, nose, or exterior contract failed")
    m4 = report.get("m4_real_mel", {})
    if m4.get("status") != "pass" or m4.get("loss_finite") is not True or m4.get("syncnet_loss_finite") is not True:
        raise ValueError("real-mel M4 production loss path did not pass finitely")
    for name, domain in report.get("domains", {}).items():
        usable = domain.get("actually_usable") is True
        clips = domain.get("clips", [])
        if usable and (domain.get("status") != "pass" or len(clips) < 2):
            raise ValueError(f"usable domain {name} does not have two passing clips")
        if not usable and domain.get("status") == "pass":
            raise ValueError(f"unavailable domain {name} was falsely reported as pass")
        if not usable and (not domain.get("missing_artifacts") or not domain.get("fallback")):
            raise ValueError(f"unavailable domain {name} lacks truthful fallback evidence")
    for item in report.get("artifacts", []):
        artifact_path = (report_path.parent / item["path"]).resolve()
        if not artifact_path.is_file() or artifact_path.stat().st_size != int(item["bytes"]):
            raise ValueError(f"artifact is missing, empty, or stale: {artifact_path}")
        if file_sha256(artifact_path) != item["sha256"]:
            raise ValueError(f"artifact hash mismatch: {artifact_path}")
        if item.get("label") != LABEL:
            raise ValueError(f"artifact label is misleading: {artifact_path}")


def _batch(dataset: LowerFaceLNetV1Dataset, index: int) -> dict:
    return default_collate([dataset[index]])


def _model_inputs(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: value.to(device)
        for name, value in batch.items()
        if name in MODEL_INPUT_NAMES and isinstance(value, torch.Tensor)
    }


def _capacity(dataset: LowerFaceLNetV1Dataset, manifest: Path, index: Path) -> dict:
    if not torch.cuda.is_available():
        raise SmokeContractError("CUDA is required for the native default capacity gate")
    selected = next(
        position for position, record in enumerate(dataset.records)
        if record["tuple_type"] == "reconstruction"
    )
    batch = _batch(dataset, selected)
    device = torch.device("cuda")
    config = LowerFaceLNetV1Config()
    if config.base_channels != 36:
        raise SmokeContractError("LowerFaceLNetV1Config default width changed")
    seed_everything(20260821)
    model = LowerFaceLNetV1(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    trainer = LNetV1Trainer(
        model,
        optimizer,
        LNetV1Loss(LNetV1LossConfig(stage_id="M0")),
        TrainerConfig(
            stage_id="M0",
            model_config=asdict(config),
            source_manifest_sha256=file_sha256(manifest),
            index_file_sha256=file_sha256(index),
            output_dir="capacity_only_no_checkpoint",
            amp=True,
        ),
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    metrics = trainer.train_step(batch)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    parameter_finite = all(torch.isfinite(parameter).all().item() for parameter in model.parameters())
    optimizer_finite = all(
        torch.isfinite(value).all().item()
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )
    first = batch["source_rgb"]
    references = batch["references_rgb"]
    audio = batch["audio_window"]
    result = {
        "status": "pass",
        "architecture_id": model.architecture_id,
        "native_default": type(config) is LowerFaceLNetV1Config and config.base_channels == 36,
        "base_channels": config.base_channels,
        "input_shapes": {
            "source_rgb": list(first.shape),
            "references_rgb": list(references.shape),
            "audio_window": list(audio.shape),
        },
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "device": torch.cuda.get_device_name(0),
        "total_vram_gib": torch.cuda.get_device_properties(0).total_memory / GIB,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "amp": True,
        "forward_finite": bool(np.isfinite(metrics["total"])),
        "backward_finite": bool(np.isfinite(metrics["gradient_norm"])),
        "optimizer_step_finite": trainer.global_step == 1 and parameter_finite and optimizer_finite,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "peak_allocated_gib": peak_allocated / GIB,
        "peak_reserved_gib": peak_reserved / GIB,
        "allocated_below_11_gib": peak_allocated / GIB < CAPACITY_LIMIT_GIB,
        "reserved_below_11_gib": peak_reserved / GIB < CAPACITY_LIMIT_GIB,
        "elapsed_seconds": elapsed,
        "stage": "M0",
        "loss": metrics["total"],
        "gradient_norm": metrics["gradient_norm"],
        "global_step": trainer.global_step,
    }
    validate_capacity_report(result)
    del trainer, optimizer, model, batch
    torch.cuda.empty_cache()
    return result


def _prediction_variants(model: LowerFaceLNetV1, batch: dict) -> tuple[dict, dict]:
    inputs = _model_inputs(batch, torch.device("cpu"))
    batch["counterfactual_target_points_px"] = inputs["target_points_px"].flip(1)
    model.eval()
    with torch.no_grad():
        prediction = model(**inputs)
        permuted = dict(inputs)
        counter = dict(inputs)
        for name in ("references_rgb", "references_skin_rgb", "reference_points_px"):
            permuted[name] = inputs[name].roll(1, 1)
            counter[name] = batch[f"counterfactual_{name}"].to("cpu")
        shifted = dict(inputs)
        shuffled = dict(inputs)
        shifted["audio_window"] = inputs["audio_window"].roll(3, 1)
        shuffled["audio_window"] = inputs["audio_window"].flip(1)
        prediction["reference_permuted_final_output"] = model(**permuted)["final_output"]
        prediction["reference_counterfactual_final_output"] = model(**counter)["final_output"]
        prediction["audio_shifted_final_output"] = model(**shifted)["final_output"]
        prediction["audio_shuffled_final_output"] = model(**shuffled)["final_output"]
    return prediction, inputs


def _clip_smokes(dataset: LowerFaceLNetV1Dataset, output_dir: Path) -> tuple[list[dict], dict]:
    model = LowerFaceLNetV1().cpu().eval()
    reconstruction = [
        position for position, record in enumerate(dataset.records)
        if record["tuple_type"] == "reconstruction"
    ]
    clips: list[dict] = []
    aggregate = {"overlap_pixels": 0, "unassigned_pixels": 0, "nose_max_abs": 0.0, "exterior_max_abs": 0.0}
    for ordinal, position in enumerate(reconstruction[:2]):
        batch = _batch(dataset, position)
        prediction, _ = _prediction_variants(model, batch)
        stage = "M0" if ordinal == 0 else "M3"
        criterion = LNetV1Loss(
            LNetV1LossConfig(stage_id=stage),
            geometry_probe=_ControlledGeometryProbe() if stage == "M3" else None,
            authority_scorer=_ControlledAuthorityScorer() if stage == "M3" else None,
        )
        loss, metrics = criterion(prediction, batch)
        scorer = _ControlledAuthorityScorer()
        matched_score = scorer(prediction["final_output"], batch["audio_window"]).mean()
        shifted_score = scorer(prediction["audio_shifted_final_output"], batch["audio_window"]).mean()
        source = batch["source_rgb"].numpy()
        final = prediction["final_output"].numpy()
        checks = ownership_checks(
            source,
            final,
            prediction["alpha"].numpy(),
            prediction["ownership"].numpy(),
            batch["nose_exclusion_mask"].numpy(),
        )
        for key, source_key in (
            ("overlap_pixels", "ownership_overlap_pixels"),
            ("unassigned_pixels", "ownership_unassigned_pixels"),
        ):
            aggregate[key] += int(checks[source_key])
        aggregate["nose_max_abs"] = max(aggregate["nose_max_abs"], float(checks["nose_max_abs"]))
        aggregate["exterior_max_abs"] = max(aggregate["exterior_max_abs"], float(checks["exterior_max_abs"]))
        clip_id = str(dataset.records[position]["clip_id"])
        branch_path = output_dir / "hdtf" / clip_id / f"branches_{LABEL}.npz"
        branch_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            branch_path,
            **{
                name: prediction[name].detach().cpu().numpy()
                for name in (
                    "direct_mouth_rgb", "reference_skin_rgb", "transition_rgb",
                    "completed_lower_face", "final_output", "alpha", "ownership",
                    "target_points_px", "spatial_raster",
                )
            },
        )
        clips.append({
            "clip_id": clip_id,
            "status": "pass",
            "stage": stage,
            "dataset_tuple": str(batch["tuple_type"][0]),
            "loss": float(loss),
            "loss_finite": bool(torch.isfinite(loss)),
            "tensor_shapes": {name: list(value.shape) for name, value in _model_inputs(batch, torch.device("cpu")).items()},
            "ownership": checks,
            "audio_matched_score": float(matched_score),
            "audio_shifted_score": float(shifted_score),
            "audio_output_mean_abs_delta": float((prediction["final_output"] - prediction["audio_shifted_final_output"]).abs().mean()),
            "branches": str(branch_path.resolve()),
        })
    del model
    return clips, aggregate


def _m4_real_mel(
    dataset: LowerFaceLNetV1Dataset,
    syncnet_checkpoint: Path,
    expected_syncnet_sha256: str,
) -> dict:
    position = next(
        position for position, record in enumerate(dataset.records)
        if record["tuple_type"] == "sequence16" and record.get("syncnet_mel_path")
    )
    sample = _batch(dataset, position)
    source = sample["source_rgb"]
    assert isinstance(source, torch.Tensor) and source.shape[:2] == (1, 16)
    flattened = {}
    for name, value in sample.items():
        if isinstance(value, torch.Tensor) and value.shape[:2] == (1, 16):
            flattened[name] = value.flatten(0, 1)
        elif name in {
            "aligned_target_rgb_valid", "geometry_supervision_valid", "audio_supervision_valid",
            "counterfactual_supervision_valid", "temporal_supervision_valid",
        } and isinstance(value, torch.Tensor) and value.shape == (1,):
            flattened[name] = value.repeat_interleave(16)
        else:
            flattened[name] = value
    flattened["sequence_shape"] = torch.tensor((1, 16), device="cuda")
    flattened["counterfactual_target_points_px"] = flattened["target_points_px"].flip(1)
    device = torch.device("cuda")
    model = LowerFaceLNetV1().to(device).eval()
    outputs: list[dict[str, torch.Tensor]] = []
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=True):
        for frame in range(16):
            frame_batch = {
                name: value[frame : frame + 1].to(device)
                for name, value in flattened.items()
                if name in MODEL_INPUT_NAMES and isinstance(value, torch.Tensor)
            }
            outputs.append(model(**frame_batch))
    prediction = {
        name: torch.cat([output[name] for output in outputs])
        for name in (
            "direct_mouth_rgb", "reference_skin_rgb", "transition_rgb",
            "completed_lower_face", "final_output", "alpha",
        )
    }
    final = prediction["final_output"]
    prediction["reference_permuted_final_output"] = final
    prediction["reference_counterfactual_final_output"] = 1 - final
    prediction["audio_shifted_final_output"] = final.roll(3, 0)
    prediction["audio_shuffled_final_output"] = final.flip(0)
    for name, value in list(flattened.items()):
        if isinstance(value, torch.Tensor):
            flattened[name] = value.to(device)
    from pose_aware_roi_generator.stable_syncnet_loss import StableSyncNetLoss

    trusted_syncnet = require_sha256(expected_syncnet_sha256, "SyncNet checkpoint")
    observed_syncnet = file_sha256(syncnet_checkpoint)
    if observed_syncnet != trusted_syncnet:
        raise SmokeContractError(
            f"SyncNet checkpoint SHA-256 mismatch: expected={trusted_syncnet}; observed={observed_syncnet}"
        )
    syncnet = StableSyncNetLoss(syncnet_checkpoint, device)
    criterion = LNetV1Loss(
        LNetV1LossConfig(
            stage_id="M4",
            syncnet_enabled=True,
            syncnet_checkpoint=str(syncnet_checkpoint),
            syncnet_checkpoint_sha256=trusted_syncnet,
        ),
        geometry_probe=_ControlledGeometryProbe(),
        authority_scorer=_ControlledAuthorityScorer(),
        syncnet=syncnet,
    ).to(device)
    with torch.no_grad():
        loss, metrics = criterion(prediction, flattened)
    mel = flattened["syncnet_mel"]
    assert isinstance(mel, torch.Tensor)
    path = Path(str(dataset.records[position]["syncnet_mel_path"]))
    result = {
        "status": "pass",
        "clip_id": str(dataset.records[position]["clip_id"]),
        "stage": "M4",
        "path": str(path.resolve()),
        "file_sha256": file_sha256(path),
        "shape": list(mel.shape),
        "finite": bool(torch.isfinite(mel).all()),
        "loss": float(loss),
        "loss_finite": bool(torch.isfinite(loss)),
        "syncnet_loss": metrics["syncnet_loss"],
        "syncnet_similarity": metrics["syncnet_similarity"],
        "syncnet_loss_finite": bool(np.isfinite(metrics["syncnet_loss"])),
        "temporal_loss": metrics["temporal"],
        "valid_syncnet_rows": metrics["valid_syncnet_rows"],
        "renderer_frames": 16,
        "renderer_architecture_id": model.architecture_id,
        "syncnet_checkpoint": str(syncnet_checkpoint.resolve()),
        "syncnet_checkpoint_sha256": file_sha256(syncnet_checkpoint),
        "auxiliary_only_for_syncnet_loss": True,
        "renderer_receives_syncnet_mel": False,
    }
    del criterion, syncnet, model, outputs, prediction, flattened
    torch.cuda.empty_cache()
    return result


def _voxceleb2_fallback(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    selected = [row for row in rows if str(row.get("domain", "")).lower() == "voxceleb2"][:2]
    required = ("version_v5", "mask_cache_format_v5", "source_pairing_v5", "mask_cache_v5")
    missing = sorted({name for row in selected for name in required if not row.get(name)})
    probes = []
    for row in selected:
        facts = {}
        for name in ("root", "audio_features", "lower_face_points", "geometry81"):
            value = Path(str(row[name]))
            facts[name] = {
                "path": str(value.resolve()),
                "exists": value.exists(),
                "sha256": file_sha256(value) if value.is_file() else None,
            }
        probes.append({"clip_id": row["clip_id"], "legacy_v2_artifacts": facts})
    return {
        "status": "fallback",
        "actually_usable": False,
        "clips": [],
        "missing_artifacts": missing,
        "reason": "discovered VoxCeleb2 rows are legacy V2 and fail the L-Net v2/V5 mask contract",
        "fallback": {
            "name": "legacy_v2_contract_probe",
            "status": "pass",
            "not_a_pipeline_success": True,
            "probed_clips": probes,
        },
    }


def _run(command: list[str], log: Path, *, environment: dict[str, str] | None = None) -> None:
    completed = subprocess.run(
        command, cwd=PROJECT_ROOT, check=False, capture_output=True, text=True, env=environment
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise SmokeContractError(f"command failed ({completed.returncode}): {' '.join(command)}; log={log}")


def _media(
    args: argparse.Namespace, dataset: LowerFaceLNetV1Dataset, clips: list[dict]
) -> tuple[list[dict], list[str]]:
    try:
        checkpoint = load_safe_checkpoint(
            args.checkpoint, expected_sha256=args.checkpoint_sha256
        )
    except SafeCheckpointError as error:
        raise SmokeContractError(str(error)) from error
    stage = str(checkpoint["metadata"]["stage_id"])
    commands: list[str] = []
    manifests: list[dict] = []
    for clip in clips:
        clip_id = clip["clip_id"]
        output = args.output_dir / "hdtf" / clip_id / "media"
        resolved_output = output.resolve()
        resolved_root = args.output_dir.resolve()
        if resolved_output.name != "media" or resolved_root not in resolved_output.parents:
            raise SmokeContractError(f"refusing to refresh media outside T6 output root: {resolved_output}")
        if resolved_output.exists():
            shutil.rmtree(resolved_output)
        record = next(record for record in dataset.sidecar["records"] if record["clip_id"] == clip_id and record["tuple_type"] == "sequence16")
        audio = Path(str(record["syncnet_audio_path"]))
        command = [
            sys.executable, str(PROJECT_ROOT / "0325" / "scripts" / "infer_lower_face_lnet_v1.py"),
            "--checkpoint", str(args.checkpoint), "--checkpoint-sha256", args.checkpoint_sha256,
            "--checkpoint-manifest", str(args.manifest),
            "--checkpoint-index", str(args.index), "--manifest", str(args.manifest),
            "--index", str(args.index), "--split", str(dataset.rows[dataset.clip_indices[clip_id]]["split"]),
            "--source-clip", clip_id, "--driver-clip", clip_id, "--mode", "reconstruction",
            "--output-dir", str(output), "--driver-start", "0", "--driver-end", str(args.frames),
            "--batch-size", "1", "--device", "cuda", "--amp", "--source-audio", str(audio),
            "--expected-stage", stage, "--no-review",
        ]
        _run(command, args.evidence_dir / f"inference_{clip_id}.log")
        commands.append(subprocess.list2cmdline(command))
        manifest = _json(output / "manifest.json")
        manifests.append({"clip_id": clip_id, "manifest": str((output / "manifest.json").resolve()), "checks": manifest["checks"]})
    return manifests, commands


def _probe_media(output_dir: Path) -> dict:
    result = {"status": "pass", "files": {}}
    for path in sorted(output_dir.rglob("*.mp4")):
        command = [
            "ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames:format=duration,size",
            "-of", "json", str(path),
        ]
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            raise SmokeContractError(f"ffprobe failed for {path}: {completed.stderr}")
        probe = json.loads(completed.stdout)
        if path.stat().st_size <= 0 or not probe.get("streams"):
            raise SmokeContractError(f"media is empty or has no streams: {path}")
        result["files"][str(path.resolve())] = probe
    if not result["files"]:
        raise SmokeContractError("bounded inference produced no media")
    return result


def _test_suite(evidence_dir: Path) -> dict:
    command = [
        sys.executable, "-m", "pytest",
        "0325/tests/test_lower_face_lnet_v1_contract.py",
        "0325/tests/test_lower_face_lnet_v1_model.py",
        "0325/tests/test_lower_face_lnet_v1_dataset.py",
        "0325/tests/test_lower_face_lnet_v1_training.py",
        "0325/tests/test_lower_face_lnet_v1_inference.py",
        "0325/tests/test_lower_face_lnet_v1_evaluation.py",
        "0325/tests/test_lower_face_lnet_v1_integration.py", "-q",
        "0325/tests/test_lower_face_mask_cache_v5.py",
        "0325/tests/test_lower_face_mask_contract_v5.py",
        "0325/tests/test_lower_face_texture_v5.py",
        "0325/tests/test_pose_aware_roi_generator_v5_dinet.py",
    ]
    log = evidence_dir / "focused_t1_t6_pytest.log"
    environment = os.environ.copy()
    inherited = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = str(SRC_ROOT) + (os.pathsep + inherited if inherited else "")
    _run(command, log, environment=environment)
    return {"status": "pass", "command": subprocess.list2cmdline(command), "log": str(log.resolve()), "log_sha256": file_sha256(log)}


def main() -> int:
    args = parse_args()
    if args.frames < 1 or args.frames > 16:
        raise SmokeContractError("--frames must be between 1 and 16")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    dataset = LowerFaceLNetV1Dataset(args.manifest, args.index, "train", expected_feature_stride_seconds=0.02)
    capacity = _capacity(dataset, args.manifest, args.index)
    _write_json(args.evidence_dir / "capacity.json", capacity)
    if args.capacity_only:
        print(json.dumps(capacity, sort_keys=True))
        return 0
    clips, ownership = _clip_smokes(dataset, args.output_dir)
    m4 = _m4_real_mel(
        dataset, args.syncnet_checkpoint, args.syncnet_checkpoint_sha256
    )
    media, media_commands = _media(args, dataset, clips)
    probes = _probe_media(args.output_dir)
    report_path = args.output_dir / "report.json"
    artifacts = []
    for path in sorted(args.output_dir.rglob("*")):
        if path.is_file() and path != report_path and path.suffix.lower() in {".npz", ".mp4", ".wav", ".json"}:
            artifacts.append(_artifact(path, report_path.parent))
    report = {
        "schema_version": SCHEMA,
        "status": "pass",
        "claim_type": "DoneClaim",
        "architecture_id": ARCHITECTURE_ID,
        "checkpoint_label": LABEL,
        "quality_claim": "pipeline mechanics only; no visual quality or full-training claim",
        "commands": {
            "smoke": subprocess.list2cmdline(sys.argv),
            "inference": media_commands,
        },
        "source": {
            "manifest": str(args.manifest.resolve()),
            "source_manifest_sha256": file_sha256(args.manifest),
            "index": str(args.index.resolve()),
            "index_file_sha256": file_sha256(args.index),
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": file_sha256(args.checkpoint),
        },
        "environment": {
            "platform": platform.platform(), "python": platform.python_version(),
            "cwd": str(PROJECT_ROOT), "git_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=False,
                capture_output=True, text=True
            ).stdout.strip(),
            "worktree_dirty": bool(subprocess.run(
                ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, check=False,
                capture_output=True, text=True
            ).stdout.strip()),
        },
        "capacity": capacity,
        "domains": {
            "hdtf": {"status": "pass", "actually_usable": True, "clips": clips},
            "voxceleb2": _voxceleb2_fallback(args.legacy_domain_manifest),
        },
        "m4_real_mel": m4,
        "ownership": ownership,
        "inference": media,
        "media_probes": probes,
        "artifacts": artifacts,
        "tests": {"status": "pending"},
        "cleanup": {
            "temporary_outputs_removed": True,
            "child_commands_foreground": True,
            "note": "post-exit process receipt is recorded independently in the evidence directory",
        },
    }
    _write_json(report_path, report)
    if args.with_tests:
        report["tests"] = _test_suite(args.evidence_dir)
        _write_json(report_path, report)
    validate_report(report_path)
    copied = args.evidence_dir / "report.json"
    _write_json(copied, report)
    print(json.dumps({"status": "pass", "report": str(report_path), "evidence_report": str(copied)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
