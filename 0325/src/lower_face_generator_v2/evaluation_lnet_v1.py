from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import torch

from .generated_metrics_lnet_v1 import (
    LPIPS_BACKBONE,
    LPIPS_INPUT_RANGE,
    LPIPS_PACKAGE,
    EvaluationContractError,
    PerceptualModel,
    branch_head_metrics,
    frequency_ratios,
    lip_landmark_metrics,
    masked_reconstruction_metrics,
    official_lpips,
    target_relative_temporal_lpips,
)
from .protocol_lnet_v1 import VARIANT_NAMES, ProtocolPayload, load_protocol


PIXEL_METRICS: Final = frozenset({"psnr", "ssim", "lpips", "editable_psnr", "mouth_psnr"})
Mode = Literal["reconstruction", "cross_drive"]


@dataclass(frozen=True, slots=True)
class ClipMetric:
    clip_id: str
    identity: str
    editable_pixels: int
    mouth_pixels: int
    editable_mse: float
    mouth_mse: float
    editable_ssim: float
    mouth_ssim: float
    editable_lpips_alex: float | None = None
    mouth_lpips_alex: float | None = None
    target_relative_temporal_lpips: float | None = None
    laplacian_energy_ratio: float | None = None
    high_frequency_energy_ratio: float | None = None
    lip_lmd_px: float | None = None
    landmark_velocity_error_px: float | None = None


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise EvaluationContractError(f"artifact is missing: {path}") from error
    return digest.hexdigest()


def verify_artifact(path: str | Path, expected_sha256: str) -> str:
    observed = file_sha256(path)
    if observed != expected_sha256:
        raise EvaluationContractError(f"stale artifact hash: {path}")
    return observed


def validate_metric_mode(mode: Mode, metrics: Sequence[str]) -> None:
    unknown = set(metrics) - PIXEL_METRICS - {
        "ownership",
        "nose",
        "temporal",
        "sync",
        "authority",
        "geometry",
        "reference_invariance",
    }
    if unknown:
        raise EvaluationContractError(f"unknown metrics: {sorted(unknown)}")
    if mode == "cross_drive" and PIXEL_METRICS.intersection(metrics):
        raise EvaluationContractError(
            "cross-drive frames are unpaired; PSNR, SSIM, and pixel-reference metrics are invalid"
        )


def evaluate_reconstruction_arrays(
    output: np.ndarray,
    target: np.ndarray,
    editable_support: np.ndarray,
    mouth_support: np.ndarray,
    *,
    clip_id: str = "clip",
    identity: str = "identity",
    perceptual: PerceptualModel | None = None,
    geometry_probe: torch.nn.Module | None = None,
    target_points_px: np.ndarray | None = None,
) -> ClipMetric:
    generated = masked_reconstruction_metrics(output, target, editable_support, mouth_support)
    editable_pixels = int(np.asarray(editable_support).sum())
    mouth_pixels = int(np.asarray(mouth_support).sum())
    predicted_height, predicted_width = output.shape[2:]
    crop = (predicted_height // 3, predicted_height, 0, predicted_width)
    editable_lpips = None
    mouth_lpips = None
    temporal_lpips = None
    if perceptual is not None:
        editable_lpips = official_lpips(perceptual, output, target, editable_support, crop)
        mouth_lpips = official_lpips(perceptual, output, target, mouth_support, crop)
        temporal_lpips = target_relative_temporal_lpips(
            perceptual, output, target, mouth_support, crop
        )
    laplacian_ratio, high_frequency_ratio = frequency_ratios(output, target, mouth_support)
    lip_lmd = None
    landmark_velocity = None
    if geometry_probe is not None and target_points_px is not None:
        with torch.inference_mode():
            probe_output = geometry_probe(torch.from_numpy(np.asarray(output)).float())
        predicted_points = probe_output["points_normalized"].detach().cpu().numpy()
        predicted_points *= np.asarray([predicted_width - 1, predicted_height - 1])
        lip_count = min(40, predicted_points.shape[1], target_points_px.shape[1])
        lip_lmd, landmark_velocity = lip_landmark_metrics(
            predicted_points[:, :lip_count], np.asarray(target_points_px)[:, :lip_count]
        )
    return ClipMetric(
        clip_id=clip_id,
        identity=identity,
        editable_pixels=editable_pixels,
        mouth_pixels=mouth_pixels,
        editable_mse=generated.editable_mse,
        mouth_mse=generated.mouth_mse,
        editable_ssim=generated.editable_ssim,
        mouth_ssim=generated.mouth_ssim,
        editable_lpips_alex=editable_lpips,
        mouth_lpips_alex=mouth_lpips,
        target_relative_temporal_lpips=temporal_lpips,
        laplacian_energy_ratio=laplacian_ratio,
        high_frequency_energy_ratio=high_frequency_ratio,
        lip_lmd_px=lip_lmd,
        landmark_velocity_error_px=landmark_velocity,
    )


def _metric_summary(values: Sequence[ClipMetric]) -> dict[str, float | int]:
    editable_pixels = sum(value.editable_pixels for value in values)
    mouth_pixels = sum(value.mouth_pixels for value in values)
    editable_mse = sum(value.editable_mse * value.editable_pixels for value in values) / editable_pixels
    mouth_mse = sum(value.mouth_mse * value.mouth_pixels for value in values) / mouth_pixels
    editable_ssim = sum(value.editable_ssim * value.editable_pixels for value in values) / editable_pixels
    mouth_ssim = sum(value.mouth_ssim * value.mouth_pixels for value in values) / mouth_pixels
    summary: dict[str, float | int] = {
        "clips": len(values),
        "editable_pixels": editable_pixels,
        "mouth_pixels": mouth_pixels,
        "editable_mse": editable_mse,
        "mouth_mse": mouth_mse,
        "editable_psnr": -10 * math.log10(max(editable_mse, 1e-12)),
        "mouth_psnr": -10 * math.log10(max(mouth_mse, 1e-12)),
        "editable_ssim": editable_ssim,
        "mouth_ssim": mouth_ssim,
    }
    optional = (
        "editable_lpips_alex",
        "mouth_lpips_alex",
        "target_relative_temporal_lpips",
        "laplacian_energy_ratio",
        "high_frequency_energy_ratio",
        "lip_lmd_px",
        "landmark_velocity_error_px",
    )
    for key in optional:
        observed = [getattr(value, key) for value in values]
        if all(item is not None for item in observed):
            summary[key] = sum(float(item) for item in observed if item is not None) / len(observed)
    return summary


def aggregate_reconstruction(values: Sequence[ClipMetric]) -> dict[str, dict[str, float | int]]:
    if not values:
        raise EvaluationContractError("reconstruction aggregation has no clips")
    identities: dict[str, list[ClipMetric]] = defaultdict(list)
    for value in values:
        identities[value.identity].append(value)
    identity_summaries = [_metric_summary(group) for group in identities.values()]
    macro_keys = tuple(
        key for key in identity_summaries[0]
        if key not in {"clips", "editable_pixels", "mouth_pixels"}
        and all(key in summary for summary in identity_summaries)
    )
    macro: dict[str, float | int] = {"identities": len(identity_summaries)}
    for key in macro_keys:
        macro[key] = sum(float(summary[key]) for summary in identity_summaries) / len(identity_summaries)
    return {"frame_micro": _metric_summary(values), "identity_macro": macro}


def _load_manifest(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvaluationContractError(f"malformed inference manifest: {path}") from error
    if not isinstance(value, dict):
        raise EvaluationContractError(f"malformed inference manifest: {path}")
    return value


def _pair_lookup(protocol: ProtocolPayload) -> dict[str, dict[str, str]]:
    return {pair["pair_id"]: pair for pair in protocol["pairs"]}


def evaluate_protocol(
    protocol_path: str | Path,
    run_manifests: Sequence[str | Path],
    output_dir: str | Path,
    *,
    metrics: Sequence[str],
    perceptual: PerceptualModel | None = None,
    lpips_weights_sha256: str | None = None,
    geometry_probe: torch.nn.Module | None = None,
    geometry_probe_sha256: str | None = None,
) -> dict:
    protocol = load_protocol(protocol_path)
    pairs = _pair_lookup(protocol)
    seen: set[tuple[str, str]] = set()
    clips: dict[str, list[ClipMetric]] = defaultdict(list)
    cross_rows: dict[str, list[dict[str, str | float | int | bool]]] = defaultdict(list)
    rows: list[dict[str, str | float | int]] = []
    for manifest_path in map(Path, run_manifests):
        run = _load_manifest(manifest_path)
        pair_id, variant = run.get("pair_id"), run.get("variant")
        if not isinstance(pair_id, str) or pair_id not in pairs or variant not in VARIANT_NAMES:
            raise EvaluationContractError("inference manifest pair or variant is not in protocol")
        if run.get("protocol_sha256") != protocol["protocol_sha256"]:
            raise EvaluationContractError("mixed protocol hashes")
        key = (pair_id, str(variant))
        if key in seen:
            raise EvaluationContractError("duplicated pair_id and variant result")
        seen.add(key)
        mode = pairs[pair_id]["mode"]
        validate_metric_mode(mode, metrics)
        for artifact in run.get("outputs", {}).values():
            if isinstance(artifact, dict) and "path" in artifact and "sha256" in artifact:
                verify_artifact(artifact["path"], artifact["sha256"])
        if mode == "reconstruction":
            branch = run.get("outputs", {}).get("branches_npz")
            if not isinstance(branch, dict):
                raise EvaluationContractError("reconstruction branches are unavailable")
            with np.load(branch["path"]) as arrays:
                clip = evaluate_reconstruction_arrays(
                    arrays["completed_lower_face"], arrays["target_rgb"], arrays["edit_union"], arrays["target_lip_support"],
                    clip_id=pair_id, identity=pairs[pair_id]["source_identity"],
                    perceptual=perceptual,
                    geometry_probe=geometry_probe,
                    target_points_px=arrays["target_points_px"],
                )
                heads = np.stack(
                    (arrays["direct_mouth_rgb"], arrays["reference_skin_rgb"], arrays["transition_rgb"]),
                    axis=1,
                )
                head_metrics = branch_head_metrics(heads, arrays["target_rgb"], arrays["ownership"])
            clips[str(variant)].append(clip)
            checks = run.get("checks", {})
            rows.append({
                "variant": str(variant), "pair_id": pair_id, **asdict(clip),
                "quality_surface": "completed_lower_face_pre_alpha",
                "branch_head_metrics": json.dumps([asdict(value) for value in head_metrics], sort_keys=True),
                "ownership_overlap_pixels": int(checks.get("ownership_overlap_pixels", -1)),
                "ownership_unassigned_pixels": int(checks.get("ownership_unassigned_pixels", -1)),
                "nose_max_abs": float(checks.get("nose_max_abs", -1)),
                "exterior_max_abs": float(checks.get("exterior_max_abs", -1)),
                "component_unavailable": json.dumps({
                    **({} if geometry_probe is not None else {"geometry_probe": "probe checkpoint was not requested"}),
                    "audio_authority": "authority scorer was not requested",
                    "reference_invariance": "counterfactual reference pass was not requested",
                }, sort_keys=True),
            })
        else:
            checks = run.get("checks", {})
            qa = run.get("cross_drive_qa")
            if not isinstance(qa, dict):
                raise EvaluationContractError("cross-drive causal/temporal QA is unavailable")
            unavailable = {
                "stable_syncnet": "offset curve is a labeled visual/geometry proxy unless Stable SyncNet is configured",
                "audio_causal_margin": str(qa.get("audio_causal_margin_unavailable", "counterfactual pass unavailable")),
                "reference_invariance": "counterfactual reference pass was not requested",
            }
            cross_row: dict[str, str | float | int | bool] = {
                "variant": str(variant), "pair_id": pair_id,
                "ownership_overlap_pixels": int(checks.get("ownership_overlap_pixels", -1)),
                "ownership_unassigned_pixels": int(checks.get("ownership_unassigned_pixels", -1)),
                "source_preserved_bit_exact": bool(checks.get("source_preserved_bit_exact", False)),
                "exterior_max_abs": float(checks.get("exterior_max_abs", -1)),
                "nose_max_abs": float(checks.get("nose_max_abs", -1)),
                "temporal_l1": float(run.get("temporal_l1", -1)),
                "geometry_causal_margin_proxy": float(qa.get("geometry_causal_margin_proxy", 0.0)),
                "audio_causal_margin": "unavailable",
                "landmark_motion_px_per_frame": float(qa.get("landmark_motion_px_per_frame", 0.0)),
                "generated_mouth_motion_l1": float(qa.get("generated_mouth_motion_l1", 0.0)),
                "stable_syncnet_offset_curve_proxy": json.dumps(qa.get("stable_syncnet_offset_curve_proxy", []), sort_keys=True),
                "sync_label": str(qa.get("sync_label", "visual_geometry_activity_proxy_not_phoneme_accuracy")),
                "component_unavailable": json.dumps(unavailable, sort_keys=True),
            }
            cross_rows[str(variant)].append(cross_row)
            rows.append(cross_row)
    variants: dict[str, dict] = {}
    for name in VARIANT_NAMES:
        configured = protocol["variants"][name]
        if configured["status"] == "unavailable":
            variants[name] = configured
        elif clips[name] or cross_rows[name]:
            variants[name] = {
                "status": "available",
                "reconstruction": aggregate_reconstruction(clips[name]) if clips[name] else None,
                "cross_drive": cross_rows[name] or None,
            }
        else:
            variants[name] = {"status": "unavailable", "reason": "no run manifest supplied", "artifact": None}
    report = {
        "protocol_sha256": protocol["protocol_sha256"],
        "metric_identity": {
            "surface": "completed_lower_face_pre_alpha",
            "ssim": "spatial_11x11_masked",
            "lpips_package": LPIPS_PACKAGE,
            "lpips_backbone": LPIPS_BACKBONE,
            "lpips_input_range": LPIPS_INPUT_RANGE,
            "lpips_exterior": "target_filled_fixed_lower_face_crop",
            "lpips_weights_sha256": lpips_weights_sha256,
            "geometry_probe_sha256": geometry_probe_sha256,
        },
        "variants": variants,
        "rows": rows,
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "evaluation_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (destination / "evaluation_rows.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=True, sort_keys=True) + "\n")
    fieldnames = sorted({key for row in rows for key in row})
    with (destination / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return report


__all__ = [
    "ClipMetric",
    "EvaluationContractError",
    "aggregate_reconstruction",
    "evaluate_protocol",
    "evaluate_reconstruction_arrays",
    "file_sha256",
    "validate_metric_mode",
    "verify_artifact",
]
