from __future__ import annotations
# noqa: SIZE_OK - inference owns one atomic renderer-to-media transaction.

import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal

import cv2
import numpy as np
import torch

from lower_face_generator.geometry import project_lower_face_to_image

from .contract_lnet_v1 import ARCHITECTURE_ID, V5_MASK_NAMES
from .cross_drive_qa_lnet_v1 import cross_drive_qa
from .checkpoint_lnet_v1 import (
    CHECKPOINT_SCHEMA,
    SafeCheckpointError,
    file_sha256,
    load_safe_checkpoint,
)
from .dataset_lnet_v1 import LowerFaceLNetV1Dataset, LNetV1Sample
from .lnet_v1 import LowerFaceLNetV1, LowerFaceLNetV1Config
from .losses_lnet_v1 import STAGE_TERMS
from .mask_contract_v5 import build_mask_contract_v5
from .generated_media_lnet_v1 import filled_metric_carrier, neutral_generated_rgb
from .trainer_lnet_v1 import CANDIDATE_GATE_SCHEMA, CandidateGateConfig, candidate_eligibility


Mode = Literal["reconstruction", "cross_drive"]
MODEL_KEYS: Final = (
    "source_rgb",
    "source_masked",
    "references_rgb",
    "references_skin_rgb",
    "target_points_px",
    "reference_points_px",
    "geometry81",
    *V5_MASK_NAMES,
    "audio_window",
)
BRANCH_KEYS: Final = (
    "direct_mouth_rgb",
    "reference_skin_rgb",
    "transition_rgb",
    "completed_lower_face",
    "final_output",
    "alpha",
    "ownership",
    "target_points_px",
    "spatial_raster",
)


class InferenceContractError(RuntimeError):
    pass


class CheckpointStageError(InferenceContractError):
    def __init__(self, checkpoint: Path, *, expected: str, observed: str) -> None:
        super().__init__(
            f"checkpoint stage is incompatible: checkpoint={checkpoint}; "
            f"expected={expected}; observed={observed}"
        )


@dataclass(frozen=True, slots=True)
class FrameMapping:
    source_frame: int
    driver_frame: int
    timestamp_seconds: float


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    model: LowerFaceLNetV1
    metadata: dict[str, str]
    checkpoint_sha256: str
    global_step: int
    status: str


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    checkpoint: Path
    expected_checkpoint_sha256: str
    checkpoint_manifest: Path
    checkpoint_index: Path
    manifest: Path
    index: Path
    split: str
    source_clip: str
    driver_clip: str
    mode: Mode
    output_dir: Path
    driver_start: int = 0
    driver_end: int | None = None
    fps: float | None = None
    batch_size: int = 4
    device: str = "cpu"
    amp: bool = False
    source_audio: Path | None = None
    driver_audio: Path | None = None
    review_5view: bool = True
    pair_id: str | None = None
    protocol_sha256: str | None = None
    variant: str = "B-L96"
    expected_stage: str | None = None


def _canonical_hash(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sha(value: str, field: str) -> str:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise InferenceContractError(f"checkpoint {field} is malformed")
    return value


def load_strict_checkpoint(
    checkpoint: str | Path,
    training_manifest: str | Path,
    training_index: str | Path,
    inference_index: str | Path,
    device: torch.device,
    *,
    expected_checkpoint_sha256: str | None = None,
    expected_stage: str | None = None,
) -> LoadedCheckpoint:
    path = Path(checkpoint)
    try:
        payload = load_safe_checkpoint(path, expected_sha256=expected_checkpoint_sha256)
    except SafeCheckpointError as error:
        raise InferenceContractError(str(error)) from error
    if not isinstance(payload, dict) or payload.get("schema_version") != CHECKPOINT_SCHEMA:
        raise InferenceContractError(
            "checkpoint schema is incompatible; rebuild or migrate the unsafe legacy LNet checkpoint"
        )
    metadata = payload.get("metadata")
    config = payload.get("model_config")
    state = payload.get("model")
    if not isinstance(metadata, dict) or not isinstance(config, dict) or not isinstance(state, dict):
        raise InferenceContractError("checkpoint state is incomplete")
    if metadata.get("architecture_id") != ARCHITECTURE_ID:
        raise InferenceContractError("checkpoint architecture is incompatible")
    stage_id = metadata.get("stage_id")
    allowed_stages = ", ".join(sorted(STAGE_TERMS))
    if not isinstance(stage_id, str):
        observed = "<missing>" if "stage_id" not in metadata else f"<{type(stage_id).__name__}>"
        raise CheckpointStageError(path, expected=f"one of {allowed_stages}", observed=observed)
    if stage_id not in STAGE_TERMS:
        raise CheckpointStageError(path, expected=f"one of {allowed_stages}", observed=repr(stage_id))
    if expected_stage is not None and stage_id != expected_stage:
        raise CheckpointStageError(path, expected=expected_stage, observed=repr(stage_id))
    expected_manifest = _sha(str(metadata.get("source_manifest_sha256", "")), "source manifest hash")
    expected_index = _sha(str(metadata.get("index_file_sha256", "")), "index file hash")
    if file_sha256(training_manifest) != expected_manifest:
        raise InferenceContractError("checkpoint source manifest hash is incompatible")
    if file_sha256(training_index) != expected_index:
        raise InferenceContractError("checkpoint training index file hash is incompatible")
    if file_sha256(inference_index) != expected_index:
        raise InferenceContractError("active inference index file SHA-256 does not match checkpoint")
    if _canonical_hash(config) != _sha(str(metadata.get("model_config_sha256", "")), "model config hash"):
        raise InferenceContractError("checkpoint model config hash is incompatible")
    try:
        model_config = LowerFaceLNetV1Config(**config)
        model = LowerFaceLNetV1(model_config)
        model.load_state_dict(state, strict=True)
    except (TypeError, ValueError, RuntimeError) as error:
        raise InferenceContractError("checkpoint model state is incompatible") from error
    global_step = int(payload.get("global_step", 0))
    candidate_gate = payload.get("candidate_gate")
    trained = False
    if isinstance(candidate_gate, dict):
        gate_config = candidate_gate.get("config")
        gate_metrics = candidate_gate.get("metrics")
        expected_config = asdict(CandidateGateConfig())
        if (
            candidate_gate.get("schema_version") == CANDIDATE_GATE_SCHEMA
            and candidate_gate.get("decision") is True
            and isinstance(gate_config, dict)
            and gate_config == expected_config
            and isinstance(gate_metrics, dict)
        ):
            try:
                eligible, _ = candidate_eligibility(gate_metrics, CandidateGateConfig(**gate_config))
                trained = eligible and _canonical_hash(gate_config) == _sha(
                    str(candidate_gate.get("config_sha256", "")), "candidate gate config hash"
                )
            except (InferenceContractError, TypeError, ValueError):
                trained = False
    status = "trained" if trained else "controlled_smoke_untrained"
    return LoadedCheckpoint(
        model=model.eval().to(device),
        metadata={str(key): str(value) for key, value in metadata.items()},
        checkpoint_sha256=expected_checkpoint_sha256 or "",
        global_step=global_step,
        status=status,
    )


def deterministic_frame_mapping(
    *,
    source_frames: int,
    driver_frames: int,
    driver_start: int,
    driver_end: int,
    source_fps: float,
    driver_fps: float,
) -> tuple[FrameMapping, ...]:
    if min(source_frames, driver_frames) < 1 or min(source_fps, driver_fps) <= 0:
        raise InferenceContractError("frame counts and FPS must be positive")
    if driver_start < 0 or driver_end <= driver_start or driver_end > driver_frames:
        raise InferenceContractError("driver frame range is outside the clip")
    return tuple(
        FrameMapping(
            source_frame=min(max(round((frame / driver_fps) * source_fps), 0), source_frames - 1),
            driver_frame=frame,
            timestamp_seconds=frame / driver_fps,
        )
        for frame in range(driver_start, driver_end)
    )


def ownership_checks(
    source: np.ndarray,
    final: np.ndarray,
    alpha: np.ndarray,
    ownership: np.ndarray,
    nose: np.ndarray,
) -> dict[str, int | float | bool]:
    partition = ownership.sum(axis=1, keepdims=True)
    edit = alpha > 0
    exterior = alpha == 0
    nose_rgb = np.broadcast_to(nose > 0, final.shape)
    exterior_rgb = np.broadcast_to(exterior, final.shape)
    return {
        "ownership_overlap_pixels": int(np.count_nonzero(partition > 1.000001)),
        "ownership_unassigned_pixels": int(np.count_nonzero(edit & (partition < 0.999999))),
        "nose_max_abs": float(np.max(np.abs(final - source)[nose_rgb], initial=0)),
        "exterior_max_abs": float(np.max(np.abs(final - source)[exterior_rgb], initial=0)),
        "source_preserved_bit_exact": bool(np.array_equal(final[exterior_rgb], source[exterior_rgb])),
    }


def build_ffmpeg_command(
    *,
    frame_pattern: Path,
    output: Path,
    fps: float,
    audio: Path | None,
    audio_start_seconds: float,
    frame_count: int,
) -> list[str]:
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:.9f}",
        "-start_number", "0", "-i", str(frame_pattern),
    ]
    if audio is not None:
        command.extend(["-ss", f"{audio_start_seconds:.9f}", "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0"])
    command.extend([
        "-t", f"{frame_count / fps:.9f}", "-c:v", "libx264", "-preset", "slow",
        "-crf", "18", "-pix_fmt", "yuv420p",
    ])
    if audio is not None:
        command.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    command.extend(["-movflags", "+faststart", str(output)])
    return command


def _run(command: list[str]) -> None:
    if shutil.which(command[0]) is None:
        raise InferenceContractError(f"required media binary is unavailable: {command[0]}")
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip()[-500:]
        raise InferenceContractError(f"media command failed: {detail}") from error


def _probe(path: Path) -> dict:
    if shutil.which("ffprobe") is None:
        raise InferenceContractError("required media binary is unavailable: ffprobe")
    command = [
        "ffprobe", "-v", "error", "-show_entries",
        "stream=index,codec_name,codec_type,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration,size", "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        value = json.loads(result.stdout)
    except (subprocess.CalledProcessError, json.JSONDecodeError) as error:
        raise InferenceContractError(f"ffprobe failed for {path}") from error
    return value


def _face_to_crop(contract: str | Path) -> np.ndarray:
    try:
        crop = json.loads(Path(contract).read_text(encoding="utf-8"))["crop"]
        sx = float(crop["output_width"]) / float(crop["width"])
        sy = float(crop["output_height"]) / float(crop["height"])
        return np.asarray([[sx, 0, -float(crop["x"]) * sx], [0, sy, -float(crop["y"]) * sy]], dtype=np.float32)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise InferenceContractError(f"malformed crop contract: {contract}") from error


def _neutral(row: dict) -> tuple[np.ndarray, np.ndarray]:
    geometry = np.load(row["lower_face_geometry"], mmap_mode="r")
    geometry81 = np.load(row["geometry81"], mmap_mode="r")
    count = max(5, min(len(geometry81), round(len(geometry81) * 0.1)))
    indices = np.argsort(np.asarray(geometry81[:, 80]))[:count]
    return (
        np.median(np.asarray(geometry[indices], dtype=np.float32), axis=0),
        np.median(np.asarray(geometry81[indices], dtype=np.float32), axis=0),
    )


def _cross_sample(
    dataset: LowerFaceLNetV1Dataset,
    source_sample: LNetV1Sample,
    driver_sample: LNetV1Sample,
    source_row: dict,
    driver_row: dict,
    source_neutral: tuple[np.ndarray, np.ndarray],
    driver_neutral: tuple[np.ndarray, np.ndarray],
) -> LNetV1Sample:
    source_frame = int(source_sample["frame_index"])
    driver_frame = int(driver_sample["frame_index"])
    source_geometry, source_geometry81 = source_neutral
    driver_geometry, driver_geometry81 = driver_neutral
    driver_geometry_all = np.load(driver_row["lower_face_geometry"], mmap_mode="r")
    driver_geometry81_all = np.load(driver_row["geometry81"], mmap_mode="r")
    source_projection = np.load(source_row["projection19"], mmap_mode="r")
    target_geometry = source_geometry + np.asarray(driver_geometry_all[driver_frame], dtype=np.float32) - driver_geometry
    projected = project_lower_face_to_image(target_geometry, np.asarray(source_projection[source_frame], dtype=np.float32))
    affine = _face_to_crop(source_row["contract"])
    target_points = projected @ affine[:, :2].T + affine[:, 2]
    source_points_tensor = source_sample["source_points_px"]
    if not isinstance(source_points_tensor, torch.Tensor):
        raise InferenceContractError("source points are malformed")
    source_points = source_points_tensor.numpy()
    source_edit = source_sample["edit_union_mask"]
    source_nose = source_sample["nose_exclusion_mask"]
    if not isinstance(source_edit, torch.Tensor) or not isinstance(source_nose, torch.Tensor):
        raise InferenceContractError("source masks are malformed")
    masks = build_mask_contract_v5(source_edit[0].numpy(), source_nose[0].numpy(), source_points, target_points)
    target_geometry81 = source_geometry81.copy()
    target_geometry81[:80] += np.asarray(driver_geometry81_all[driver_frame, :80], dtype=np.float32) - driver_geometry81[:80]
    target_geometry81[80] = float(driver_geometry81_all[driver_frame, 80])
    result = dict(source_sample)
    result.update({
        "source_masked": source_sample["source_rgb"] * (1 - torch.from_numpy(masks["edit_union"])[None]),
        "target_rgb": driver_sample["target_rgb"],
        "target_points_px": torch.from_numpy(target_points.astype(np.float32)),
        "geometry81": torch.from_numpy(target_geometry81.astype(np.float32)),
        "audio_window": driver_sample["audio_window"],
        "frame_timestamp_seconds": driver_sample["frame_timestamp_seconds"],
        "frame_index": driver_frame,
        "source_frame_index": source_frame,
        "tuple_type": "cross_drive",
        **{name: torch.from_numpy(masks[name.removesuffix("_mask")])[None] for name in V5_MASK_NAMES},
    })
    return result


def _rgb(value: np.ndarray) -> np.ndarray:
    image = np.clip(value.transpose(1, 2, 0), 0, 1)
    return cv2.cvtColor(np.uint8(image * 255 + 0.5), cv2.COLOR_RGB2BGR)


def _label(value: np.ndarray, text: str) -> np.ndarray:
    image = value.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 26), (8, 8, 8), -1)
    cv2.putText(image, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def _diagnostic(source: np.ndarray, alpha: np.ndarray, ownership: np.ndarray, points: np.ndarray) -> np.ndarray:
    image = _rgb(source)
    colors = ((0, 80, 255), (80, 255, 80), (255, 160, 40))
    for mask, color in zip(ownership, colors):
        overlay = np.zeros_like(image)
        overlay[:] = color
        selected = mask > 0.5
        image[selected] = cv2.addWeighted(image, 0.55, overlay, 0.45, 0)[selected]
    for x, y in points:
        cv2.circle(image, (round(float(x)), round(float(y))), 1, (255, 255, 255), -1, cv2.LINE_AA)
    contour = cv2.findContours(np.uint8(alpha[0] > 0), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(image, contour, -1, (0, 255, 255), 1)
    return image


def _resolve_audio(row: dict, explicit: Path | None) -> Path:
    if explicit is not None:
        path = explicit
    else:
        identity, clip = str(row["identity"]), str(row["clip_id"])
        candidates = (
            Path(r"C:\LipSyncAnim_HDTF_Cache\raw\audio") / f"{identity}_16khz" / f"{clip}.wav",
            Path(r"D:\LipSyncAnim_HDTF\raw\audio") / f"{identity}_16khz" / f"{clip}.wav",
        )
        path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    if not path.is_file():
        raise InferenceContractError(f"audio is unavailable: {path}")
    return path.resolve()


def _artifact(path: Path, probe: bool = False) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise InferenceContractError(f"output artifact is empty: {path}")
    value = {"path": str(path.resolve()), "sha256": file_sha256(path), "bytes": path.stat().st_size}
    if probe:
        value["ffprobe"] = _probe(path)
    return value


def run_inference(request: InferenceRequest) -> dict:
    if request.output_dir.exists() and any(request.output_dir.iterdir()):
        raise InferenceContractError(f"output path collision: {request.output_dir}")
    if request.batch_size < 1:
        raise InferenceContractError("batch size must be positive")
    if request.device == "cuda" and not torch.cuda.is_available():
        raise InferenceContractError("CUDA was requested but is unavailable")
    device = torch.device(request.device)
    loaded = load_strict_checkpoint(
        request.checkpoint,
        request.checkpoint_manifest,
        request.checkpoint_index,
        request.index,
        device,
        expected_checkpoint_sha256=request.expected_checkpoint_sha256,
        expected_stage=request.expected_stage,
    )
    dataset = LowerFaceLNetV1Dataset(request.manifest, request.index, request.split)
    lookup = {str(row["clip_id"]): row for row in dataset.rows}
    if request.source_clip not in lookup or request.driver_clip not in lookup:
        raise InferenceContractError("source or driver clip is absent from the active split")
    source_row, driver_row = lookup[request.source_clip], lookup[request.driver_clip]
    match request.mode:
        case "reconstruction":
            if request.source_clip != request.driver_clip:
                raise InferenceContractError("reconstruction requires aligned source and driver clips")
        case "cross_drive":
            if source_row["identity"] == driver_row["identity"]:
                raise InferenceContractError("cross-drive source and driver identities must differ")
        case _:
            raise InferenceContractError("inference mode is malformed")
    driver_end = request.driver_end or int(driver_row["frame_count"])
    mapping = deterministic_frame_mapping(
        source_frames=int(source_row["frame_count"]), driver_frames=int(driver_row["frame_count"]),
        driver_start=request.driver_start, driver_end=driver_end,
        source_fps=float(source_row["fps"]), driver_fps=float(driver_row["fps"]),
    )
    output_fps = request.fps or float(driver_row["fps"])
    if not math.isfinite(output_fps) or output_fps <= 0:
        raise InferenceContractError("output FPS must be finite and positive")
    request.output_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, list[np.ndarray]] = {key: [] for key in (*BRANCH_KEYS, "source_rgb", "target_rgb", "edit_union", "target_lip_support", "nose_exclusion")}
    source_neutral = _neutral(source_row) if request.mode == "cross_drive" else None
    driver_neutral = _neutral(driver_row) if request.mode == "cross_drive" else None
    batch: list[LNetV1Sample] = []
    pending: list[tuple[LNetV1Sample, LNetV1Sample]] = []
    for offset, item in enumerate(mapping):
        source_sample = dataset.frame_sample(request.source_clip, source_frame=item.source_frame, driver_frame=item.source_frame)
        driver_sample = dataset.frame_sample(request.driver_clip, source_frame=item.driver_frame, driver_frame=item.driver_frame)
        if request.mode == "cross_drive":
            assert source_neutral is not None and driver_neutral is not None
            sample = _cross_sample(dataset, source_sample, driver_sample, source_row, driver_row, source_neutral, driver_neutral)
        else:
            sample = driver_sample
        batch.append(sample)
        pending.append((source_sample, driver_sample))
        if len(batch) < request.batch_size and offset + 1 < len(mapping):
            continue
        model_batch = {
            key: torch.stack([entry[key] for entry in batch]).to(device)
            for key in MODEL_KEYS
            if all(isinstance(entry[key], torch.Tensor) for entry in batch)
        }
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=request.amp and device.type == "cuda"):
            prediction = loaded.model(**model_batch)
        for index, sample in enumerate(batch):
            for key in BRANCH_KEYS:
                arrays[key].append(prediction[key][index].detach().float().cpu().numpy())
            for key, sample_key in (
                ("source_rgb", "source_rgb"), ("target_rgb", "target_rgb"),
                ("edit_union", "edit_union_mask"), ("target_lip_support", "target_lip_support_mask"),
                ("nose_exclusion", "nose_exclusion_mask"),
            ):
                value = sample[sample_key]
                assert isinstance(value, torch.Tensor)
                arrays[key].append(value.numpy())
        print(f"inference {min(offset + 1, len(mapping))}/{len(mapping)}", flush=True)
        batch.clear()
        pending.clear()
    stacked = {key: np.stack(value).astype(np.float32) for key, value in arrays.items()}
    checks = ownership_checks(stacked["source_rgb"], stacked["final_output"], stacked["alpha"], stacked["ownership"], stacked["nose_exclusion"])
    if checks["ownership_overlap_pixels"] or checks["ownership_unassigned_pixels"] or not checks["source_preserved_bit_exact"]:
        raise InferenceContractError("ownership or exact source preservation check failed")
    npz_path = request.output_dir / "branches_compressed.npz"
    np.savez_compressed(npz_path, **stacked)
    frame_names = (
        "generated_pre_alpha_neutral",
        "target_filled_metric_carrier",
        "source_filled_sync_carrier",
        "ownership_heads",
        "composite",
        "diagnostic",
        "review",
    )
    frame_roots = {name: request.output_dir / "frames" / name for name in frame_names}
    for root in frame_roots.values():
        root.mkdir(parents=True, exist_ok=True)
    for index in range(len(mapping)):
        completed = stacked["completed_lower_face"][index]
        edit = stacked["edit_union"][index]
        lower = _rgb(neutral_generated_rgb(completed, edit))
        metric_carrier = _rgb(filled_metric_carrier(completed, stacked["target_rgb"][index], edit))
        sync_carrier = _rgb(filled_metric_carrier(completed, stacked["source_rgb"][index], edit))
        composite = _rgb(stacked["final_output"][index])
        diagnostic = _diagnostic(stacked["source_rgb"][index], stacked["alpha"][index], stacked["ownership"][index], stacked["target_points_px"][index])
        driver = _rgb(stacked["target_rgb"][index])
        source = _rgb(stacked["source_rgb"][index])
        ownership_panels = np.concatenate([
            _label(_rgb(neutral_generated_rgb(stacked[name][index], stacked["ownership"][index, branch : branch + 1])), name)
            for branch, name in enumerate(("direct_mouth_rgb", "reference_skin_rgb", "transition_rgb"))
        ], axis=1)
        review = np.concatenate([
            _label(driver, "driver"), _label(source, "source"), _label(lower, "generated pre-alpha / neutral"),
            _label(composite, "composite"), _label(diagnostic, "geometry/masks"),
        ], axis=1)
        rendered = (
            ("generated_pre_alpha_neutral", lower),
            ("target_filled_metric_carrier", _label(metric_carrier, "TARGET-FILLED METRIC CARRIER")),
            ("source_filled_sync_carrier", _label(sync_carrier, "SOURCE-FILLED SYNC CARRIER")),
            ("ownership_heads", ownership_panels),
            ("composite", composite),
            ("diagnostic", diagnostic),
            ("review", review),
        )
        for name, image in rendered:
            if not cv2.imwrite(str(frame_roots[name] / f"{index:06d}.png"), image):
                raise InferenceContractError(f"could not write {name} frame {index}")
    audio_row = driver_row if request.mode == "cross_drive" else source_row
    audio_explicit = request.driver_audio if request.mode == "cross_drive" else request.source_audio
    audio = _resolve_audio(audio_row, audio_explicit)
    outputs: dict[str, dict] = {"branches_npz": _artifact(npz_path)}
    middle = len(mapping) // 2
    head_sheet = request.output_dir / "ownership_supported_head_panels.png"
    shutil.copyfile(frame_roots["ownership_heads"] / f"{middle:06d}.png", head_sheet)
    error = np.abs(stacked["completed_lower_face"][middle] - stacked["target_rgb"][middle]).mean(0)
    error_image = cv2.applyColorMap(np.uint8(np.clip(error, 0, 1) * 255), cv2.COLORMAP_INFERNO)
    merge_sheet = np.concatenate([
        _label(_rgb(stacked["completed_lower_face"][middle]), "raw completed"),
        _label(_rgb(stacked["final_output"][middle]), "merge"),
        _label(error_image, "absolute error"),
        _label(_diagnostic(stacked["source_rgb"][middle], stacked["alpha"][middle], stacked["ownership"][middle], stacked["target_points_px"][middle]), "landmarks"),
    ], axis=1)
    merge_path = request.output_dir / "merge_error_landmark_sheet.png"
    if not cv2.imwrite(str(merge_path), merge_sheet):
        raise InferenceContractError("could not write merge/error/landmark sheet")
    outputs["ownership_supported_head_panels"] = _artifact(head_sheet)
    outputs["merge_error_landmark_sheet"] = _artifact(merge_path)
    media_names = frame_names if request.review_5view else frame_names[:-1]
    audio_start = request.driver_start / float(driver_row["fps"])
    for name in media_names:
        video = request.output_dir / f"{name}_{loaded.status}_h264.mp4"
        _run(build_ffmpeg_command(
            frame_pattern=frame_roots[name] / "%06d.png", output=video, fps=output_fps,
            audio=audio, audio_start_seconds=audio_start, frame_count=len(mapping),
        ))
        outputs[f"{name}_h264"] = _artifact(video, probe=True)
    audio_clip = request.output_dir / f"{request.mode}_synchronized_audio.wav"
    _run([
        "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{audio_start:.9f}", "-i", str(audio),
        "-t", f"{len(mapping) / output_fps:.9f}", "-c:a", "pcm_s16le", str(audio_clip),
    ])
    outputs["synchronized_audio"] = _artifact(audio_clip)
    temporal_l1 = float(np.abs(np.diff(stacked["final_output"], axis=0)).mean()) if len(mapping) > 1 else 0.0
    cross_drive_metrics = (
        cross_drive_qa(stacked["completed_lower_face"], stacked["target_points_px"], stacked["target_lip_support"])
        if request.mode == "cross_drive"
        else None
    )
    manifest = {
        "schema_version": "lower_face_lnet_v1_inference_v1",
        "quality_claim": "pipeline mechanics only" if loaded.status == "controlled_smoke_untrained" else "trained checkpoint inference",
        "checkpoint_status": loaded.status,
        "checkpoint": {"path": str(request.checkpoint.resolve()), "sha256": loaded.checkpoint_sha256, "global_step": loaded.global_step, "metadata": loaded.metadata},
        "training_provenance": {"source_manifest_sha256": file_sha256(request.checkpoint_manifest), "index_file_sha256": file_sha256(request.checkpoint_index)},
        "inference_inputs": {"manifest": str(request.manifest.resolve()), "source_manifest_sha256": file_sha256(request.manifest), "index": str(request.index.resolve()), "index_file_sha256": file_sha256(request.index)},
        "mode": request.mode, "pair_id": request.pair_id or f"{request.mode}-{request.source_clip}-by-{request.driver_clip}",
        "variant": request.variant, "protocol_sha256": request.protocol_sha256,
        "source": {"identity": source_row["identity"], "clip_id": request.source_clip},
        "driver": {"identity": driver_row["identity"], "clip_id": request.driver_clip},
        "frame_mapping": [{"source_frame": item.source_frame, "driver_frame": item.driver_frame, "timestamp_seconds": item.timestamp_seconds} for item in mapping],
        "fps": output_fps, "frame_count": len(mapping), "duration_seconds": len(mapping) / output_fps,
        "audio": {"role": "driver" if request.mode == "cross_drive" else "source", "path": str(audio), "sha256": file_sha256(audio), "start_seconds": audio_start},
        "media_contract": {
            "primary_surface": "completed_lower_face_pre_alpha",
            "generated_context": "neutral_gray_0.5_outside_edit_union",
            "metric_carrier": "target_filled_outside_edit_union",
            "sync_carrier": "source_filled_outside_edit_union",
            "sharpness_role": "diagnostic_only_never_checkpoint_gate",
        },
        "checks": checks,
        "temporal_l1": temporal_l1,
        "cross_drive_qa": cross_drive_metrics,
        "outputs": outputs,
    }
    manifest_path = request.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest["manifest_sha256"] = file_sha256(manifest_path)
    return manifest


__all__ = [
    "FrameMapping", "InferenceContractError", "InferenceRequest", "LoadedCheckpoint",
    "build_ffmpeg_command", "deterministic_frame_mapping", "load_strict_checkpoint",
    "ownership_checks", "run_inference",
]
