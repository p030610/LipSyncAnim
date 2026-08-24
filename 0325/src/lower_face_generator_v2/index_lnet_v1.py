from __future__ import annotations
# noqa: SIZE_OK - strict versioned sidecar construction and boundary validation stay co-located.

import hashlib
import json
import math
from pathlib import Path
from typing import Final, Literal

import numpy as np

from .contract_lnet_v1 import AUDIO_DIM, REFERENCE_COUNT
from .mask_cache_v5 import MASK_CACHE_V5_VERSION, load_mask_chunk_v5
from .syncnet_mel_lnet_v1 import (
    DEFAULT_HDTF_AUDIO_ROOTS,
    DEFAULT_VOXCELEB2_AUDIO_ROOT,
    SYNCNET_HOP_LENGTH,
    SYNCNET_MEL_RATE,
    SYNCNET_OFFSETS,
    SYNCNET_SAMPLE_RATE,
    SYNCNET_WINDOW_LENGTH,
    SyncNetMelError,
    build_syncnet_mel_cache,
    file_sha256,
    load_syncnet_mel_cache,
)


LNET_V1_INDEX_VERSION: Final = "lower_face_lnet_v1_index_v2"
V5_DATASET_VERSION: Final = "lower_face_completion_dataset_v2"
V5_STAGE_VERSION: Final = "lower_face_mask_cache_v5_2"
TupleType = Literal[
    "reconstruction",
    "cross_articulation",
    "reference_counterfactual",
    "source_counterfactual",
    "sequence16",
]
TUPLE_TYPES: Final[tuple[TupleType, ...]] = (
    "reconstruction",
    "cross_articulation",
    "reference_counterfactual",
    "source_counterfactual",
    "sequence16",
)
IndexRecord = dict[str, str | int | float | list[int] | list[str] | dict[str, bool] | None]
IndexPayload = dict[str, str | int | float | list[IndexRecord]]


class LNetV1IndexError(ValueError):
    pass


def _manifest_rows(path: Path) -> list[dict]:
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    except (OSError, json.JSONDecodeError) as error:
        raise LNetV1IndexError(f"Malformed V5 manifest {path}: {error}") from error
    if not rows:
        raise LNetV1IndexError(f"Malformed V5 manifest {path}: no rows")
    return rows


def _require_path(row: dict, name: str) -> Path:
    value = row.get(name)
    if not isinstance(value, str) or not value:
        raise LNetV1IndexError(f"Missing required V5 path {name!r} for {row.get('clip_id')!r}")
    path = Path(value)
    if not path.exists():
        label = "Wav2Vec" if name == "audio_features" else "V5"
        raise LNetV1IndexError(f"Missing {label} cache path for {row.get('clip_id')!r}: {path}")
    return path


def load_wav2vec_cache(path: str | Path, clip_id: str) -> np.ndarray:
    resolved = Path(path)
    try:
        audio = np.load(resolved, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise LNetV1IndexError(f"Malformed Wav2Vec cache for {clip_id!r}: {error}") from error
    if audio.ndim != 2 or audio.shape[0] < 1 or audio.shape[1] != AUDIO_DIM:
        raise LNetV1IndexError(f"Malformed Wav2Vec shape for {clip_id!r}: {audio.shape}")
    if not np.issubdtype(audio.dtype, np.floating):
        raise LNetV1IndexError(f"Wav2Vec cache for {clip_id!r} must be floating point")
    for start in range(0, len(audio), 4096):
        if not np.isfinite(audio[start : start + 4096]).all():
            raise LNetV1IndexError(f"Wav2Vec cache for {clip_id!r} must be finite floating point")
    return audio


def _validate_row(row: dict, feature_stride_seconds: float) -> None:
    clip_id = row.get("clip_id")
    if row.get("version") != V5_DATASET_VERSION or row.get("version_v5") != V5_STAGE_VERSION:
        raise LNetV1IndexError(f"Stale V5 cache version for {clip_id!r}")
    if row.get("mask_cache_format_v5") != MASK_CACHE_V5_VERSION:
        raise LNetV1IndexError(f"Stale V5 mask cache version for {clip_id!r}")
    if row.get("source_pairing_v5") != "same_frame_reconstruction":
        raise LNetV1IndexError(f"Malformed V5 source pairing for {clip_id!r}")
    fps = row.get("fps")
    if not isinstance(fps, (float, int)) or not math.isfinite(float(fps)) or float(fps) <= 0:
        raise LNetV1IndexError(f"Missing explicit finite FPS for {clip_id!r}")
    declared_stride = row.get("wav2vec_feature_stride_seconds")
    if declared_stride is not None and not math.isclose(
        float(declared_stride), feature_stride_seconds, rel_tol=0, abs_tol=1e-12
    ):
        raise LNetV1IndexError(f"Wav2Vec feature stride mismatch for {clip_id!r}")
    audio_path = _require_path(row, "audio_features")
    load_wav2vec_cache(audio_path, str(clip_id))
    _require_path(row, "root")
    _require_path(row, "lower_face_points")
    _require_path(row, "geometry81")
    mask_root = _require_path(row, "mask_cache_v5")
    try:
        load_mask_chunk_v5(mask_root / "chunk_000000.npz")
    except (OSError, KeyError, ValueError) as error:
        raise LNetV1IndexError(f"Stale or malformed V5 mask cache for {clip_id!r}: {error}") from error


def _validate_identity_splits(rows: list[dict]) -> None:
    identity_splits: dict[str, set[str]] = {}
    for row in rows:
        identity = str(row.get("identity", ""))
        split = str(row.get("split", ""))
        if not identity or split not in {"train", "val", "test"}:
            raise LNetV1IndexError(f"Malformed identity/split for {row.get('clip_id')!r}")
        identity_splits.setdefault(identity, set()).add(split)
    leaked = {identity: sorted(splits) for identity, splits in identity_splits.items() if len(splits) > 1}
    if leaked:
        raise LNetV1IndexError(f"V5 identity leakage across splits: {leaked}")


def _reference_frames(
    frame_count: int,
    forbidden_frames: tuple[int, ...],
    radius: int,
    rng: np.random.Generator,
) -> list[int]:
    candidates = [
        frame
        for frame in range(frame_count)
        if all(abs(frame - forbidden) > radius for forbidden in forbidden_frames)
    ]
    if len(candidates) < REFERENCE_COUNT:
        raise LNetV1IndexError(
            "Clip cannot supply exactly five temporally valid references without duplication"
        )
    return sorted(int(value) for value in rng.choice(candidates, REFERENCE_COUNT, replace=False))


def _record(
    row: dict,
    tuple_type: TupleType,
    source_frame: int,
    driver_frame: int,
    references: list[int],
    sequence_frames: list[int] | None = None,
) -> IndexRecord:
    aligned = tuple_type in {"reconstruction", "sequence16"}
    return {
        "tuple_type": tuple_type,
        "split": str(row["split"]),
        "identity": str(row["identity"]),
        "clip_id": str(row["clip_id"]),
        "source_frame": source_frame,
        "driver_frame": driver_frame,
        "frame_timestamp_seconds": driver_frame / float(row["fps"]),
        "reference_frames": references,
        "sequence_frames": sequence_frames,
        "supervision": {
            "aligned_target_rgb": aligned,
            "geometry": True,
            "audio": True,
            "counterfactual": tuple_type in {"reference_counterfactual", "source_counterfactual"},
            "temporal": tuple_type == "sequence16",
        },
    }


def _records_for_row(row: dict, radius: int, rng: np.random.Generator) -> list[dict]:
    frame_count = int(row.get("frame_count", 0))
    if frame_count < 16:
        raise LNetV1IndexError(
            f"Clip {row.get('clip_id')!r} is too short for sequence16 and five temporally valid references"
        )
    center = int(rng.integers(0, frame_count))
    alternatives = [frame for frame in range(frame_count) if frame != center]
    other = int(rng.choice(alternatives))
    sequence_start = 0 if int(rng.integers(0, 2)) == 0 else frame_count - 16
    sequence = list(range(sequence_start, sequence_start + 16))
    specs: list[tuple[TupleType, int, int, tuple[int, ...], list[int] | None]] = [
        ("reconstruction", center, center, (center,), None),
        ("cross_articulation", center, other, (center, other), None),
        ("reference_counterfactual", center, center, (center,), None),
        ("source_counterfactual", other, center, (center, other), None),
        ("sequence16", sequence_start, sequence_start, tuple(sequence), sequence),
    ]
    return [
        _record(row, mode, source, driver, _reference_frames(frame_count, forbidden, radius, rng), seq)
        for mode, source, driver, forbidden, seq in specs
    ]


def _counterfactual_metadata(
    row: dict,
    alternate: dict | None,
    radius: int,
    rng: np.random.Generator,
) -> IndexRecord:
    if alternate is None:
        return {
            "counterfactual_identity": None,
            "counterfactual_clip_id": None,
            "counterfactual_anchor_frame": None,
            "counterfactual_reference_frames": None,
            "counterfactual_reference_paths": None,
            "counterfactual_reference_sha256": None,
            "counterfactual_mask_paths": None,
            "counterfactual_mask_sha256": None,
            "counterfactual_points_path": None,
            "counterfactual_points_sha256": None,
            "counterfactual_provenance_sha256": None,
        }
    frame_count = int(alternate["frame_count"])
    anchor = int(rng.integers(0, frame_count))
    frames = _reference_frames(frame_count, (anchor,), radius, rng)
    image_paths = [
        Path(alternate["root"]) / "crops" / f"{alternate['clip_id']}_f{frame:06d}.jpg"
        for frame in frames
    ]
    chunk_frames = int(alternate["mask_cache_chunk_frames_v5"])
    mask_paths = [
        Path(alternate["mask_cache_v5"]) / f"chunk_{frame // chunk_frames:06d}.npz"
        for frame in frames
    ]
    points_path = Path(alternate["lower_face_points"])
    for path in (*image_paths, *mask_paths, points_path):
        if not path.is_file():
            raise LNetV1IndexError(f"Missing counterfactual reference path for {row['clip_id']!r}: {path}")
    metadata = {
        "counterfactual_identity": str(alternate["identity"]),
        "counterfactual_clip_id": str(alternate["clip_id"]),
        "counterfactual_anchor_frame": anchor,
        "counterfactual_reference_frames": frames,
        "counterfactual_reference_paths": [str(path.resolve()) for path in image_paths],
        "counterfactual_reference_sha256": [file_sha256(path) for path in image_paths],
        "counterfactual_mask_paths": [str(path.resolve()) for path in mask_paths],
        "counterfactual_mask_sha256": [file_sha256(path) for path in mask_paths],
        "counterfactual_points_path": str(points_path.resolve()),
        "counterfactual_points_sha256": file_sha256(points_path),
    }
    canonical = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    metadata["counterfactual_provenance_sha256"] = hashlib.sha256(canonical).hexdigest()
    return metadata


def _syncnet_metadata(row: dict, record: dict, mel_path: Path, audio_path: Path) -> IndexRecord:
    if record["tuple_type"] != "sequence16":
        return {
            "syncnet_mel_path": None,
            "syncnet_mel_sha256": None,
            "syncnet_mel_shape": None,
            "syncnet_audio_path": None,
            "syncnet_audio_sha256": None,
            "syncnet_sample_rate": None,
            "syncnet_hop_length": None,
            "syncnet_window_length": None,
            "syncnet_offset_frames": None,
            "syncnet_mel_start": None,
        }
    mel = load_syncnet_mel_cache(mel_path, file_sha256(mel_path))
    domain = str(row["domain"]).lower()
    if domain not in SYNCNET_OFFSETS:
        raise LNetV1IndexError(f"Unsupported SyncNet alignment domain {domain!r}")
    offset = SYNCNET_OFFSETS[domain]
    start_frame = int(record["sequence_frames"][0]) + offset
    return {
        "syncnet_mel_path": str(mel_path),
        "syncnet_mel_sha256": file_sha256(mel_path),
        "syncnet_mel_shape": [int(value) for value in mel.shape],
        "syncnet_audio_path": str(audio_path),
        "syncnet_audio_sha256": file_sha256(audio_path),
        "syncnet_sample_rate": SYNCNET_SAMPLE_RATE,
        "syncnet_hop_length": SYNCNET_HOP_LENGTH,
        "syncnet_window_length": SYNCNET_WINDOW_LENGTH,
        "syncnet_offset_frames": offset,
        "syncnet_mel_start": int(SYNCNET_MEL_RATE * start_frame / float(row["fps"])),
    }
def build_lnet_v1_index(
    manifest: str | Path,
    output: str | Path,
    *,
    feature_stride_seconds: float,
    reference_temporal_radius: int = 8,
    seed: int = 523,
    syncnet_mel_cache_dir: str | Path | None = None,
    hdtf_audio_roots: tuple[str | Path, ...] = DEFAULT_HDTF_AUDIO_ROOTS,
    voxceleb2_audio_root: str | Path = DEFAULT_VOXCELEB2_AUDIO_ROOT,
) -> IndexPayload:
    manifest_path = Path(manifest).resolve()
    output_path = Path(output)
    if not math.isfinite(feature_stride_seconds) or feature_stride_seconds <= 0:
        raise LNetV1IndexError("Wav2Vec feature stride must be finite and positive")
    if reference_temporal_radius < 0:
        raise LNetV1IndexError("Reference temporal radius must be non-negative")
    rows = _manifest_rows(manifest_path)
    _validate_identity_splits(rows)
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    mel_cache_dir = Path(syncnet_mel_cache_dir) if syncnet_mel_cache_dir is not None else output_path.parent / "syncnet_mel"
    for row in rows:
        _validate_row(row, feature_stride_seconds)
        candidates = [
            candidate for candidate in rows
            if candidate["split"] == row["split"] and candidate["identity"] != row["identity"]
        ]
        alternate = candidates[int(rng.integers(0, len(candidates)))] if candidates else None
        try:
            mel_path, audio_path = build_syncnet_mel_cache(
                row,
                mel_cache_dir,
                hdtf_audio_roots=tuple(Path(root) for root in hdtf_audio_roots),
                voxceleb2_audio_root=Path(voxceleb2_audio_root),
            )
        except SyncNetMelError as error:
            raise LNetV1IndexError(str(error)) from error
        for record in _records_for_row(row, reference_temporal_radius, rng):
            counterfactual = _counterfactual_metadata(row, alternate, reference_temporal_radius, rng)
            record.update(counterfactual)
            record["supervision"]["counterfactual"] = alternate is not None
            record.update(_syncnet_metadata(row, record, mel_path, audio_path))
            records.append(record)
    payload = {
        "version": LNET_V1_INDEX_VERSION,
        "manifest_path": str(manifest_path),
        "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "feature_stride_seconds": float(feature_stride_seconds),
        "reference_temporal_radius": int(reference_temporal_radius),
        "seed": int(seed),
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _valid_sha256(value: str | int | float | list | dict | None) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _validate_counterfactual_record(record: dict, record_path: str, radius: int) -> None:
    fields = (
        "counterfactual_identity",
        "counterfactual_clip_id",
        "counterfactual_anchor_frame",
        "counterfactual_reference_frames",
        "counterfactual_reference_paths",
        "counterfactual_reference_sha256",
        "counterfactual_mask_paths",
        "counterfactual_mask_sha256",
        "counterfactual_points_path",
        "counterfactual_points_sha256",
        "counterfactual_provenance_sha256",
    )
    valid = bool(record["supervision"]["counterfactual"])
    if not valid:
        if any(record[field] is not None for field in fields):
            raise LNetV1IndexError(f"Malformed L-Net index {record_path}.counterfactual_identity: invalid row has metadata")
        return
    identity = record["counterfactual_identity"]
    if not isinstance(identity, str) or not identity or identity == record["identity"]:
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.counterfactual_identity")
    if not isinstance(record["counterfactual_clip_id"], str) or not record["counterfactual_clip_id"]:
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.counterfactual_clip_id")
    anchor = record["counterfactual_anchor_frame"]
    frames = record["counterfactual_reference_frames"]
    if isinstance(anchor, bool) or not isinstance(anchor, int) or anchor < 0:
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.counterfactual_anchor_frame")
    if not isinstance(frames, list) or len(frames) != REFERENCE_COUNT or len(set(frames)) != REFERENCE_COUNT:
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.counterfactual_reference_frames")
    if any(isinstance(frame, bool) or not isinstance(frame, int) or frame < 0 or abs(frame - anchor) <= radius for frame in frames):
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.counterfactual_reference_frames")
    for path_field, hash_field in (
        ("counterfactual_reference_paths", "counterfactual_reference_sha256"),
        ("counterfactual_mask_paths", "counterfactual_mask_sha256"),
    ):
        paths, hashes = record[path_field], record[hash_field]
        if not isinstance(paths, list) or len(paths) != REFERENCE_COUNT or any(not isinstance(path, str) or not path for path in paths):
            raise LNetV1IndexError(f"Malformed L-Net index {record_path}.{path_field}")
        if not isinstance(hashes, list) or len(hashes) != REFERENCE_COUNT or any(not _valid_sha256(value) for value in hashes):
            raise LNetV1IndexError(f"Malformed L-Net index {record_path}.{hash_field}")
        for path, expected in zip(paths, hashes, strict=True):
            if not Path(path).is_file() or file_sha256(path) != expected:
                raise LNetV1IndexError(f"Stale L-Net index {record_path}.{hash_field}")
    points_path = record["counterfactual_points_path"]
    if not isinstance(points_path, str) or not points_path or not _valid_sha256(record["counterfactual_points_sha256"]):
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.counterfactual_points_path")
    if not Path(points_path).is_file() or file_sha256(points_path) != record["counterfactual_points_sha256"]:
        raise LNetV1IndexError(f"Stale L-Net index {record_path}.counterfactual_points_sha256")
    metadata = {field: record[field] for field in fields if field != "counterfactual_provenance_sha256"}
    observed = hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if not _valid_sha256(record["counterfactual_provenance_sha256"]) or observed != record["counterfactual_provenance_sha256"]:
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.counterfactual_provenance_sha256")


def _validate_syncnet_record(record: dict, row: dict, record_path: str) -> None:
    fields = (
        "syncnet_mel_path",
        "syncnet_mel_sha256",
        "syncnet_mel_shape",
        "syncnet_audio_path",
        "syncnet_audio_sha256",
        "syncnet_sample_rate",
        "syncnet_hop_length",
        "syncnet_window_length",
        "syncnet_offset_frames",
        "syncnet_mel_start",
    )
    if record["tuple_type"] != "sequence16":
        if any(record[field] is not None for field in fields):
            raise LNetV1IndexError(f"Malformed L-Net index {record_path}.syncnet_mel_path")
        return
    mel_path = record["syncnet_mel_path"]
    mel_hash = record["syncnet_mel_sha256"]
    if not isinstance(mel_path, str) or not mel_path or not _valid_sha256(mel_hash):
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.syncnet_mel_path")
    if not Path(mel_path).is_file() or file_sha256(mel_path) != mel_hash:
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.syncnet_mel_sha256")
    shape = record["syncnet_mel_shape"]
    if not isinstance(shape, list) or len(shape) != 2 or shape[0] != 80 or not isinstance(shape[1], int) or shape[1] < 1:
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.syncnet_mel_shape")
    audio_path, audio_hash = record["syncnet_audio_path"], record["syncnet_audio_sha256"]
    if not isinstance(audio_path, str) or not audio_path or not _valid_sha256(audio_hash):
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.syncnet_audio_path")
    if not Path(audio_path).is_file() or file_sha256(audio_path) != audio_hash:
        raise LNetV1IndexError(f"Stale L-Net index {record_path}.syncnet_audio_sha256")
    domain = str(row["domain"]).lower()
    expected_offset = SYNCNET_OFFSETS.get(domain)
    expected_start = int(SYNCNET_MEL_RATE * (record["sequence_frames"][0] + expected_offset) / float(row["fps"])) if expected_offset is not None else None
    expected = (SYNCNET_SAMPLE_RATE, SYNCNET_HOP_LENGTH, SYNCNET_WINDOW_LENGTH, expected_offset, expected_start)
    observed = tuple(record[field] for field in (
        "syncnet_sample_rate", "syncnet_hop_length", "syncnet_window_length", "syncnet_offset_frames", "syncnet_mel_start"
    ))
    if observed != expected:
        field = "syncnet_mel_start" if record["syncnet_mel_start"] != expected_start else "syncnet_sample_rate"
        raise LNetV1IndexError(f"Malformed L-Net index {record_path}.{field}")


def load_lnet_v1_index(
    manifest: str | Path,
    index: str | Path,
    *,
    expected_feature_stride_seconds: float | None = None,
) -> IndexPayload:
    manifest_path = Path(manifest).resolve()
    index_path = Path(index)
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise LNetV1IndexError(f"Malformed L-Net index {index_path}: {error}") from error
    try:
        if not isinstance(payload, dict):
            raise LNetV1IndexError("Malformed L-Net index: top-level payload must be a mapping")
        required_payload_fields = {
            "version",
            "manifest_path",
            "source_manifest_sha256",
            "feature_stride_seconds",
            "reference_temporal_radius",
            "seed",
            "records",
        }
        missing_payload_fields = required_payload_fields - set(payload)
        unexpected_payload_fields = set(payload) - required_payload_fields
        if missing_payload_fields or unexpected_payload_fields:
            raise LNetV1IndexError(
                "Malformed L-Net index top-level schema: "
                f"missing={sorted(missing_payload_fields)}, unexpected={sorted(unexpected_payload_fields)}"
            )
        version = payload["version"]
        if not isinstance(version, str) or version != LNET_V1_INDEX_VERSION:
            raise LNetV1IndexError(
                f"Unsupported L-Net index version {version!r}; rebuild with build_lower_face_lnet_v1_index.py"
            )
        manifest_value = payload["manifest_path"]
        if not isinstance(manifest_value, str) or not manifest_value:
            raise LNetV1IndexError("Malformed L-Net index manifest_path")
        manifest_hash = payload["source_manifest_sha256"]
        if not isinstance(manifest_hash, str) or len(manifest_hash) != 64 or any(
            character not in "0123456789abcdef" for character in manifest_hash
        ):
            raise LNetV1IndexError("Malformed L-Net index source_manifest_sha256")
        stride = payload["feature_stride_seconds"]
        if (
            isinstance(stride, bool)
            or not isinstance(stride, (float, int))
            or not math.isfinite(float(stride))
            or float(stride) <= 0
        ):
            raise LNetV1IndexError("Malformed L-Net index feature_stride_seconds")
        radius = payload["reference_temporal_radius"]
        if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
            raise LNetV1IndexError("Malformed L-Net index reference_temporal_radius")
        seed = payload["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise LNetV1IndexError("Malformed L-Net index seed")
        records = payload["records"]
        if not isinstance(records, list) or not records:
            raise LNetV1IndexError("Malformed L-Net index records")

        observed_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if manifest_hash != observed_hash:
            raise LNetV1IndexError("L-Net index manifest hash does not match the V5 manifest")
        if expected_feature_stride_seconds is not None and not math.isclose(
            float(stride), expected_feature_stride_seconds, rel_tol=0, abs_tol=1e-12
        ):
            raise LNetV1IndexError(
                f"L-Net index feature stride {stride} does not match expected feature stride "
                f"{expected_feature_stride_seconds}"
            )

        required_record_fields = {
            "tuple_type",
            "split",
            "identity",
            "clip_id",
            "source_frame",
            "driver_frame",
            "frame_timestamp_seconds",
            "reference_frames",
            "sequence_frames",
            "supervision",
            "counterfactual_identity", "counterfactual_clip_id", "counterfactual_anchor_frame",
            "counterfactual_reference_frames", "counterfactual_reference_paths",
            "counterfactual_reference_sha256", "counterfactual_mask_paths", "counterfactual_mask_sha256",
            "counterfactual_points_path", "counterfactual_points_sha256", "counterfactual_provenance_sha256",
            "syncnet_mel_path", "syncnet_mel_sha256", "syncnet_mel_shape", "syncnet_audio_path",
            "syncnet_audio_sha256", "syncnet_sample_rate", "syncnet_hop_length", "syncnet_window_length",
            "syncnet_offset_frames", "syncnet_mel_start",
        }
        expected_supervision = {
            "aligned_target_rgb",
            "geometry",
            "audio",
            "counterfactual",
            "temporal",
        }
        manifest_lookup = {str(row["clip_id"]): row for row in _manifest_rows(manifest_path)}
        for record_index, record in enumerate(records):
            record_path = f"records[{record_index}]"
            if not isinstance(record, dict):
                raise LNetV1IndexError(f"Malformed L-Net index {record_path}: expected mapping")
            missing_record_fields = required_record_fields - set(record)
            unexpected_record_fields = set(record) - required_record_fields
            if missing_record_fields:
                field = sorted(missing_record_fields)[0]
                raise LNetV1IndexError(f"Malformed L-Net index {record_path}.{field}: missing required field")
            if unexpected_record_fields:
                raise LNetV1IndexError(
                    f"Malformed L-Net index {record_path} schema: unexpected={sorted(unexpected_record_fields)}"
                )
            tuple_type = record["tuple_type"]
            if not isinstance(tuple_type, str) or tuple_type not in TUPLE_TYPES:
                raise LNetV1IndexError(f"Malformed L-Net index {record_path}.tuple_type")
            split = record["split"]
            if not isinstance(split, str) or split not in {"train", "val", "test"}:
                raise LNetV1IndexError(f"Malformed L-Net index {record_path}.split")
            for field in ("identity", "clip_id"):
                if not isinstance(record[field], str) or not record[field]:
                    raise LNetV1IndexError(f"Malformed L-Net index {record_path}.{field}")
            for field in ("source_frame", "driver_frame"):
                value = record[field]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise LNetV1IndexError(f"Malformed L-Net index {record_path}.{field}")
            timestamp = record["frame_timestamp_seconds"]
            if (
                isinstance(timestamp, bool)
                or not isinstance(timestamp, (float, int))
                or not math.isfinite(float(timestamp))
                or float(timestamp) < 0
            ):
                raise LNetV1IndexError(f"Malformed L-Net index {record_path}.frame_timestamp_seconds")
            references = record["reference_frames"]
            if not isinstance(references, list) or len(references) != REFERENCE_COUNT:
                raise LNetV1IndexError(f"Malformed L-Net index {record_path}.reference_frames")
            for reference_index, reference in enumerate(references):
                if isinstance(reference, bool) or not isinstance(reference, int) or reference < 0:
                    raise LNetV1IndexError(
                        f"Malformed L-Net index {record_path}.reference_frames[{reference_index}]"
                    )
            if len(set(references)) != REFERENCE_COUNT:
                raise LNetV1IndexError(f"Malformed L-Net index {record_path}.reference_frames: duplicates")
            sequence = record["sequence_frames"]
            if tuple_type == "sequence16":
                if not isinstance(sequence, list) or len(sequence) != 16:
                    raise LNetV1IndexError(f"Malformed L-Net index {record_path}.sequence_frames")
                for sequence_index, frame in enumerate(sequence):
                    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
                        raise LNetV1IndexError(
                            f"Malformed L-Net index {record_path}.sequence_frames[{sequence_index}]"
                        )
                if sequence != list(range(sequence[0], sequence[0] + 16)):
                    raise LNetV1IndexError(f"Malformed L-Net index {record_path}.sequence_frames: not contiguous")
                if record["source_frame"] != sequence[0] or record["driver_frame"] != sequence[0]:
                    raise LNetV1IndexError(f"Malformed L-Net index {record_path}: sequence16 frame boundary")
                forbidden = sequence
            elif sequence is not None:
                raise LNetV1IndexError(f"Malformed L-Net index {record_path}.sequence_frames")
            else:
                forbidden = [record["source_frame"], record["driver_frame"]]
            if any(abs(reference - frame) <= radius for reference in references for frame in forbidden):
                raise LNetV1IndexError(f"L-Net index contains temporal reference leakage at {record_path}")
            supervision = record["supervision"]
            if not isinstance(supervision, dict) or set(supervision) != expected_supervision:
                raise LNetV1IndexError(f"Malformed L-Net index {record_path}.supervision")
            for name in expected_supervision:
                if not isinstance(supervision[name], bool):
                    raise LNetV1IndexError(f"Malformed L-Net index {record_path}.supervision.{name}")
            expected_flags = {
                "aligned_target_rgb": tuple_type in {"reconstruction", "sequence16"},
                "geometry": True,
                "audio": True,
                "counterfactual": bool(record["counterfactual_identity"]),
                "temporal": tuple_type == "sequence16",
            }
            if supervision != expected_flags:
                raise LNetV1IndexError(f"Malformed L-Net index {record_path}.supervision: tuple contract")
            _validate_counterfactual_record(record, record_path, int(radius))
            row = manifest_lookup.get(str(record["clip_id"]))
            if row is None or row["split"] != split or row["identity"] != record["identity"]:
                raise LNetV1IndexError(f"Malformed L-Net index {record_path}.clip_id")
            _validate_syncnet_record(record, row, record_path)
    except LNetV1IndexError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise LNetV1IndexError(f"Malformed L-Net index {index_path}: {error}") from error
    return payload


__all__ = [
    "LNET_V1_INDEX_VERSION",
    "LNetV1IndexError",
    "TUPLE_TYPES",
    "TupleType",
    "build_lnet_v1_index",
    "load_lnet_v1_index",
    "load_wav2vec_cache",
]
