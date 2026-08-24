from __future__ import annotations

import hashlib
import json
import os
import pickle
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import torch


CHECKPOINT_SCHEMA: Final = "lower_face_lnet_v1_checkpoint_v2_safe"
SHA256_LENGTH: Final = 64


class SafeCheckpointError(RuntimeError):
    pass


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(value: str | None, field: str) -> str:
    if value is None or len(value) != SHA256_LENGTH:
        raise SafeCheckpointError(f"{field} expected SHA-256 is required")
    if any(character not in "0123456789abcdef" for character in value):
        raise SafeCheckpointError(f"{field} expected SHA-256 must be 64 lowercase hex characters")
    return value


def _require_safe_value(value: object, field: str) -> None:
    if value is None or type(value) in {str, int, float, bool, bytes}:
        return
    if isinstance(value, torch.Tensor):
        return
    if type(value) in {list, tuple}:
        for index, item in enumerate(value):
            _require_safe_value(item, f"{field}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if type(key) not in {str, int}:
                raise SafeCheckpointError(f"checkpoint contains unsupported key at {field}")
            _require_safe_value(item, f"{field}.{key}")
        return
    raise SafeCheckpointError(
        f"checkpoint contains unsupported value at {field}; rebuild with the safe LNet v1 schema"
    )


def load_safe_checkpoint(
    path: str | Path, *, expected_sha256: str | None
) -> dict[str, object]:
    checkpoint = Path(path)
    trusted = require_sha256(expected_sha256, "checkpoint")
    try:
        observed = file_sha256(checkpoint)
    except OSError as error:
        raise SafeCheckpointError(f"checkpoint is unreadable: {checkpoint}") from error
    if observed != trusted:
        raise SafeCheckpointError(
            f"checkpoint SHA-256 mismatch: expected={trusted}; observed={observed}"
        )
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
        raise SafeCheckpointError(
            "checkpoint safe load failed; unsafe or legacy LNet checkpoints must be rebuilt or migrated"
        ) from error
    if type(payload) is not dict:
        raise SafeCheckpointError("checkpoint safe payload must be a plain mapping")
    _require_safe_value(payload, "payload")
    return payload


def _atomic_write_json(path: Path, payload: Mapping[str, str | int]) -> None:
    encoded = json.dumps(dict(payload), indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_safe_checkpoint(
    path: str | Path,
    payload: Mapping[str, object],
    *,
    architecture_id: str,
    stage_id: str,
    source_manifest_sha256: str,
    index_file_sha256: str,
    model_config_sha256: str,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    safe_payload = dict(payload)
    _require_safe_value(safe_payload, "payload")
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(safe_payload, temporary)
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    sidecar = {
        "architecture_id": architecture_id,
        "bytes": destination.stat().st_size,
        "checkpoint_sha256": file_sha256(destination),
        "index_file_sha256": require_sha256(index_file_sha256, "index file"),
        "model_config_sha256": require_sha256(model_config_sha256, "model config"),
        "schema_version": CHECKPOINT_SCHEMA,
        "source_manifest_sha256": require_sha256(source_manifest_sha256, "source manifest"),
        "stage_id": stage_id,
    }
    _atomic_write_json(destination.with_name(f"{destination.name}.json"), sidecar)
    return destination


__all__ = [
    "CHECKPOINT_SCHEMA",
    "SafeCheckpointError",
    "file_sha256",
    "load_safe_checkpoint",
    "require_sha256",
    "save_safe_checkpoint",
]
