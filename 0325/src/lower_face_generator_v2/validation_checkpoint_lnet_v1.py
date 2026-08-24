from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path

from .checkpoint_lnet_v1 import SafeCheckpointError, load_safe_checkpoint


class ValidationCheckpointError(RuntimeError):
    pass


def atomic_checkpoint_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source, temporary)
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def validate_validation_checkpoint(
    path: Path,
    *,
    checkpoint_sha256: str,
    metadata_identity: Mapping[str, str],
    sidecar_identity: Mapping[str, str | int],
) -> None:
    try:
        payload = load_safe_checkpoint(path, expected_sha256=checkpoint_sha256)
        sidecar = json.loads(
            path.with_name(path.name + ".json").read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
        )
    except (
        SafeCheckpointError,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValidationCheckpointError,
    ) as error:
        raise ValidationCheckpointError("active checkpoint binding is malformed") from error
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict) or any(
        metadata.get(name) != expected for name, expected in metadata_identity.items()
    ):
        raise ValidationCheckpointError("active checkpoint metadata does not match the run")
    if not isinstance(sidecar, dict) or any(
        sidecar.get(name) != expected for name, expected in sidecar_identity.items()
    ):
        raise ValidationCheckpointError("active checkpoint sidecar does not match the run")


def _unique_object(pairs: list[tuple[str, str | int]]) -> dict[str, str | int]:
    result: dict[str, str | int] = {}
    for name, value in pairs:
        if name in result:
            raise ValidationCheckpointError(f"duplicate checkpoint sidecar field: {name}")
        result[name] = value
    return result


__all__ = [
    "ValidationCheckpointError", "atomic_checkpoint_copy", "validate_validation_checkpoint",
]
