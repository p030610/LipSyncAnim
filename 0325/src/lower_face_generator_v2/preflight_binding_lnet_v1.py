from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Final

from .preflight_models_lnet_v1 import PreflightBinding, PreflightConfig


_BOUND_SOURCES: Final = (
    "audio_capability_lnet_v1.py",
    "catalog_models_lnet_v1.py",
    "catalog_lnet_v1.py",
    "mask_cache_v5.py",
    "mel_cache_lnet_v1.py",
    "preflight_binding_lnet_v1.py",
    "preflight_io_lnet_v1.py",
    "preflight_lnet_v1.py",
    "preflight_models_lnet_v1.py",
    "preflight_validate_lnet_v1.py",
    "sync_dataset_v4j.py",
    "syncnet_mel_lnet_v1.py",
)
_EXTERNAL_BOUND_SOURCES: Final = ("pose_aware_roi_generator/dataset.py",)


def _canonical_sha256(payload: dict[str, str | int | bool | None | dict[str, int]]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _implementation_sha256() -> str:
    package_dir = Path(__file__).resolve().parent
    source_root = package_dir.parent
    paths = tuple((name, package_dir / name) for name in _BOUND_SOURCES) + tuple(
        (name, source_root / name) for name in _EXTERNAL_BOUND_SOURCES
    )
    digest = hashlib.sha256()
    for name, path in paths:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _dependency_sha256() -> str:
    dependencies = {
        name: version(name)
        for name in ("numpy", "pydantic", "pillow")
    }
    return _canonical_sha256(dependencies)


def current_preflight_binding(config: PreflightConfig) -> PreflightBinding:
    mel_cache_path = None
    if config.prepare_mels:
        mel_cache_path = str(
            (config.mel_cache_dir or config.output_dir / "syncnet_mels").resolve()
        )
    expected = config.expected.as_model().model_dump(mode="json")
    configuration = {
        "expected": expected,
        "prepare_mels": config.prepare_mels,
        "mel_cache_path": mel_cache_path,
        "minimum_free_bytes": config.minimum_free_bytes,
    }
    return PreflightBinding(
        configuration_sha256=_canonical_sha256(configuration),
        implementation_sha256=_implementation_sha256(),
        dependency_sha256=_dependency_sha256(),
        manifest_path=config.manifest.resolve(),
        catalog_path=config.catalog.resolve(),
    )


__all__ = ["current_preflight_binding"]
