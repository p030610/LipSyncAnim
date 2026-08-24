from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from .audio_authority_checkpoint_v3 import load_qualified_authority_checkpoint_v3
from .audio_authority_model_v3 import ARCHITECTURE_ID_V3
from .audio_authority_report_v3 import (
    AuthorityReportV3Error,
    JsonValue,
    read_json_v3,
    write_json_v3,
)
from .checkpoint_lnet_v1 import file_sha256

BUNDLE_SCHEMA_V3: Final = "lower_face_audio_authority_bundle_v3_staged"
CHECKPOINT_NAME_V3: Final = "lower_face_audio_authority_scorer_v3.pth"
MEMBER_NAMES_V3: Final = (
    CHECKPOINT_NAME_V3,
    f"{CHECKPOINT_NAME_V3}.json",
    "qualification.json",
    "seed-1701.json",
    "seed-2701.json",
    "runtime-profile.json",
)
MODEL_SEED_ORDER_V3: Final = (1701, 2701)


@dataclass(frozen=True, slots=True)
class AuthorityBundleV3Error(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class AuthorityBundleManifestV3:
    published_model_seed: int
    model_seeds: tuple[int, int]
    checkpoint_sha256: str
    artifacts: Mapping[str, str]


def _sidecar(stage: Path) -> dict[str, JsonValue]:
    raw = read_json_v3(stage / f"{CHECKPOINT_NAME_V3}.json")
    if not isinstance(raw, dict):
        raise AuthorityBundleV3Error(reason="authority-v3 sidecar is malformed")
    return raw


def _string(raw: Mapping[str, JsonValue], name: str) -> str:
    value = raw.get(name)
    if not isinstance(value, str):
        raise AuthorityBundleV3Error(reason=f"authority-v3 sidecar field is malformed: {name}")
    return value


def _payload(stage: Path) -> Mapping[str, JsonValue]:
    sidecar = _sidecar(stage)
    artifacts: dict[str, JsonValue] = {
        name: file_sha256(stage / name) for name in MEMBER_NAMES_V3
    }
    return {
        "schema_version": BUNDLE_SCHEMA_V3,
        "architecture_id": ARCHITECTURE_ID_V3,
        "qualified": True,
        "controlled_test_component": False,
        "cohort_seed": 523,
        "model_seeds": list(MODEL_SEED_ORDER_V3),
        "published_model_seed": 1701,
        "test_count": 0,
        "checkpoint_sha256": artifacts[CHECKPOINT_NAME_V3],
        "runtime_profile_sha256": _string(sidecar, "runtime_profile_sha256"),
        "h9_source_sha256": _string(sidecar, "h9_source_sha256"),
        "h9_json_sha256": _string(sidecar, "h9_json_sha256"),
        "artifacts": artifacts,
    }


def write_staged_bundle_manifest_v3(stage_dir: str | Path) -> Path:
    stage = Path(stage_dir)
    if {path.name for path in stage.iterdir()} != set(MEMBER_NAMES_V3):
        raise AuthorityBundleV3Error(reason="authority-v3 staged members are incomplete")
    payload = _payload(stage)
    checkpoint = stage / CHECKPOINT_NAME_V3
    _ = load_qualified_authority_checkpoint_v3(
        checkpoint, expected_sha256=file_sha256(checkpoint)
    )
    manifest = stage / "bundle.json"
    write_json_v3(manifest, payload)
    return manifest


def validate_staged_bundle_v3(stage_dir: str | Path) -> AuthorityBundleManifestV3:
    stage = Path(stage_dir)
    if not stage.is_dir() or {path.name for path in stage.iterdir()} != {
        *MEMBER_NAMES_V3, "bundle.json",
    }:
        raise AuthorityBundleV3Error(reason="authority-v3 staged bundle is partial or contaminated")
    try:
        raw = read_json_v3(stage / "bundle.json")
        expected = _payload(stage)
        canonical = (json.dumps(dict(expected), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        if (stage / "bundle.json").read_bytes() != canonical:
            raise AuthorityBundleV3Error(reason="authority-v3 bundle manifest bytes are noncanonical")
        if not isinstance(raw, dict) or set(raw) != set(expected) or raw != expected:
            raise AuthorityBundleV3Error(reason="authority-v3 bundle manifest binding is stale")
        checkpoint_sha = _string(raw, "checkpoint_sha256")
        _ = load_qualified_authority_checkpoint_v3(
            stage / CHECKPOINT_NAME_V3, expected_sha256=checkpoint_sha
        )
    except (OSError, RuntimeError, AuthorityReportV3Error) as error:
        if isinstance(error, AuthorityBundleV3Error):
            raise
        raise AuthorityBundleV3Error(reason=str(error)) from error
    raw_artifacts = raw.get("artifacts")
    if not isinstance(raw_artifacts, dict) or any(
        not isinstance(digest, str) for digest in raw_artifacts.values()
    ):
        raise AuthorityBundleV3Error(reason="authority-v3 artifact hashes are malformed")
    artifacts = {name: digest for name, digest in raw_artifacts.items() if isinstance(digest, str)}
    return AuthorityBundleManifestV3(
        published_model_seed=1701,
        model_seeds=MODEL_SEED_ORDER_V3,
        checkpoint_sha256=checkpoint_sha,
        artifacts=artifacts,
    )


__all__ = [
    "AuthorityBundleManifestV3", "AuthorityBundleV3Error",
    "validate_staged_bundle_v3", "write_staged_bundle_manifest_v3",
]
