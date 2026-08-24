from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, TypedDict


PROTOCOL_SCHEMA: Final = "lower_face_lnet_v1_protocol_v2_index_bound"
VARIANT_NAMES: Final = ("A-current", "A-matched", "B-L96", "C-GT", "C-PRED")
Mode = Literal["reconstruction", "cross_drive"]


class ProtocolContractError(ValueError):
    pass


class PairInput(TypedDict):
    pair_id: str
    mode: Mode
    source_identity: str
    source_clip: str
    driver_identity: str
    driver_clip: str


class VariantRecord(TypedDict):
    status: Literal["available", "unavailable"]
    artifact: str | None
    reason: str | None
    meaning: str


class ProtocolPayload(TypedDict):
    schema_version: str
    protocol_sha256: str
    source_manifest_sha256: str
    index_file_sha256: str
    pairs: list[PairInput]
    variants: dict[str, VariantRecord]


_MEANINGS: Final = {
    "A-current": "Legacy/current baseline, only when its own artifact is supplied.",
    "A-matched": "Same architecture under aligned reconstruction conditions.",
    "B-L96": "Lower-face L-Net v1 protocol label; L96 is a protocol name, not an implied checkpoint.",
    "C-GT": "L-Net v1 driven by ground-truth projected geometry.",
    "C-PRED": "L-Net v1 driven by explicitly supplied predicted geometry.",
}


def _canonical_hash(payload: Mapping[str, str | list[PairInput] | dict[str, VariantRecord]]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _identifier(value: str, field: str) -> str:
    cleaned = value.strip()
    if not cleaned or cleaned in {".", ".."} or any(token in cleaned for token in ("/", "\\", "\x00")):
        raise ProtocolContractError(f"malformed {field}")
    return cleaned


def _sha256(value: str, field: str) -> str:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ProtocolContractError(f"malformed {field} SHA-256")
    return value


def _parse_pair(value: Mapping[str, str]) -> PairInput:
    required = {
        "pair_id",
        "mode",
        "source_identity",
        "source_clip",
        "driver_identity",
        "driver_clip",
    }
    if set(value) != required:
        raise ProtocolContractError("malformed protocol pair fields")
    mode_value = value["mode"]
    match mode_value:
        case "reconstruction":
            mode: Mode = "reconstruction"
        case "cross_drive":
            mode = "cross_drive"
        case _:
            raise ProtocolContractError("malformed protocol pair mode")
    pair: PairInput = {
        "pair_id": _identifier(value["pair_id"], "pair_id"),
        "mode": mode,
        "source_identity": _identifier(value["source_identity"], "source_identity"),
        "source_clip": _identifier(value["source_clip"], "source_clip"),
        "driver_identity": _identifier(value["driver_identity"], "driver_identity"),
        "driver_clip": _identifier(value["driver_clip"], "driver_clip"),
    }
    aligned = pair["source_identity"] == pair["driver_identity"] and pair["source_clip"] == pair["driver_clip"]
    if mode == "reconstruction" and not aligned:
        raise ProtocolContractError("reconstruction pair must align source and driver")
    if mode == "cross_drive" and pair["source_identity"] == pair["driver_identity"]:
        raise ProtocolContractError("cross-drive pair leaks source identity into driver")
    return pair


def build_protocol(
    output: str | Path,
    *,
    pairs: Sequence[Mapping[str, str]],
    variants: Mapping[str, str | Path | None],
    source_manifest_sha256: str,
    index_file_sha256: str,
) -> ProtocolPayload:
    parsed_pairs = [_parse_pair(pair) for pair in pairs]
    pair_ids = [pair["pair_id"] for pair in parsed_pairs]
    if len(pair_ids) != len(set(pair_ids)):
        raise ProtocolContractError("duplicate protocol pair_id")
    unknown = set(variants) - set(VARIANT_NAMES)
    if unknown:
        raise ProtocolContractError(f"unknown protocol variants: {sorted(unknown)}")
    parsed_variants: dict[str, VariantRecord] = {}
    for name in VARIANT_NAMES:
        artifact = variants.get(name)
        available = artifact is not None
        parsed_variants[name] = {
            "status": "available" if available else "unavailable",
            "artifact": str(Path(artifact).resolve()) if available else None,
            "reason": None if available else "checkpoint or input artifact was not supplied",
            "meaning": _MEANINGS[name],
        }
    unsigned = {
        "schema_version": PROTOCOL_SCHEMA,
        "source_manifest_sha256": _sha256(source_manifest_sha256, "source manifest"),
        "index_file_sha256": _sha256(index_file_sha256, "index file"),
        "pairs": parsed_pairs,
        "variants": parsed_variants,
    }
    payload: ProtocolPayload = {
        **unsigned,
        "protocol_sha256": _canonical_hash(unsigned),
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def load_protocol(path: str | Path) -> ProtocolPayload:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProtocolContractError(f"malformed protocol: {path}") from error
    if not isinstance(raw, dict) or raw.get("schema_version") != PROTOCOL_SCHEMA:
        raise ProtocolContractError("malformed protocol schema")
    if set(raw) != {
        "schema_version",
        "protocol_sha256",
        "source_manifest_sha256",
        "index_file_sha256",
        "pairs",
        "variants",
    }:
        raise ProtocolContractError("malformed protocol fields")
    pairs_raw = raw["pairs"]
    variants_raw = raw["variants"]
    if not isinstance(pairs_raw, list) or not isinstance(variants_raw, dict):
        raise ProtocolContractError("malformed protocol records")
    raw_unsigned = {
        "schema_version": PROTOCOL_SCHEMA,
        "source_manifest_sha256": _sha256(raw["source_manifest_sha256"], "source manifest"),
        "index_file_sha256": _sha256(raw["index_file_sha256"], "index file"),
        "pairs": pairs_raw,
        "variants": variants_raw,
    }
    if raw["protocol_sha256"] != _canonical_hash(raw_unsigned):
        raise ProtocolContractError("protocol hash mismatch")
    pairs = [_parse_pair(pair) for pair in pairs_raw if isinstance(pair, dict)]
    if len(pairs) != len(pairs_raw) or len({pair["pair_id"] for pair in pairs}) != len(pairs):
        raise ProtocolContractError("duplicate or malformed protocol pairs")
    if set(variants_raw) != set(VARIANT_NAMES):
        raise ProtocolContractError("malformed protocol variants")
    variants: dict[str, VariantRecord] = {}
    for name in VARIANT_NAMES:
        value = variants_raw[name]
        if not isinstance(value, dict) or set(value) != {"status", "artifact", "reason", "meaning"}:
            raise ProtocolContractError("malformed protocol variant record")
        status = value["status"]
        match status:
            case "available":
                if not isinstance(value["artifact"], str) or value["reason"] is not None:
                    raise ProtocolContractError("malformed available protocol variant")
            case "unavailable":
                if value["artifact"] is not None or not isinstance(value["reason"], str):
                    raise ProtocolContractError("malformed unavailable protocol variant")
            case _:
                raise ProtocolContractError("malformed protocol variant status")
        variants[name] = value
    unsigned = {
        "schema_version": PROTOCOL_SCHEMA,
        "source_manifest_sha256": raw_unsigned["source_manifest_sha256"],
        "index_file_sha256": raw_unsigned["index_file_sha256"],
        "pairs": pairs,
        "variants": variants,
    }
    return {**unsigned, "protocol_sha256": _canonical_hash(unsigned)}


__all__ = [
    "PROTOCOL_SCHEMA",
    "VARIANT_NAMES",
    "PairInput",
    "ProtocolContractError",
    "ProtocolPayload",
    "build_protocol",
    "load_protocol",
]
