from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Final, Literal, TypedDict

import torch

from .audio_authority_mapping_v2 import (
    AUDIO_WINDOW_TOKENS,
    AuthorityDataV2Error,
    WindowMappingV2,
    half_up_audio_token_to_video_frame,
    mapping_contract_sha256,
)
from .catalog_lnet_v1 import ClipCatalog, ClipCatalogRow, Domain


AuthoritySplitV2 = Literal["train", "val"]
AUTHORITY_DATA_VERSION_V2: Final = "lower_face_audio_authority_data_v2"
TEMPORAL_OFFSETS_V2: Final = (15, -15, 25, -25, 40, -40)


@dataclass(frozen=True, slots=True)
class AuthorityPairSpecV2:
    sample_id: str
    split: AuthoritySplitV2
    domain: Domain
    identity: str
    clip_id: str
    matched: WindowMappingV2
    temporal: WindowMappingV2
    temporal_offset: int
    cross_identity: str
    cross_clip_id: str
    cross: WindowMappingV2
    order_token_indices: tuple[int, ...]
    order_audio_sha256: str
    geometry_swap_clip_id: str
    geometry_swap_frame_index: int
    geometry_swap_sha256: str
    cohort_seed: int
    catalog_sha256: str
    preflight_binding_sha256: str
    mapping_contract_sha256: str


@dataclass(frozen=True, slots=True)
class AuthorityCohortV2:
    version: str
    cohort_seed: int
    train_specs: tuple[AuthorityPairSpecV2, ...]
    val_specs: tuple[AuthorityPairSpecV2, ...]
    test_count: int
    catalog_sha256: str
    preflight_binding_sha256: str
    mapping_contract_sha256: str
    sample_ids_sha256: str
    cohort_sha256: str

    @property
    def specs(self) -> tuple[AuthorityPairSpecV2, ...]:
        return self.train_specs + self.val_specs


@dataclass(frozen=True, slots=True)
class AuthorityCohortBuildV2:
    train_pairs_per_domain: int
    val_pairs_per_domain: int
    cohort_seed: int


class AuthorityTensorSampleV2(TypedDict):
    matched_audio: torch.Tensor
    matched_geometry_sequence: torch.Tensor
    center_geometry81: torch.Tensor
    temporal_audio: torch.Tensor
    temporal_geometry_sequence: torch.Tensor
    cross_audio: torch.Tensor
    cross_geometry_sequence: torch.Tensor
    order_audio: torch.Tensor
    geometry_swap_sequence: torch.Tensor
    domain: str
    sample_id: str


def preflight_binding_sha256(catalog: ClipCatalog) -> str:
    payload = {
        "catalog_sha256": catalog.catalog_sha256,
        "audio_capability_version": catalog.audio_capability_version,
        "audio_capability_formula": catalog.audio_capability_formula,
        "audio_capability_implementation_sha256": catalog.audio_capability_implementation_sha256,
        "audio_capability_dependency_sha256": catalog.audio_capability_dependency_sha256,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def sample_identity_sha256(spec: AuthorityPairSpecV2) -> str:
    payload = asdict(spec)
    payload.pop("sample_id")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_authority_cohort_v2(
    cohort: AuthorityCohortV2, *, catalog: ClipCatalog
) -> None:
    expected_catalog = catalog.catalog_sha256
    expected_preflight = preflight_binding_sha256(catalog)
    expected_mapping = mapping_contract_sha256()
    if cohort.cohort_seed < 0 or cohort.test_count != 0:
        raise AuthorityDataV2Error(reason="cohort seed or test count is invalid")
    if any(spec.split != "train" for spec in cohort.train_specs) or any(
        spec.split != "val" for spec in cohort.val_specs
    ):
        raise AuthorityDataV2Error(reason="cohort split membership is invalid")
    if any(spec.cohort_seed != cohort.cohort_seed for spec in cohort.specs):
        raise AuthorityDataV2Error(reason="cohort seed binding is stale")
    for spec in cohort.specs:
        validate_authority_pair_spec_v2(spec, catalog=catalog)
    sample_ids_sha = hashlib.sha256(
        "\n".join(spec.sample_id for spec in cohort.specs).encode()
    ).hexdigest()
    body = {
        "version": AUTHORITY_DATA_VERSION_V2,
        "cohort_seed": cohort.cohort_seed,
        "catalog_sha256": expected_catalog,
        "preflight_binding_sha256": expected_preflight,
        "mapping_contract_sha256": expected_mapping,
        "sample_ids_sha256": sample_ids_sha,
        "train_count": len(cohort.train_specs),
        "val_count": len(cohort.val_specs),
        "test_count": 0,
    }
    expected_cohort_sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    supplied = (
        cohort.version, cohort.catalog_sha256, cohort.preflight_binding_sha256,
        cohort.mapping_contract_sha256, cohort.sample_ids_sha256, cohort.cohort_sha256,
    )
    expected = (
        AUTHORITY_DATA_VERSION_V2, expected_catalog, expected_preflight,
        expected_mapping, sample_ids_sha, expected_cohort_sha,
    )
    if supplied != expected:
        raise AuthorityDataV2Error(reason="cohort identity binding is stale")


def catalog_row_map(catalog: ClipCatalog) -> Mapping[str, ClipCatalogRow]:
    return {row.clip_id: row for row in catalog.clips}


def _validate_window(mapping: WindowMappingV2, row: ClipCatalogRow, catalog: ClipCatalog) -> None:
    if mapping.clip_id != row.clip_id or mapping.padded:
        raise AuthorityDataV2Error(reason="window provenance or padding is invalid")
    if len(mapping.token_indices) != AUDIO_WINDOW_TOKENS or len(mapping.mapped_video_indices) != AUDIO_WINDOW_TOKENS:
        raise AuthorityDataV2Error(reason="window must preserve exactly 17 token and mapped indices")
    expected_tokens = tuple(range(mapping.token_indices[0], mapping.token_indices[0] + AUDIO_WINDOW_TOKENS))
    if mapping.token_indices != expected_tokens or mapping.token_indices[0] < 0:
        raise AuthorityDataV2Error(reason="audio tokens must be contiguous, ordered, and unpadded")
    expected_mapped = tuple(
        half_up_audio_token_to_video_frame(
            index, fps=row.fps, feature_stride_seconds=catalog.feature_stride_seconds
        )
        for index in mapping.token_indices
    )
    if mapping.mapped_video_indices != expected_mapped:
        raise AuthorityDataV2Error(reason="mapped video indices violate half-up mapping or preserve no repeats")
    if any(index < row.valid_frames.start or index >= row.valid_frames.stop for index in expected_mapped):
        raise AuthorityDataV2Error(reason="mapped video index overflow")
    if mapping.repeat_count != len(expected_mapped) - len(set(expected_mapped)):
        raise AuthorityDataV2Error(reason="geometry repeat count is stale")
    hashes = (mapping.audio_sha256, mapping.geometry_sha256, mapping.center_geometry_sha256)
    if any(len(value) != 64 for value in hashes) or mapping.audio_activity < 0.05:
        raise AuthorityDataV2Error(reason="window tensor hash or activity is invalid")


def validate_authority_pair_spec_v2(spec: AuthorityPairSpecV2, *, catalog: ClipCatalog) -> None:
    rows = catalog_row_map(catalog)
    if spec.split not in {"train", "val"}:
        raise AuthorityDataV2Error(reason="authority v2 forbids test examples")
    if spec.catalog_sha256 != catalog.catalog_sha256 or spec.preflight_binding_sha256 != preflight_binding_sha256(catalog):
        raise AuthorityDataV2Error(reason="catalog or preflight binding is stale")
    if spec.mapping_contract_sha256 != mapping_contract_sha256():
        raise AuthorityDataV2Error(reason="mapping contract is stale")
    row = rows.get(spec.clip_id)
    cross_row = rows.get(spec.cross_clip_id)
    if row is None or cross_row is None:
        raise AuthorityDataV2Error(reason="sample references an unknown catalog clip")
    if row.split != spec.split or row.domain != spec.domain or row.identity != spec.identity:
        raise AuthorityDataV2Error(reason="matched split, domain, or identity provenance is invalid")
    if cross_row.split != spec.split or cross_row.domain != spec.domain:
        raise AuthorityDataV2Error(reason="cross negative must preserve split and domain")
    if spec.cross_identity != cross_row.identity or spec.cross_identity == spec.identity or spec.cross_clip_id == spec.clip_id:
        raise AuthorityDataV2Error(reason="cross negative must use a different identity and clip")
    if spec.temporal_offset not in TEMPORAL_OFFSETS_V2 or spec.temporal.frame_index != spec.matched.frame_index + spec.temporal_offset:
        raise AuthorityDataV2Error(reason="temporal negative must use a declared same-clip offset")
    _validate_window(spec.matched, row, catalog)
    _validate_window(spec.temporal, row, catalog)
    _validate_window(spec.cross, cross_row, catalog)
    if len({spec.matched.audio_sha256, spec.temporal.audio_sha256, spec.cross.audio_sha256}) != 3:
        raise AuthorityDataV2Error(reason="matched, temporal, and cross audio tensors must be distinct")
    if spec.order_token_indices != tuple(reversed(spec.matched.token_indices)) or spec.order_audio_sha256 == spec.matched.audio_sha256:
        raise AuthorityDataV2Error(reason="order negative is unchanged or has stale provenance")
    if (
        spec.geometry_swap_clip_id != spec.temporal.clip_id
        or spec.geometry_swap_frame_index != spec.temporal.frame_index
        or spec.geometry_swap_sha256 != spec.temporal.geometry_sha256
        or spec.geometry_swap_sha256 == spec.matched.geometry_sha256
    ):
        raise AuthorityDataV2Error(reason="geometry swap is aliased or has stale provenance")
    if spec.sample_id != sample_identity_sha256(spec):
        raise AuthorityDataV2Error(reason="sample identity does not bind its complete provenance")


__all__ = [
    "AUTHORITY_DATA_VERSION_V2", "TEMPORAL_OFFSETS_V2", "AuthorityCohortBuildV2",
    "AuthorityCohortV2", "AuthorityPairSpecV2",
    "AuthoritySplitV2", "AuthorityTensorSampleV2", "catalog_row_map",
    "preflight_binding_sha256", "sample_identity_sha256", "validate_authority_cohort_v2",
    "validate_authority_pair_spec_v2",
]
