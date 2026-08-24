from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
import numpy as np
import torch
from torch.utils.data import Dataset
from typing_extensions import assert_never

from .audio_authority_mapping_v2 import (
    AuthorityArrayStoreV2,
    AuthorityDataV2Error,
    WindowMappingV2,
    build_mapped_window_v2,
    half_up_audio_token_to_video_frame,
    mapping_contract_sha256,
)
from .audio_authority_types_v2 import (
    AUTHORITY_DATA_VERSION_V2,
    TEMPORAL_OFFSETS_V2,
    AuthorityCohortBuildV2,
    AuthorityCohortV2,
    AuthorityPairSpecV2,
    AuthoritySplitV2,
    AuthorityTensorSampleV2,
    catalog_row_map,
    preflight_binding_sha256,
    sample_identity_sha256,
    validate_authority_cohort_v2,
    validate_authority_pair_spec_v2,
)
from .catalog_lnet_v1 import ClipCatalog, ClipCatalogRow


def _number(seed: int, lane: str, index: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}|{lane}|{index}".encode()).digest()[:8], "big")




@dataclass(frozen=True, slots=True)
class _SelectionCoordinate:
    seed: int
    lane: str
    index: int


def _safe_window(
    store: AuthorityArrayStoreV2, row: ClipCatalogRow, coordinate: _SelectionCoordinate
) -> WindowMappingV2:
    capability = row.audio_authority_window_valid_frames
    width = capability.stop - capability.start
    start = _number(coordinate.seed, coordinate.lane, coordinate.index) % width
    for shift in range(width):
        frame = capability.start + (start + shift) % width
        try:
            return store.window(row, frame)
        except AuthorityDataV2Error:
            continue
    raise AuthorityDataV2Error(reason=f"no valid authority window: {row.clip_id}")


def _build_specs(
    catalog: ClipCatalog, split: AuthoritySplitV2, build: AuthorityCohortBuildV2
) -> tuple[AuthorityPairSpecV2, ...]:
    match split:
        case "train":
            pairs_per_domain = build.train_pairs_per_domain
        case "val":
            pairs_per_domain = build.val_pairs_per_domain
        case unreachable:
            assert_never(unreachable)
    if pairs_per_domain <= 0:
        raise AuthorityDataV2Error(reason="pairs per domain must be positive")
    store = AuthorityArrayStoreV2(catalog)
    result: list[AuthorityPairSpecV2] = []
    for domain in ("hdtf", "voxceleb2"):
        rows = tuple(row for row in catalog.clips if row.split == split and row.domain == domain)
        if not rows:
            raise AuthorityDataV2Error(reason=f"missing {domain} {split} rows")
        for index in range(pairs_per_domain):
            row = rows[_number(build.cohort_seed, f"{split}-{domain}-row", index) % len(rows)]
            matched = _safe_window(
                store, row, _SelectionCoordinate(build.cohort_seed, f"{split}-{domain}-frame", index)
            )
            offset_start = _number(build.cohort_seed, f"{split}-{domain}-offset", index) % len(TEMPORAL_OFFSETS_V2)
            temporal_options: list[tuple[float, int, WindowMappingV2]] = []
            _, _, matched_geometry, _ = store.materialize(row, matched.frame_index)
            for offset_index in range(len(TEMPORAL_OFFSETS_V2)):
                offset = TEMPORAL_OFFSETS_V2[(offset_start + offset_index) % len(TEMPORAL_OFFSETS_V2)]
                try:
                    temporal = store.window(row, matched.frame_index + offset)
                except AuthorityDataV2Error:
                    continue
                if temporal.audio_sha256 == matched.audio_sha256 or temporal.geometry_sha256 == matched.geometry_sha256:
                    continue
                _, _, temporal_geometry, _ = store.materialize(row, temporal.frame_index)
                temporal_options.append((float(np.square(temporal_geometry - matched_geometry).mean()), offset, temporal))
            if not temporal_options:
                raise AuthorityDataV2Error(reason=f"no valid temporal negative: {row.clip_id}:{matched.frame_index}")
            _, temporal_offset, temporal = max(temporal_options, key=lambda option: option[0])
            candidates = tuple(candidate for candidate in rows if candidate.identity != row.identity)
            if not candidates:
                raise AuthorityDataV2Error(reason=f"no cross-identity candidate: {row.clip_id}")
            cross_options: list[tuple[float, ClipCatalogRow, WindowMappingV2]] = []
            cross_start = _number(build.cohort_seed, f"{split}-{domain}-cross-row", index) % len(candidates)
            for candidate_index in range(min(8, len(candidates))):
                candidate = candidates[(cross_start + candidate_index) % len(candidates)]
                coordinate = _SelectionCoordinate(
                    build.cohort_seed, f"{split}-{domain}-cross-{candidate_index}", index
                )
                cross = _safe_window(store, candidate, coordinate)
                if cross.audio_sha256 in {matched.audio_sha256, temporal.audio_sha256}:
                    continue
                _, _, cross_geometry, _ = store.materialize(candidate, cross.frame_index)
                cross_options.append((float(np.square(cross_geometry - matched_geometry).mean()), candidate, cross))
            if not cross_options:
                raise AuthorityDataV2Error(reason=f"no distinct cross negative: {row.clip_id}")
            _, cross_row, cross = max(cross_options, key=lambda option: option[0])
            _, matched_audio, _, _ = store.materialize(row, matched.frame_index)
            order_hash = hashlib.sha256(np.ascontiguousarray(matched_audio[::-1]).tobytes()).hexdigest()
            draft = AuthorityPairSpecV2(
                sample_id="0" * 64, split=split, domain=domain, identity=row.identity,
                clip_id=row.clip_id, matched=matched, temporal=temporal,
                temporal_offset=temporal_offset, cross_identity=cross_row.identity,
                cross_clip_id=cross_row.clip_id, cross=cross,
                order_token_indices=tuple(reversed(matched.token_indices)),
                order_audio_sha256=order_hash, geometry_swap_clip_id=temporal.clip_id,
                geometry_swap_frame_index=temporal.frame_index,
                geometry_swap_sha256=temporal.geometry_sha256, cohort_seed=build.cohort_seed,
                catalog_sha256=catalog.catalog_sha256,
                preflight_binding_sha256=preflight_binding_sha256(catalog),
                mapping_contract_sha256=mapping_contract_sha256(),
            )
            spec = replace(draft, sample_id=sample_identity_sha256(draft))
            validate_authority_pair_spec_v2(spec, catalog=catalog)
            result.append(spec)
    return tuple(result)


def build_authority_cohort_v2(
    catalog: ClipCatalog, build: AuthorityCohortBuildV2
) -> AuthorityCohortV2:
    if build.cohort_seed < 0:
        raise AuthorityDataV2Error(reason="cohort seed must be non-negative")
    train = _build_specs(catalog, "train", build)
    val = _build_specs(catalog, "val", build)
    sample_ids = tuple(spec.sample_id for spec in train + val)
    if len(sample_ids) != len(set(sample_ids)):
        raise AuthorityDataV2Error(reason="cohort contains duplicate sample identities")
    sample_ids_sha = hashlib.sha256("\n".join(sample_ids).encode()).hexdigest()
    body = {
        "version": AUTHORITY_DATA_VERSION_V2,
        "cohort_seed": build.cohort_seed,
        "catalog_sha256": catalog.catalog_sha256,
        "preflight_binding_sha256": preflight_binding_sha256(catalog),
        "mapping_contract_sha256": mapping_contract_sha256(),
        "sample_ids_sha256": sample_ids_sha,
        "train_count": len(train),
        "val_count": len(val),
        "test_count": 0,
    }
    return AuthorityCohortV2(
        version=AUTHORITY_DATA_VERSION_V2, cohort_seed=build.cohort_seed,
        train_specs=train, val_specs=val, test_count=0,
        catalog_sha256=catalog.catalog_sha256,
        preflight_binding_sha256=preflight_binding_sha256(catalog),
        mapping_contract_sha256=mapping_contract_sha256(), sample_ids_sha256=sample_ids_sha,
        cohort_sha256=hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
    )


class AuthorityPairDatasetV2(Dataset[AuthorityTensorSampleV2]):
    def __init__(self, catalog: ClipCatalog, specs: tuple[AuthorityPairSpecV2, ...]) -> None:
        self.catalog = catalog
        self.specs = specs
        self.rows = catalog_row_map(catalog)
        self.store = AuthorityArrayStoreV2(catalog)

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, index: int) -> AuthorityTensorSampleV2:
        spec = self.specs[index]
        validate_authority_pair_spec_v2(spec, catalog=self.catalog)
        matched = self.store.materialize(self.rows[spec.clip_id], spec.matched.frame_index)
        temporal = self.store.materialize(self.rows[spec.clip_id], spec.temporal.frame_index)
        cross = self.store.materialize(self.rows[spec.cross_clip_id], spec.cross.frame_index)
        if matched[0] != spec.matched or temporal[0] != spec.temporal or cross[0] != spec.cross:
            raise AuthorityDataV2Error(reason="materialized tensor hashes no longer match frozen spec")
        return {
            "matched_audio": torch.from_numpy(matched[1]),
            "matched_geometry_sequence": torch.from_numpy(matched[2]),
            "center_geometry81": torch.from_numpy(matched[3]),
            "temporal_audio": torch.from_numpy(temporal[1]),
            "temporal_geometry_sequence": torch.from_numpy(temporal[2]),
            "cross_audio": torch.from_numpy(cross[1]),
            "cross_geometry_sequence": torch.from_numpy(cross[2]),
            "order_audio": torch.from_numpy(matched[1][::-1].copy()),
            "geometry_swap_sequence": torch.from_numpy(temporal[2]),
            "domain": spec.domain,
            "sample_id": spec.sample_id,
        }


__all__ = [
    "AUTHORITY_DATA_VERSION_V2", "TEMPORAL_OFFSETS_V2", "AuthorityCohortBuildV2", "AuthorityCohortV2",
    "AuthorityDataV2Error", "AuthorityPairDatasetV2", "AuthorityPairSpecV2",
    "AuthorityTensorSampleV2", "WindowMappingV2", "build_authority_cohort_v2",
    "build_mapped_window_v2", "half_up_audio_token_to_video_frame",
    "validate_authority_cohort_v2", "validate_authority_pair_spec_v2",
]
