from __future__ import annotations

import hashlib
import json

from typing_extensions import assert_never

from .audio_capability_lnet_v1 import AUDIO_CAPABILITY_VERSION
from .catalog_lnet_v1 import ClipCatalog, ClipCatalogRow, Split
from .catalog_models_lnet_v1 import LNET_V1_CATALOG_VERSION, FrameRange
from .sampler_models_lnet_v1 import (
    FrameTask,
    ReferenceExclusion,
    SampleCoordinate,
    SampleTask,
    SampleToken,
    SamplerConfig,
    SamplerError,
    SamplerRestoreBinding,
    SamplerState,
    StageId,
)
from .stage_routing_lnet_v1 import audio_supervision, driver_range, sequence_ranges


def _state_sha256(state: SamplerState) -> str:
    canonical = json.dumps(
        state.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _number(coordinate: SampleCoordinate, lane: str, counter: int = 0) -> int:
    encoded = (
        f"{coordinate.seed}|{coordinate.stage}|{coordinate.epoch}|"
        f"{coordinate.offset}|{lane}|{counter}"
    ).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def _pick_frame(
    frame_range: FrameRange, coordinate: SampleCoordinate, lane: str
) -> int:
    width = frame_range.stop - frame_range.start
    return frame_range.start + _number(coordinate, lane) % width


def _pick_sequence_start(row: ClipCatalogRow, coordinate: SampleCoordinate) -> int:
    ranges = sequence_ranges(row, coordinate.stage)
    total = sum(item.stop - item.start for item in ranges)
    selected = _number(coordinate, "sequence_start") % total
    for item in ranges:
        width = item.stop - item.start
        if selected < width:
            return item.start + selected
        selected -= width
    raise SamplerError(reason=f"invalid sequence ranges for {row.clip_id}")


def _reference_frames(
    row: ClipCatalogRow,
    coordinate: SampleCoordinate,
    exclusion: ReferenceExclusion,
) -> tuple[int, int, int, int, int]:
    selected: list[int] = []
    width = row.reference_candidates.stop - row.reference_candidates.start
    counter = 0
    while len(selected) < 5 and counter < width * 4:
        frame = row.reference_candidates.start + _number(coordinate, "reference", counter) % width
        allowed = frame not in selected and all(
            abs(frame - forbidden) > exclusion.radius for forbidden in exclusion.frames
        )
        if allowed:
            selected.append(frame)
        counter += 1
    if len(selected) != 5:
        raise SamplerError(reason=f"unable to select five valid references for {row.clip_id}")
    return selected[0], selected[1], selected[2], selected[3], selected[4]


def _select_row(catalog: ClipCatalog, coordinate: SampleCoordinate, split: Split) -> ClipCatalogRow:
    rows = tuple(row for row in catalog.clips if row.split == split)
    if not rows:
        raise SamplerError(reason=f"catalog has no clips for split {split}")
    domains = tuple(sorted({row.domain for row in rows}))
    domain = domains[(_number(coordinate, "domain_phase") + coordinate.offset) % len(domains)]
    domain_rows = tuple(row for row in rows if row.domain == domain)
    identities = tuple(sorted({row.identity for row in domain_rows}))
    identity = identities[_number(coordinate, "identity") % len(identities)]
    identity_rows = tuple(row for row in domain_rows if row.identity == identity)
    return identity_rows[_number(coordinate, "clip") % len(identity_rows)]


def _counterfactual_clip(
    catalog: ClipCatalog, row: ClipCatalogRow, coordinate: SampleCoordinate
) -> str | None:
    candidates = tuple(
        candidate for candidate in catalog.clips
        if candidate.split == row.split
        and candidate.domain == row.domain
        and candidate.identity != row.identity
    )
    if not candidates:
        return None
    return candidates[_number(coordinate, "counterfactual") % len(candidates)].clip_id


def sample_token(
    catalog: ClipCatalog, coordinate: SampleCoordinate, split: Split
) -> SampleToken:
    if min(coordinate.seed, coordinate.epoch, coordinate.offset) < 0:
        raise SamplerError(reason="sample coordinate values must be non-negative")
    row = _select_row(catalog, coordinate, split)
    match coordinate.stage:
        case "M4" | "M5":
            task: SampleTask = "sequence16"
            sequence_start = _pick_sequence_start(row, coordinate)
            source = sequence_start
            driver = sequence_start
            forbidden = tuple(range(sequence_start, sequence_start + 16))
        case "M0" | "M1" | "M2" | "M3":
            tasks: tuple[FrameTask, ...] = (
                "reconstruction", "cross_articulation", "reference_counterfactual", "source_counterfactual"
            )
            task = tasks[_number(coordinate, "task") % len(tasks)]
            sequence_start = None
            driver = _pick_frame(driver_range(row, coordinate.stage), coordinate, "driver")
            match task:
                case "reconstruction" | "reference_counterfactual":
                    source = driver
                case "cross_articulation" | "source_counterfactual":
                    width = row.valid_frames.stop - row.valid_frames.start
                    delta = 1 + _number(coordinate, "source_delta") % (width - 1)
                    source = row.valid_frames.start + (driver - row.valid_frames.start + delta) % width
                case unreachable_task:
                    assert_never(unreachable_task)
            forbidden = (source, driver)
        case unreachable_stage:
            assert_never(unreachable_stage)
    references = _reference_frames(
        row, coordinate,
        ReferenceExclusion(frames=forbidden, radius=catalog.reference_temporal_radius),
    )
    counterfactual = _counterfactual_clip(catalog, row, coordinate)
    supervision = audio_supervision(
        row,
        coordinate.stage,
        driver_frame=driver,
        sequence_start=sequence_start,
    )
    identity = (
        f"{catalog.version}|{catalog.catalog_sha256}|{catalog.audio_capability_version}|"
        f"{coordinate.seed}|{coordinate.stage}|{coordinate.epoch}|{coordinate.offset}|"
        f"{task}|{row.clip_id}|{source}|{driver}|{sequence_start}|{references}|{supervision}"
    )
    return SampleToken(
        sample_id=hashlib.sha256(identity.encode()).hexdigest(),
        catalog_sha256=catalog.catalog_sha256,
        catalog_version=catalog.version,
        audio_capability_version=catalog.audio_capability_version,
        stage=coordinate.stage,
        epoch=coordinate.epoch, offset=coordinate.offset, task=task, split=split,
        domain=row.domain, identity=row.identity, clip_id=row.clip_id,
        source_frame=source, driver_frame=driver, reference_frames=references,
        sequence_start=sequence_start, counterfactual_clip_id=counterfactual,
        audio_supervision_valid=supervision,
    )


class BalancedCatalogSampler:
    def __init__(self, catalog: ClipCatalog, config: SamplerConfig) -> None:
        if config.sample_count <= 0:
            raise SamplerError(reason="sample count must be positive")
        self.catalog = catalog
        self.config = config

    def __len__(self) -> int:
        return self.config.sample_count

    def token_at(self, offset: int) -> SampleToken:
        if offset < 0 or offset >= len(self):
            raise IndexError(offset)
        coordinate = SampleCoordinate(
            seed=self.config.seed, stage=self.config.stage,
            epoch=self.config.epoch, offset=offset,
        )
        return sample_token(self.catalog, coordinate, self.config.split)

    def state(self, cursor: int) -> SamplerState:
        if cursor < 0 or cursor > len(self):
            raise SamplerError(reason="sampler cursor is outside the epoch")
        return SamplerState(
            schema_version="lower_face_lnet_v1_sampler_state_v2",
            catalog_sha256=self.catalog.catalog_sha256, split=self.config.split,
            catalog_version=LNET_V1_CATALOG_VERSION,
            audio_capability_version=AUDIO_CAPABILITY_VERSION,
            seed=self.config.seed, stage=self.config.stage, epoch=self.config.epoch,
            cursor=cursor,
        )

    def restore_binding(self, cursor: int) -> SamplerRestoreBinding:
        state = self.state(cursor)
        return SamplerRestoreBinding(
            schema_version="lower_face_lnet_v1_sampler_restore_binding_v2",
            expected_cursor=cursor,
            state_sha256=_state_sha256(state),
        )

    def require_compatible_state(
        self, state: SamplerState, trusted_binding: SamplerRestoreBinding
    ) -> int:
        expected = self.state(trusted_binding.expected_cursor)
        expected_binding = self.restore_binding(trusted_binding.expected_cursor)
        if expected != state or expected_binding != trusted_binding:
            raise SamplerError(reason="sampler state is stale for this catalog or coordinate")
        return trusted_binding.expected_cursor


__all__ = [
    "BalancedCatalogSampler", "FrameTask", "SampleCoordinate", "SampleTask", "SampleToken",
    "SamplerConfig", "SamplerError", "SamplerRestoreBinding", "SamplerState", "StageId",
    "sample_token",
]
