from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from typing_extensions import assert_never

from .catalog_lnet_v1 import ClipCatalogRow, FrameRange


RoutingStageId = Literal["M0", "M1", "M2", "M3", "M4", "M5"]


@dataclass(frozen=True, slots=True)
class StageRoutingError(ValueError):
    reason: str

    def __str__(self) -> str:
        return self.reason


def _contains(frame_range: FrameRange, value: int) -> bool:
    return frame_range.start <= value < frame_range.stop


def _contains_any(ranges: tuple[FrameRange, ...], value: int) -> bool:
    return any(_contains(frame_range, value) for frame_range in ranges)


def driver_range(row: ClipCatalogRow, stage: RoutingStageId) -> FrameRange:
    match stage:
        case "M0" | "M1" | "M2":
            return row.valid_frames
        case "M3":
            return row.audio_authority_window_valid_frames
        case "M4" | "M5":
            raise StageRoutingError(reason=f"{stage} requires a sequence16 start")
        case unreachable:
            assert_never(unreachable)


def sequence_ranges(
    row: ClipCatalogRow, stage: RoutingStageId
) -> tuple[FrameRange, ...]:
    match stage:
        case "M4" | "M5":
            return row.audio_authority_sequence16_starts
        case "M0" | "M1" | "M2" | "M3":
            raise StageRoutingError(reason=f"{stage} does not select sequence16 samples")
        case unreachable:
            assert_never(unreachable)


def audio_supervision(
    row: ClipCatalogRow,
    stage: RoutingStageId,
    *,
    driver_frame: int,
    sequence_start: int | None,
) -> tuple[bool, ...]:
    match stage:
        case "M0" | "M1" | "M2":
            if sequence_start is not None or not _contains(row.valid_frames, driver_frame):
                raise StageRoutingError(reason="early-stage visual coordinate is outside capability")
            return (False,)
        case "M3":
            if sequence_start is not None or not _contains(
                row.audio_authority_window_valid_frames, driver_frame
            ):
                raise StageRoutingError(reason="stage audio capability rejects M3 driver")
            return (True,)
        case "M4" | "M5":
            if (
                sequence_start is None
                or driver_frame != sequence_start
                or not _contains_any(row.audio_authority_sequence16_starts, sequence_start)
            ):
                raise StageRoutingError(
                    reason=f"stage audio capability rejects {stage} sequence start"
                )
            return (True,) * 16
        case unreachable:
            assert_never(unreachable)


__all__ = [
    "RoutingStageId",
    "StageRoutingError",
    "audio_supervision",
    "driver_range",
    "sequence_ranges",
]
