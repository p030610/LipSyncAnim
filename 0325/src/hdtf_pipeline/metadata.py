from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


TIME_RANGE_RE = re.compile(
    r"(?P<start>\d{1,2}:\d{2}(?::\d{2})?)-(?P<end>\d{1,2}:\d{2}(?::\d{2})?)"
)


@dataclass(frozen=True)
class HDTFClip:
    category: str
    identity: str
    source_id: str
    clip_id: str
    url: str
    start_seconds: float
    end_seconds: float
    reference_height: int
    crop_min_width: int | None = None
    crop_width: int | None = None
    crop_min_height: int | None = None
    crop_height: int | None = None
    crop_ratio: float = 1.2

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    def to_dict(self) -> dict:
        row = asdict(self)
        row["duration_seconds"] = self.duration_seconds
        return row

    @classmethod
    def from_dict(cls, row: dict) -> "HDTFClip":
        fields = {
            key: value
            for key, value in row.items()
            if key in cls.__dataclass_fields__
        }
        return cls(**fields)


def parse_timecode(value: str) -> float:
    parts = [float(token) for token in value.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60.0 + seconds
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return hours * 3600.0 + minutes * 60.0 + seconds
    raise ValueError(f"Unsupported HDTF timecode: {value!r}")


def _read_rows(path: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(line.split())
    return rows


def _stem(value: str) -> str:
    return Path(value).stem


def _key_value_map(path: Path, cast) -> dict[str, object]:
    result: dict[str, object] = {}
    for row in _read_rows(path):
        if len(row) < 2:
            continue
        result[_stem(row[0])] = cast(row[1])
    return result


def _crop_map(path: Path) -> dict[str, tuple[int, int, int, int]]:
    result: dict[str, tuple[int, int, int, int]] = {}
    for row in _read_rows(path):
        if len(row) != 5:
            raise ValueError(f"Invalid crop row in {path}: {row}")
        result[_stem(row[0])] = tuple(int(value) for value in row[1:5])
    return result


def parse_official_metadata(
    metadata_root: str | Path,
    categories: Iterable[str] = ("RD", "WDA", "WRA"),
) -> list[HDTFClip]:
    root = Path(metadata_root)
    clips: list[HDTFClip] = []
    for category in categories:
        prefix = str(category).upper()
        urls = {
            _stem(row[0]): row[1]
            for row in _read_rows(root / f"{prefix}_video_url.txt")
            if len(row) >= 2
        }
        heights = _key_value_map(root / f"{prefix}_resolution.txt", int)
        crop_ratios = _key_value_map(root / f"{prefix}_crop_ratio.txt", float)
        crop_boxes = _crop_map(root / f"{prefix}_crop_wh.txt")

        for row in _read_rows(root / f"{prefix}_annotion_time.txt"):
            source_id = _stem(row[0])
            ranges = [
                match
                for token in row[1:]
                for match in TIME_RANGE_RE.finditer(token)
            ]
            if source_id not in urls:
                raise KeyError(f"Missing URL for {source_id} ({prefix})")
            if source_id not in heights:
                raise KeyError(f"Missing reference resolution for {source_id} ({prefix})")
            for clip_index, match in enumerate(ranges):
                clip_id = f"{source_id}_{clip_index}"
                crop = crop_boxes.get(clip_id)
                clips.append(
                    HDTFClip(
                        category=prefix,
                        identity=source_id,
                        source_id=source_id,
                        clip_id=clip_id,
                        url=str(urls[source_id]),
                        start_seconds=parse_timecode(match.group("start")),
                        end_seconds=parse_timecode(match.group("end")),
                        reference_height=int(heights[source_id]),
                        crop_min_width=crop[0] if crop else None,
                        crop_width=crop[1] if crop else None,
                        crop_min_height=crop[2] if crop else None,
                        crop_height=crop[3] if crop else None,
                        crop_ratio=float(crop_ratios.get(clip_id, 1.2)),
                    )
                )
    clips.sort(key=lambda clip: (clip.category, clip.identity, clip.start_seconds))
    return clips


def write_manifest(path: str | Path, clips: Iterable[HDTFClip]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for clip in clips:
            handle.write(json.dumps(clip.to_dict(), ensure_ascii=True) + "\n")


def load_manifest(path: str | Path) -> list[HDTFClip]:
    rows: list[HDTFClip] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(HDTFClip.from_dict(json.loads(line)))
    return rows
