from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .catalog_lnet_v1 import ClipCatalog, ClipCatalogRow, Domain, Split, load_clip_catalog
from .contract_lnet_v1 import select_wav2vec_window


AudioSplit = Literal["train", "val"]
TEMPORAL_OFFSETS: Final = (15, -15, 25, -25, 40, -40)


class AuthorityDataError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class AuthorityPairSpec:
    sample_id: str
    split: AudioSplit
    domain: Domain
    identity: str
    clip_id: str
    frame_index: int
    temporal_frame_index: int
    temporal_offset: int
    cross_identity: str
    cross_clip_id: str
    cross_frame_index: int
    matched_audio_padded: bool
    temporal_audio_padded: bool
    cross_audio_padded: bool
    matched_audio_sha256: str
    temporal_audio_sha256: str
    cross_audio_sha256: str

    def to_dict(self) -> dict[str, str | int | bool]:
        return asdict(self)


def validate_pair_spec(spec: AuthorityPairSpec) -> None:
    if spec.split not in {"train", "val"}:
        raise AuthorityDataError("audio authority pairs may use only train or val")
    if spec.temporal_offset not in TEMPORAL_OFFSETS:
        raise AuthorityDataError("temporal negative offset was not declared")
    if spec.temporal_frame_index != spec.frame_index + spec.temporal_offset:
        raise AuthorityDataError("temporal negative must be a declared same-clip offset")
    if spec.cross_identity == spec.identity or spec.cross_clip_id == spec.clip_id:
        raise AuthorityDataError("cross-clip negative must use a different identity and clip")
    if spec.matched_audio_padded or spec.temporal_audio_padded or spec.cross_audio_padded:
        raise AuthorityDataError("padding is forbidden in audio authority pairs")
    hashes = (spec.matched_audio_sha256, spec.temporal_audio_sha256, spec.cross_audio_sha256)
    if any(len(value) != 64 for value in hashes) or len(set(hashes)) != 3:
        raise AuthorityDataError("silence or accidental audio match rejected")


def _number(seed: int, lane: str, index: int) -> int:
    encoded = f"{seed}|{lane}|{index}".encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def _window(row: ClipCatalogRow, frame: int, stride: float) -> tuple[np.ndarray, bool, str]:
    audio = np.load(row.caches.wav2vec_path, mmap_mode="r")
    selected = select_wav2vec_window(
        frame_timestamp_seconds=frame / row.fps,
        feature_stride_seconds=stride,
        feature_count=len(audio),
    )
    value = np.asarray(audio[list(selected.indices)], dtype=np.float32)
    padded = not all(selected.valid_mask)
    activity = float(np.abs(np.diff(value, axis=0)).mean())
    if padded or not np.isfinite(value).all() or activity < 0.05:
        raise AuthorityDataError(f"silence, nonfinite, or padding audio in {row.clip_id}:{frame}")
    return value, padded, hashlib.sha256(value.tobytes()).hexdigest()


def _safe_frame(row: ClipCatalogRow, stride: float, seed: int, lane: str, index: int) -> int:
    width = row.valid_frames.stop - row.valid_frames.start
    start = _number(seed, lane, index) % width
    for shift in range(width):
        frame = row.valid_frames.start + (start + shift) % width
        try:
            _window(row, frame, stride)
        except AuthorityDataError:
            continue
        return frame
    raise AuthorityDataError(f"clip has no non-padding finite audio frame: {row.clip_id}")


def _geometry(row: ClipCatalogRow, frame: int) -> np.ndarray:
    value = np.asarray(np.load(row.caches.geometry_path, mmap_mode="r")[frame, :80], dtype=np.float32)
    if not np.isfinite(value).all():
        raise AuthorityDataError(f"nonfinite geometry for {row.clip_id}:{frame}")
    return value


def build_pair_specs(
    catalog: ClipCatalog,
    *,
    split: AudioSplit,
    seed: int,
    pairs_per_domain: int,
) -> tuple[AuthorityPairSpec, ...]:
    if pairs_per_domain <= 0:
        raise AuthorityDataError("pairs_per_domain must be positive")
    result: list[AuthorityPairSpec] = []
    for domain in ("hdtf", "voxceleb2"):
        rows = tuple(row for row in catalog.clips if row.split == split and row.domain == domain)
        if not rows:
            raise AuthorityDataError(f"missing {domain} {split} rows")
        for index in range(pairs_per_domain):
            row = rows[_number(seed, f"{domain}-row", index) % len(rows)]
            frame = _safe_frame(row, catalog.feature_stride_seconds, seed, f"{domain}-frame", index)
            matched, matched_padded, matched_hash = _window(row, frame, catalog.feature_stride_seconds)
            matched_geometry = _geometry(row, frame)
            temporal_options: list[tuple[float, int, bool, str]] = []
            offset_start = _number(seed, f"{domain}-offset", index) % len(TEMPORAL_OFFSETS)
            for offset_index in range(len(TEMPORAL_OFFSETS)):
                offset = TEMPORAL_OFFSETS[(offset_start + offset_index) % len(TEMPORAL_OFFSETS)]
                temporal_frame = frame + offset
                if temporal_frame < row.valid_frames.start or temporal_frame >= row.valid_frames.stop:
                    continue
                try:
                    value, padded, digest = _window(row, temporal_frame, catalog.feature_stride_seconds)
                except AuthorityDataError:
                    continue
                if digest != matched_hash:
                    distance = float(np.square(_geometry(row, temporal_frame) - matched_geometry).mean())
                    temporal_options.append((distance, temporal_frame, padded, digest))
            if not temporal_options:
                raise AuthorityDataError(f"no valid temporal negative for {row.clip_id}:{frame}")
            temporal = max(temporal_options)
            candidates = tuple(candidate for candidate in rows if candidate.identity != row.identity)
            if not candidates:
                raise AuthorityDataError(f"no different-identity cross negative for {row.clip_id}")
            cross_options: list[tuple[float, ClipCatalogRow, int, bool, str]] = []
            start = _number(seed, f"{domain}-cross-row", index) % len(candidates)
            for candidate_index in range(min(8, len(candidates))):
                candidate = candidates[(start + candidate_index) % len(candidates)]
                candidate_frame = _safe_frame(
                    candidate, catalog.feature_stride_seconds, seed,
                    f"{domain}-cross-frame-{candidate_index}", index,
                )
                _, padded, digest = _window(
                    candidate, candidate_frame, catalog.feature_stride_seconds,
                )
                if digest not in {matched_hash, temporal[3]}:
                    distance = float(np.square(_geometry(candidate, candidate_frame) - matched_geometry).mean())
                    cross_options.append((distance, candidate, candidate_frame, padded, digest))
            if not cross_options:
                raise AuthorityDataError("accidental cross-clip audio match rejected")
            _, cross, cross_frame, cross_padded, cross_hash = max(
                cross_options, key=lambda option: option[0]
            )
            identity = (
                f"{catalog.catalog_sha256}|{seed}|{split}|{domain}|{index}|{row.clip_id}|"
                f"{frame}|{temporal[1]}|{cross.clip_id}|{cross_frame}"
            )
            spec = AuthorityPairSpec(
                sample_id=hashlib.sha256(identity.encode()).hexdigest(), split=split, domain=domain,
                identity=row.identity, clip_id=row.clip_id, frame_index=frame,
                temporal_frame_index=temporal[1], temporal_offset=temporal[1] - frame,
                cross_identity=cross.identity, cross_clip_id=cross.clip_id,
                cross_frame_index=cross_frame, matched_audio_padded=matched_padded,
                temporal_audio_padded=temporal[2], cross_audio_padded=cross_padded,
                matched_audio_sha256=matched_hash, temporal_audio_sha256=temporal[3],
                cross_audio_sha256=cross_hash,
            )
            validate_pair_spec(spec)
            result.append(spec)
    return tuple(result)


class AuthorityPairDataset(Dataset[dict[str, torch.Tensor | str]]):
    def __init__(self, catalog: ClipCatalog, specs: tuple[AuthorityPairSpec, ...]) -> None:
        self.catalog = catalog
        self.specs = specs
        self.rows = {row.clip_id: row for row in catalog.clips}
        self.audio: OrderedDict[str, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self.specs)

    def _audio_window(self, clip_id: str, frame: int) -> torch.Tensor:
        row = self.rows[clip_id]
        value = self.audio.get(clip_id)
        if value is None:
            value = np.load(row.caches.wav2vec_path, mmap_mode="r")
            self.audio[clip_id] = value
            while len(self.audio) > 16:
                self.audio.popitem(last=False)
        selected = select_wav2vec_window(
            frame_timestamp_seconds=frame / row.fps,
            feature_stride_seconds=self.catalog.feature_stride_seconds,
            feature_count=len(value),
        )
        return torch.from_numpy(np.asarray(value[list(selected.indices)], dtype=np.float32).copy())

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        spec = self.specs[index]
        row = self.rows[spec.clip_id]
        path = Path(row.caches.crop_root) / "crops" / f"{row.clip_id}_f{spec.frame_index:06d}.jpg"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise AuthorityDataError(f"missing target frame: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (160, 128), interpolation=cv2.INTER_AREA)
        frame = torch.from_numpy(image.transpose(2, 0, 1).copy()).float().div_(255.0)
        return {
            "frame": frame,
            "matched": self._audio_window(spec.clip_id, spec.frame_index),
            "temporal": self._audio_window(spec.clip_id, spec.temporal_frame_index),
            "cross": self._audio_window(spec.cross_clip_id, spec.cross_frame_index),
            "domain": spec.domain, "sample_id": spec.sample_id,
        }


def load_authority_catalog(manifest: str | Path, catalog: str | Path) -> ClipCatalog:
    return load_clip_catalog(manifest, catalog)


__all__ = [
    "AuthorityDataError", "AuthorityPairDataset", "AuthorityPairSpec", "build_pair_specs",
    "load_authority_catalog", "validate_pair_spec",
]
