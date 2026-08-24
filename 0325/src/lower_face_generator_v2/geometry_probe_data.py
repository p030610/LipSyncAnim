from __future__ import annotations

import bisect
import json
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .catalog_lnet_v1 import ClipCatalog, ClipCatalogRow


ProbeSplit = Literal["train", "val"]


@dataclass(frozen=True, slots=True)
class GeometryProbeDataError(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True, slots=True)
class _RuntimeClip:
    catalog: ClipCatalogRow
    root: Path
    points: Path
    geometry: Path


def _manifest_paths(manifest: Path) -> dict[str, tuple[Path, Path, Path]]:
    result: dict[str, tuple[Path, Path, Path]] = {}
    try:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            result[str(row["clip_id"])] = (
                Path(str(row["root"])), Path(str(row["lower_face_points"])), Path(str(row["geometry81"])),
            )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError) as error:
        raise GeometryProbeDataError(reason=f"malformed V5 manifest: {manifest}") from error
    return result


class GeometryProbeV5Dataset(Dataset[dict[str, torch.Tensor | str | int]]):
    def __init__(self, manifest: Path, catalog: ClipCatalog, split: ProbeSplit, cache_size: int = 16) -> None:
        paths = _manifest_paths(manifest)
        clips: list[_RuntimeClip] = []
        for row in catalog.clips:
            if row.split != split:
                continue
            path_row = paths.get(row.clip_id)
            if path_row is None:
                raise GeometryProbeDataError(reason=f"catalog clip missing from manifest: {row.clip_id}")
            root, points, geometry = path_row
            clips.append(_RuntimeClip(catalog=row, root=root, points=points, geometry=geometry))
        if not clips:
            raise GeometryProbeDataError(reason=f"no {split} clips in V5 catalog")
        self.split = split
        self.clips = tuple(clips)
        self.frame_counts = np.asarray([clip.catalog.frame_count for clip in clips], dtype=np.int64)
        self.ends = np.cumsum(self.frame_counts, dtype=np.int64)
        self.starts = np.concatenate((np.zeros(1, dtype=np.int64), self.ends[:-1]))
        self.identity_to_clips: dict[tuple[str, str], list[int]] = defaultdict(list)
        for local_index, clip in enumerate(clips):
            self.identity_to_clips[(clip.catalog.domain, clip.catalog.identity)].append(local_index)
        self.identities = tuple(sorted(self.identity_to_clips))
        self.cache_size = max(1, cache_size)
        self._cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return int(self.ends[-1])

    def locate(self, index: int) -> tuple[int, int]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        clip_index = bisect.bisect_right(self.ends, index)
        return clip_index, int(index - self.starts[clip_index])

    def global_index(self, clip_index: int, frame_index: int) -> int:
        return int(self.starts[clip_index] + frame_index)

    def sample_id(self, index: int) -> str:
        clip_index, frame_index = self.locate(index)
        return f"{self.clips[clip_index].catalog.clip_id}:f{frame_index:06d}"

    def _arrays(self, clip_index: int) -> tuple[np.ndarray, np.ndarray]:
        cached = self._cache.get(clip_index)
        if cached is None:
            clip = self.clips[clip_index]
            try:
                cached = (np.load(clip.points, mmap_mode="r"), np.load(clip.geometry, mmap_mode="r"))
            except (OSError, ValueError) as error:
                raise GeometryProbeDataError(reason=f"unreadable train/val arrays: {clip.catalog.clip_id}") from error
            self._cache[clip_index] = cached
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(clip_index)
        return cached

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        clip_index, frame_index = self.locate(index)
        clip = self.clips[clip_index]
        points, geometry = self._arrays(clip_index)
        image_path = clip.root / "crops" / f"{clip.catalog.clip_id}_f{frame_index:06d}.jpg"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise GeometryProbeDataError(reason=f"unreadable train/val crop: {image_path}")
        normalized = np.asarray(points[frame_index], dtype=np.float32).copy()
        normalized[:, 0] /= 319.0
        normalized[:, 1] /= 255.0
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return {
            "image": torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255.0),
            "points_normalized": torch.from_numpy(normalized),
            "teeth_score": torch.from_numpy(np.asarray(geometry[frame_index, 80:81], dtype=np.float32).copy()),
            "domain": clip.catalog.domain,
            "identity": clip.catalog.identity,
            "clip_id": clip.catalog.clip_id,
            "frame_index": frame_index,
        }


class IdentityBalancedTrainSampler(Sampler[int]):
    def __init__(self, dataset: GeometryProbeV5Dataset, samples: int, seed: int) -> None:
        if dataset.split != "train":
            raise GeometryProbeDataError(reason="gradient sampler requires the train split")
        self.dataset = dataset
        self.samples = samples
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        identities = list(self.dataset.identities)
        for sample_index in range(self.samples):
            if sample_index % len(identities) == 0:
                rng.shuffle(identities)
            identity = identities[sample_index % len(identities)]
            clip_index = int(rng.choice(self.dataset.identity_to_clips[identity]))
            frame_index = int(rng.integers(0, self.dataset.frame_counts[clip_index]))
            yield self.dataset.global_index(clip_index, frame_index)


def fixed_validation_indices(dataset: GeometryProbeV5Dataset, samples_per_domain: int, seed: int) -> list[int]:
    if dataset.split != "val":
        raise GeometryProbeDataError(reason="fixed validation selection requires the val split")
    rng = np.random.default_rng(seed)
    result: list[int] = []
    for domain in ("hdtf", "voxceleb2"):
        identities = [identity for identity in dataset.identities if identity[0] == domain]
        if not identities:
            raise GeometryProbeDataError(reason=f"fixed validation domain is missing: {domain}")
        for sample_index in range(samples_per_domain):
            identity = identities[sample_index % len(identities)]
            clips = dataset.identity_to_clips[identity]
            clip_index = clips[(sample_index // len(identities)) % len(clips)]
            frame_count = int(dataset.frame_counts[clip_index])
            frame_index = int(rng.integers(0, frame_count))
            result.append(dataset.global_index(clip_index, frame_index))
    return result


__all__ = [
    "GeometryProbeDataError",
    "GeometryProbeV5Dataset",
    "IdentityBalancedTrainSampler",
    "ProbeSplit",
    "fixed_validation_indices",
]
