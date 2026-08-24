from __future__ import annotations

import bisect
import json
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from stage1_0319.audio_windows import compute_speed_stats

from .audio_conditioning import (
    AudioWindowSpec,
    build_wav2vec_window,
    resolve_wav2vec_feature_path,
)
from .dataset import (
    PoseAwareRoiClipDataset,
    PoseAwareRoiDataset,
    RoiItem,
    load_image_tensor,
    load_split,
)
from .geometry import NEUTRAL_POSE6, load_geometry81, load_pose6


@dataclass(frozen=True)
class HDTFCompactClip:
    clip_id: str
    identity: str
    frame_count: int
    start: int
    stop: int
    roi_dir: Path
    geometry_dir: Path
    pose_dir: Path


class HDTFCompactItems(Sequence[RoiItem]):
    """Virtual RoiItem sequence backed by O(number of clips) metadata."""

    def __init__(
        self,
        roi_root: Path,
        geometry_root: Path,
        pose_root: Path,
        metadata_root: Path,
        compact_metadata_root: Path | None,
        clip_ids: Sequence[str],
    ) -> None:
        clips: list[HDTFCompactClip] = []
        stop = 0
        for clip_id in sorted(clip_ids):
            identity = clip_id.rsplit("_", 1)[0]
            marker = (
                metadata_root
                / f"{identity}_roi"
                / clip_id
                / "_COMPLETE.json"
            )
            if not marker.exists():
                raise FileNotFoundError(
                    f"Missing HDTF completion marker for {clip_id}: {marker}"
                )
            payload = json.loads(marker.read_text(encoding="utf-8"))
            frame_count = int(payload.get("frame_count", 0))
            if frame_count <= 0:
                raise ValueError(
                    f"Invalid HDTF frame count for {clip_id}: {frame_count}"
                )
            roi_dir = roi_root / f"{identity}_roi"
            geometry_dir = geometry_root / clip_id
            pose_dir = pose_root / clip_id
            compact_dir = (
                compact_metadata_root / f"{identity}_roi" / clip_id
                if compact_metadata_root is not None
                else None
            )
            compact_geometry_path = (
                compact_dir / "geometry81.npy"
                if compact_dir is not None
                else None
            )
            compact_pose_path = (
                compact_dir / "pose6.npy"
                if compact_dir is not None
                else None
            )
            has_compact_motion = bool(
                compact_geometry_path is not None
                and compact_pose_path is not None
                and compact_geometry_path.exists()
                and compact_pose_path.exists()
            )
            if has_compact_motion:
                compact_geometry_shape = np.load(
                    compact_geometry_path,
                    mmap_mode="r",
                ).shape
                compact_pose_shape = np.load(
                    compact_pose_path,
                    mmap_mode="r",
                ).shape
                if compact_geometry_shape != (frame_count, 81):
                    raise ValueError(
                        f"Invalid compact geometry shape for {clip_id}: "
                        f"{compact_geometry_shape}"
                    )
                if compact_pose_shape != (frame_count, 6):
                    raise ValueError(
                        f"Invalid compact pose shape for {clip_id}: "
                        f"{compact_pose_shape}"
                    )
            for frame_idx in (0, frame_count - 1):
                stem = f"{clip_id}_f{frame_idx:06d}"
                required = [roi_dir / f"{stem}.jpg"]
                if not has_compact_motion:
                    required.extend(
                        (
                            geometry_dir / f"{stem}_mask.npy",
                            pose_dir / f"{stem}_mask.npy",
                        )
                    )
                missing = next((path for path in required if not path.exists()), None)
                if missing is not None:
                    raise FileNotFoundError(
                        f"Incomplete HDTF compact clip {clip_id}: {missing}"
                    )
            start = stop
            stop += frame_count
            clips.append(
                HDTFCompactClip(
                    clip_id=clip_id,
                    identity=identity,
                    frame_count=frame_count,
                    start=start,
                    stop=stop,
                    roi_dir=roi_dir,
                    geometry_dir=geometry_dir,
                    pose_dir=pose_dir,
                )
            )
        if not clips:
            raise RuntimeError("No eligible HDTF clips for compact V8 indexing.")
        self.clips = clips
        self.clip_ends = np.asarray([clip.stop for clip in clips], dtype=np.int64)
        self.by_video = {
            clip.clip_id: range(clip.start, clip.stop) for clip in clips
        }
        self.by_identity: dict[str, list[range]] = {}
        for clip in clips:
            self.by_identity.setdefault(clip.identity.upper(), []).append(
                range(clip.start, clip.stop)
            )

    def __len__(self) -> int:
        return int(self.clip_ends[-1])

    def clip_for_index(self, index: int) -> HDTFCompactClip:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        clip_index = bisect.bisect_right(self.clip_ends, index)
        return self.clips[clip_index]

    def __getitem__(self, index: int | slice) -> RoiItem | list[RoiItem]:
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        clip = self.clip_for_index(index)
        frame_idx = int(index - clip.start)
        stem = f"{clip.clip_id}_f{frame_idx:06d}"
        return RoiItem(
            video_id=clip.clip_id,
            frame_idx=frame_idx,
            roi_path=clip.roi_dir / f"{stem}.jpg",
            geometry_path=clip.geometry_dir / f"{stem}_mask.npy",
            pose_path=clip.pose_dir / f"{stem}_mask.npy",
        )


class HDTFCompactRoiBase:
    def __init__(self, items: HDTFCompactItems, image_size: int) -> None:
        self.items = items
        self.image_size = int(image_size)


class AudioConditionedRoiDataset(Dataset):
    """Source-swapped ROI pairs with frame-aligned wav2vec layer-6 windows."""

    def __init__(
        self,
        roi_root: str | Path,
        geometry_root: str | Path,
        pose_root: str | Path,
        audio_feature_root: str | Path,
        split_path: str | Path,
        split_name: str,
        mouth_alignment_root: str | Path | None = None,
        mouth_projection_root: str | Path | None = None,
        image_size: int = 192,
        allow_missing_pose: bool = False,
        max_samples: int = 0,
        audio_spec: AudioWindowSpec | None = None,
        source_swap_probability: float = 1.0,
        min_source_frame_gap: int = 8,
        source_candidate_count: int = 24,
        pose_candidate_fraction: float = 0.5,
        reference_count: int = 5,
        require_mouth_alignment: bool = False,
        require_mouth_projection: bool = False,
        include_rgb_quality: bool = False,
    ) -> None:
        roi_root = Path(roi_root)
        geometry_root = Path(geometry_root)
        pose_root = Path(pose_root)
        self.audio_feature_root = Path(audio_feature_root)
        self.mouth_alignment_root = (
            Path(mouth_alignment_root) if mouth_alignment_root else None
        )
        self.mouth_projection_root = (
            Path(mouth_projection_root) if mouth_projection_root else None
        )
        if (
            self.mouth_alignment_root is not None
            and self.mouth_projection_root is not None
        ):
            raise ValueError(
                "Use either mouth_alignment_root or mouth_projection_root"
            )
        self.require_mouth_alignment = bool(require_mouth_alignment)
        self.require_mouth_projection = bool(require_mouth_projection)
        if self.require_mouth_alignment and self.require_mouth_projection:
            raise ValueError(
                "Mouth alignment5 and projection63 cannot both be required"
            )
        if self.require_mouth_alignment and self.mouth_alignment_root is None:
            raise ValueError(
                "require_mouth_alignment=True requires mouth_alignment_root"
            )
        if self.require_mouth_projection and self.mouth_projection_root is None:
            raise ValueError(
                "require_mouth_projection=True requires mouth_projection_root"
            )
        if (
            self.mouth_alignment_root is not None
            and not self.mouth_alignment_root.exists()
        ):
            raise FileNotFoundError(
                f"mouth_alignment_root does not exist: {self.mouth_alignment_root}"
            )
        if (
            self.mouth_projection_root is not None
            and not self.mouth_projection_root.exists()
        ):
            raise FileNotFoundError(
                "mouth_projection_root does not exist: "
                f"{self.mouth_projection_root}"
            )
        self.split_name = str(split_name)
        self.audio_spec = audio_spec or AudioWindowSpec()
        self.source_swap_probability = float(np.clip(source_swap_probability, 0.0, 1.0))
        self.min_source_frame_gap = max(1, int(min_source_frame_gap))
        self.source_candidate_count = max(2, int(source_candidate_count))
        self.pose_candidate_fraction = float(np.clip(pose_candidate_fraction, 0.05, 1.0))
        self.reference_count = max(1, int(reference_count))
        self.include_rgb_quality = bool(include_rgb_quality)

        self._audio_path_by_video: dict[str, Path] = {}
        self._audio_speed_path_by_video: dict[str, Path] = {}
        self._alignment_path_by_video: dict[str, Path] = {}
        self._projection_path_by_video: dict[str, Path] = {}
        self._landmark_path_by_video: dict[str, Path] = {}
        self._compact_geometry_path_by_video: dict[str, Path] = {}
        self._compact_pose_path_by_video: dict[str, Path] = {}
        self._alignment_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._projection_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._landmark_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._compact_geometry_cache: OrderedDict[str, np.ndarray] = (
            OrderedDict()
        )
        self._compact_pose_cache: OrderedDict[str, np.ndarray] = (
            OrderedDict()
        )
        self._rgb_quality_cache: OrderedDict[str, np.ndarray | None] = (
            OrderedDict()
        )
        self._audio_cache_limit = 32
        self._frame_cache_limit = 8192
        self._alignment_cache_limit = 32
        if self.mouth_alignment_root is not None:
            for path in sorted(
                self.mouth_alignment_root.rglob("mouth_alignment5.npy")
            ):
                self._alignment_path_by_video[path.parent.name] = path
        if self.mouth_projection_root is not None:
            for path in sorted(
                self.mouth_projection_root.rglob("mouth_projection63.npy")
            ):
                self._projection_path_by_video[path.parent.name] = path
        split_ids = sorted(load_split(Path(split_path), split_name) or ())
        metadata_root = roi_root.parent / "roi_metadata"
        marker_paths = [
            metadata_root
            / f"{clip_id.rsplit('_', 1)[0]}_roi"
            / clip_id
            / "_COMPLETE.json"
            for clip_id in split_ids
        ]
        self.compact_hdtf_index = bool(
            split_ids and marker_paths and all(path.exists() for path in marker_paths)
        )
        if self.compact_hdtf_index:
            eligible_clip_ids: list[str] = []
            for clip_id in split_ids:
                try:
                    audio_path = resolve_wav2vec_feature_path(
                        self.audio_feature_root, clip_id
                    )
                except FileNotFoundError:
                    continue
                alignment_path = self._alignment_path_by_video.get(clip_id)
                projection_path = self._projection_path_by_video.get(clip_id)
                if self.mouth_alignment_root is not None and alignment_path is None:
                    continue
                if self.mouth_projection_root is not None and projection_path is None:
                    continue
                if alignment_path is not None:
                    landmark_path = alignment_path.parent / "lip_landmarks_roi.npy"
                    if not landmark_path.exists():
                        raise FileNotFoundError(
                            f"Missing packed lip landmarks for {clip_id}: "
                            f"{landmark_path}"
                        )
                    alignment_shape = np.load(
                        alignment_path, mmap_mode="r"
                    ).shape
                    landmark_shape = np.load(
                        landmark_path, mmap_mode="r"
                    ).shape
                    if len(alignment_shape) != 2 or alignment_shape[1] != 5:
                        raise ValueError(
                            f"Invalid mouth alignment shape at {alignment_path}: "
                            f"{alignment_shape}"
                        )
                    if (
                        len(landmark_shape) != 3
                        or landmark_shape[1:] != (40, 2)
                        or landmark_shape[0] != alignment_shape[0]
                    ):
                        raise ValueError(
                            f"Invalid packed lip landmark shape at {landmark_path}: "
                            f"{landmark_shape}"
                        )
                    self._landmark_path_by_video[clip_id] = landmark_path
                if projection_path is not None:
                    landmark_path = (
                        projection_path.parent / "lip_landmarks_roi.npy"
                    )
                    if not landmark_path.exists():
                        raise FileNotFoundError(
                            f"Missing packed lip landmarks for {clip_id}: "
                            f"{landmark_path}"
                        )
                    projection_shape = np.load(
                        projection_path, mmap_mode="r"
                    ).shape
                    landmark_shape = np.load(
                        landmark_path, mmap_mode="r"
                    ).shape
                    if (
                        len(projection_shape) != 2
                        or projection_shape[1] != 63
                    ):
                        raise ValueError(
                            f"Invalid mouth projection shape at "
                            f"{projection_path}: {projection_shape}"
                        )
                    clip_marker = (
                        metadata_root
                        / f"{clip_id.rsplit('_', 1)[0]}_roi"
                        / clip_id
                        / "_COMPLETE.json"
                    )
                    marker_payload = json.loads(
                        clip_marker.read_text(encoding="utf-8")
                    )
                    if projection_shape[0] != int(
                        marker_payload.get("frame_count", 0)
                    ):
                        continue
                    if (
                        len(landmark_shape) != 3
                        or landmark_shape[1:] != (40, 2)
                        or landmark_shape[0] != projection_shape[0]
                    ):
                        raise ValueError(
                            f"Invalid packed lip landmark shape at "
                            f"{landmark_path}: {landmark_shape}"
                        )
                    self._landmark_path_by_video[clip_id] = landmark_path
                    compact_geometry_path = (
                        projection_path.parent / "geometry81.npy"
                    )
                    compact_pose_path = projection_path.parent / "pose6.npy"
                    if compact_geometry_path.exists():
                        self._compact_geometry_path_by_video[clip_id] = (
                            compact_geometry_path
                        )
                    if compact_pose_path.exists():
                        self._compact_pose_path_by_video[clip_id] = (
                            compact_pose_path
                        )
                self._audio_path_by_video[clip_id] = audio_path
                relative_audio = audio_path.relative_to(self.audio_feature_root)
                speed_name = relative_audio.name.replace(
                    "_c.npy", "_speed.npz"
                )
                self._audio_speed_path_by_video[clip_id] = (
                    self.audio_feature_root.parent
                    / "features_layer6_speed"
                    / relative_audio.parent
                    / speed_name
                )
                eligible_clip_ids.append(clip_id)
            compact_items = HDTFCompactItems(
                roi_root=roi_root,
                geometry_root=geometry_root,
                pose_root=pose_root,
                metadata_root=metadata_root,
                compact_metadata_root=self.mouth_projection_root,
                clip_ids=eligible_clip_ids,
            )
            self.base = HDTFCompactRoiBase(compact_items, image_size)
            sample_count = len(compact_items)
            if max_samples > 0:
                sample_count = min(sample_count, int(max_samples))
            self.indices: Sequence[int] = range(sample_count)
            self.by_video: dict[str, Sequence[int]] = dict(
                compact_items.by_video
            )
            self._identity_ranges = compact_items.by_identity
            self.by_identity: dict[str, Sequence[int]] = {}
        else:
            self.base = PoseAwareRoiDataset(
                roi_root=roi_root,
                geometry_root=geometry_root,
                pose_root=pose_root,
                split_path=split_path,
                split_name=split_name,
                image_size=image_size,
                allow_missing_pose=allow_missing_pose,
                max_samples=0,
                include_color_lip_masks=False,
                include_geometry_lip_masks=False,
                include_reference_geometry=False,
            )
            available_indices: list[int] = []
            for base_idx, item in enumerate(self.base.items):
                try:
                    audio_path = resolve_wav2vec_feature_path(
                        self.audio_feature_root, item.video_id
                    )
                except FileNotFoundError:
                    continue
                if self.mouth_alignment_root is not None:
                    alignment_path = self._alignment_path_by_video.get(
                        item.video_id
                    )
                    if alignment_path is None:
                        continue
                    sequence = self._alignment_sequence(item.video_id)
                    if item.frame_idx < 0 or item.frame_idx >= len(sequence):
                        continue
                if self.mouth_projection_root is not None:
                    projection_path = self._projection_path_by_video.get(
                        item.video_id
                    )
                    if projection_path is None:
                        continue
                    sequence = self._projection_sequence(item.video_id)
                    if item.frame_idx < 0 or item.frame_idx >= len(sequence):
                        continue
                self._audio_path_by_video[item.video_id] = audio_path
                available_indices.append(base_idx)
            if max_samples > 0:
                available_indices = available_indices[: int(max_samples)]
            self.indices = available_indices
            self.by_video = {}
            self.by_identity = {}
            self._identity_ranges: dict[str, list[range]] = {}
            for base_idx in self.indices:
                video_id = self.base.items[base_idx].video_id
                identity = video_id.split("_", 1)[0].upper()
                self.by_video.setdefault(video_id, []).append(base_idx)
                self.by_identity.setdefault(identity, []).append(base_idx)
        if not self.indices:
            raise RuntimeError(
                "No ROI/geometry/pose samples with matching wav2vec features "
                "and requested mouth placement metadata were found. "
                f"audio_feature_root={self.audio_feature_root}, "
                f"mouth_alignment_root={self.mouth_alignment_root}, "
                f"mouth_projection_root={self.mouth_projection_root}, "
                f"split={split_name}"
            )

        self._audio_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._speed_cache: dict[str, tuple[np.ndarray, float]] = {}
        self._geometry_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._pose_cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self.indices)

    def _geometry(self, base_idx: int) -> np.ndarray:
        item = self.base.items[base_idx]
        compact_path = self._compact_geometry_path_by_video.get(
            item.video_id
        )
        if compact_path is not None:
            sequence = self._compact_geometry_cache.pop(
                item.video_id,
                None,
            )
            if sequence is None:
                sequence = np.load(compact_path, mmap_mode="r")
            self._compact_geometry_cache[item.video_id] = sequence
            if (
                len(self._compact_geometry_cache)
                > self._alignment_cache_limit
            ):
                self._compact_geometry_cache.popitem(last=False)
            return np.asarray(
                sequence[item.frame_idx],
                dtype=np.float32,
            ).copy()
        cached = self._geometry_cache.pop(base_idx, None)
        if cached is None:
            cached = load_geometry81(item.geometry_path)
        self._geometry_cache[base_idx] = cached
        if len(self._geometry_cache) > self._frame_cache_limit:
            self._geometry_cache.popitem(last=False)
        return cached

    def _pose(self, base_idx: int) -> np.ndarray:
        item = self.base.items[base_idx]
        compact_path = self._compact_pose_path_by_video.get(item.video_id)
        if compact_path is not None:
            sequence = self._compact_pose_cache.pop(
                item.video_id,
                None,
            )
            if sequence is None:
                sequence = np.load(compact_path, mmap_mode="r")
            self._compact_pose_cache[item.video_id] = sequence
            if (
                len(self._compact_pose_cache)
                > self._alignment_cache_limit
            ):
                self._compact_pose_cache.popitem(last=False)
            return np.asarray(
                sequence[item.frame_idx],
                dtype=np.float32,
            ).copy()
        cached = self._pose_cache.pop(base_idx, None)
        if cached is None:
            path = item.pose_path
            cached = load_pose6(path) if path is not None else NEUTRAL_POSE6.copy()
            cached = cached.astype(np.float32)
        self._pose_cache[base_idx] = cached
        if len(self._pose_cache) > self._frame_cache_limit:
            self._pose_cache.popitem(last=False)
        return cached

    def _alignment_sequence(self, video_id: str) -> np.ndarray:
        cached = self._alignment_cache.pop(video_id, None)
        if cached is None:
            path = self._alignment_path_by_video[video_id]
            cached = np.load(path, mmap_mode="r")
            if cached.ndim != 2 or cached.shape[1] != 5:
                raise ValueError(
                    f"Expected mouth alignment sequence [T, 5] at {path}, "
                    f"got {cached.shape}"
                )
            if (
                not np.isfinite(cached).all()
                or np.any(cached[:, 2] <= 0)
            ):
                raise ValueError(f"Invalid mouth alignment values at {path}")
        self._alignment_cache[video_id] = cached
        if len(self._alignment_cache) > self._alignment_cache_limit:
            self._alignment_cache.popitem(last=False)
        return cached

    def _mouth_alignment(self, base_idx: int) -> np.ndarray:
        item = self.base.items[base_idx]
        return np.asarray(
            self._alignment_sequence(item.video_id)[item.frame_idx],
            dtype=np.float32,
        ).copy()

    def _projection_sequence(self, video_id: str) -> np.ndarray:
        cached = self._projection_cache.pop(video_id, None)
        if cached is None:
            path = self._projection_path_by_video[video_id]
            cached = np.load(path, mmap_mode="r")
            if cached.ndim != 2 or cached.shape[1] != 63:
                raise ValueError(
                    f"Expected mouth projection sequence [T, 63] at {path}, "
                    f"got {cached.shape}"
                )
            if not np.isfinite(cached).all():
                raise ValueError(f"Invalid mouth projection values at {path}")
        self._projection_cache[video_id] = cached
        if len(self._projection_cache) > self._alignment_cache_limit:
            self._projection_cache.popitem(last=False)
        return cached

    def _mouth_projection(self, base_idx: int) -> np.ndarray:
        item = self.base.items[base_idx]
        return np.asarray(
            self._projection_sequence(item.video_id)[item.frame_idx],
            dtype=np.float32,
        ).copy()

    def _rgb_quality_sequence(self, video_id: str) -> np.ndarray | None:
        if video_id in self._rgb_quality_cache:
            cached = self._rgb_quality_cache.pop(video_id)
        else:
            cached = None
            projection_path = self._projection_path_by_video.get(video_id)
            metadata_dir = projection_path.parent if projection_path else None
            if metadata_dir is not None:
                affine_path = metadata_dir / "original_to_roi_affine.npy"
                landmark_path = metadata_dir / "lip_landmarks_roi.npy"
                if affine_path.exists() and landmark_path.exists():
                    affines = np.load(affine_path, mmap_mode="r")
                    landmarks = np.load(landmark_path, mmap_mode="r")
                    if (
                        affines.ndim == 3
                        and affines.shape[1:] == (2, 3)
                        and landmarks.ndim == 3
                        and landmarks.shape[1:] == (40, 2)
                        and len(affines) == len(landmarks)
                    ):
                        linear = np.asarray(affines[:, :, :2], dtype=np.float32)
                        determinants = np.linalg.det(linear)
                        scale = np.sqrt(np.maximum(np.abs(determinants), 1e-8))
                        lip_width_roi = np.ptp(
                            np.asarray(landmarks[:, :, 0], dtype=np.float32),
                            axis=1,
                        )
                        lip_height_roi = np.ptp(
                            np.asarray(landmarks[:, :, 1], dtype=np.float32),
                            axis=1,
                        )
                        native_width = lip_width_roi / scale
                        native_height = lip_height_roi / scale
                        cached = np.stack(
                            [scale, native_width, native_height],
                            axis=1,
                        ).astype(np.float32)
        self._rgb_quality_cache[video_id] = cached
        if len(self._rgb_quality_cache) > self._alignment_cache_limit:
            self._rgb_quality_cache.popitem(last=False)
        return cached

    def _rgb_quality(self, base_idx: int) -> np.ndarray:
        item = self.base.items[base_idx]
        sequence = self._rgb_quality_sequence(item.video_id)
        if sequence is None or item.frame_idx >= len(sequence):
            return np.asarray([1.0, 192.0, 192.0], dtype=np.float32)
        return np.asarray(sequence[item.frame_idx], dtype=np.float32).copy()

    def _landmark_sequence(self, video_id: str) -> np.ndarray:
        cached = self._landmark_cache.pop(video_id, None)
        if cached is None:
            path = self._landmark_path_by_video[video_id]
            cached = np.load(path, mmap_mode="r")
            if cached.ndim != 3 or cached.shape[1:] != (40, 2):
                raise ValueError(
                    f"Expected packed lip landmarks [T, 40, 2] at {path}, "
                    f"got {cached.shape}"
                )
        self._landmark_cache[video_id] = cached
        if len(self._landmark_cache) > self._alignment_cache_limit:
            self._landmark_cache.popitem(last=False)
        return cached

    @staticmethod
    def _canonicalize_landmarks(
        points: np.ndarray, alignment: np.ndarray
    ) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        alignment = np.asarray(alignment, dtype=np.float32)
        center = alignment[..., None, :2]
        scale = np.maximum(
            np.abs(alignment[..., None, 2:3]), 1e-6
        )
        sine = alignment[..., 3:4]
        cosine = alignment[..., 4:5]
        norm = np.maximum(np.sqrt(sine**2 + cosine**2), 1e-6)
        sine = (sine / norm)[..., None, :]
        cosine = (cosine / norm)[..., None, :]
        centered = points - center
        x = (centered[..., 0:1] * cosine + centered[..., 1:2] * sine) / scale
        y = (-centered[..., 0:1] * sine + centered[..., 1:2] * cosine) / scale
        return np.concatenate([x, y], axis=-1)

    def _choose_compact_source_by_metadata(
        self,
        target_idx: int,
        candidates: Sequence[int],
    ) -> int:
        target_item = self.base.items[target_idx]
        video_range = self.by_video[target_item.video_id]
        if not isinstance(video_range, range):
            raise TypeError("Compact HDTF video index must be a range.")
        candidate_frames = np.asarray(
            [candidate - video_range.start for candidate in candidates],
            dtype=np.int64,
        )
        alignments = self._alignment_sequence(target_item.video_id)
        landmarks = self._landmark_sequence(target_item.video_id)
        target_alignment = np.asarray(
            alignments[target_item.frame_idx], dtype=np.float32
        )
        candidate_alignments = np.asarray(
            alignments[candidate_frames], dtype=np.float32
        )
        target_canonical = self._canonicalize_landmarks(
            np.asarray(landmarks[target_item.frame_idx], dtype=np.float32),
            target_alignment,
        )
        candidate_canonical = self._canonicalize_landmarks(
            np.asarray(landmarks[candidate_frames], dtype=np.float32),
            candidate_alignments,
        )

        center_distance = np.mean(
            np.abs(candidate_alignments[:, :2] - target_alignment[None, :2]),
            axis=1,
        ) / float(max(1, self.base.image_size))
        scale_distance = np.abs(
            np.log(
                np.maximum(candidate_alignments[:, 2], 1e-6)
                / max(float(target_alignment[2]), 1e-6)
            )
        )
        target_rotation = target_alignment[3:5] / max(
            float(np.linalg.norm(target_alignment[3:5])), 1e-6
        )
        candidate_rotation = candidate_alignments[:, 3:5] / np.maximum(
            np.linalg.norm(
                candidate_alignments[:, 3:5], axis=1, keepdims=True
            ),
            1e-6,
        )
        rotation_distance = 1.0 - np.sum(
            candidate_rotation * target_rotation[None], axis=1
        )
        pose_distance = (
            center_distance + 0.5 * scale_distance + 0.5 * rotation_distance
        )
        mouth_distance = np.mean(
            np.abs(candidate_canonical - target_canonical[None]), axis=(1, 2)
        )
        order = np.argsort(pose_distance)
        pose_matched_count = max(
            1, int(np.ceil(len(order) * self.pose_candidate_fraction))
        )
        matched = order[:pose_matched_count]
        selected = int(matched[np.argmax(mouth_distance[matched])])
        return int(candidates[selected])

    def _audio(self, video_id: str) -> tuple[np.ndarray, tuple[np.ndarray, float]]:
        features = self._audio_cache.pop(video_id, None)
        if features is None:
            feature_path = self._audio_path_by_video[video_id]
            features = np.load(feature_path, mmap_mode="r")
            if (
                features.ndim != 2
                or features.shape[1] != self.audio_spec.feature_dim
                or len(features) == 0
            ):
                raise ValueError(
                    f"Expected wav2vec features [T, {self.audio_spec.feature_dim}] "
                    f"at {feature_path}, got {features.shape}"
                )
        self._audio_cache[video_id] = features
        if len(self._audio_cache) > self._audio_cache_limit:
            self._audio_cache.popitem(last=False)
        speed_stats = self._speed_cache.get(video_id)
        if speed_stats is None:
            speed_path = self._audio_speed_path_by_video.get(video_id)
            if speed_path is not None and speed_path.exists():
                with np.load(speed_path) as payload:
                    diff_norms = np.asarray(
                        payload["diff_norms"], dtype=np.float32
                    )
                    median = float(np.asarray(payload["median"]).reshape(-1)[0])
                speed_stats = (diff_norms, median)
            else:
                speed_stats = compute_speed_stats(features)
            self._speed_cache[video_id] = speed_stats
        return features, speed_stats

    def _candidate_subset(
        self, candidates: Sequence[int]
    ) -> list[int]:
        if len(candidates) <= self.source_candidate_count:
            return list(candidates)
        if self.split_name == "train":
            return random.sample(candidates, self.source_candidate_count)
        positions = np.linspace(
            0, len(candidates) - 1, self.source_candidate_count
        )
        return [candidates[int(round(position))] for position in positions]

    def _range_candidate_subset(
        self,
        candidates: range,
        target_idx: int,
        minimum_gap: int,
    ) -> list[int]:
        left = range(
            candidates.start,
            max(candidates.start, target_idx - minimum_gap + 1),
        )
        right = range(
            min(candidates.stop, target_idx + minimum_gap),
            candidates.stop,
        )
        total = len(left) + len(right)
        if total <= 0:
            return []
        count = min(total, self.source_candidate_count)
        if self.split_name == "train":
            positions = random.sample(range(total), count)
        else:
            positions = np.linspace(0, total - 1, count, dtype=np.int64).tolist()
        output: list[int] = []
        for position in positions:
            if position < len(left):
                output.append(left[position])
            else:
                output.append(right[position - len(left)])
        return output

    def _identity_fallback_candidates(
        self, identity: str, excluded: set[int]
    ) -> list[int]:
        if not self.compact_hdtf_index:
            return [
                candidate_idx
                for candidate_idx in self.by_identity.get(identity, [])
                if candidate_idx not in excluded
            ]
        ranges = self._identity_ranges.get(identity, [])
        candidates: list[int] = []
        for values in ranges:
            if not values:
                continue
            if self.split_name == "train":
                candidate = random.randrange(values.start, values.stop)
            else:
                candidate = values.start + len(values) // 2
            if candidate not in excluded:
                candidates.append(candidate)
        return candidates

    def _choose_source_index(self, target_idx: int) -> int:
        target_item = self.base.items[target_idx]
        use_swap = (
            random.random() < self.source_swap_probability
            if self.split_name == "train"
            else self.source_swap_probability > 0.0
        )
        if not use_swap:
            return target_idx

        video_candidates = self.by_video.get(target_item.video_id, [])
        if isinstance(video_candidates, range):
            candidates = self._range_candidate_subset(
                video_candidates,
                target_idx,
                self.min_source_frame_gap,
            )
        else:
            candidates = [
                candidate_idx
                for candidate_idx in video_candidates
                if abs(
                    self.base.items[candidate_idx].frame_idx
                    - target_item.frame_idx
                )
                >= self.min_source_frame_gap
            ]
            candidates = self._candidate_subset(candidates)
        if not candidates:
            if isinstance(video_candidates, range):
                candidates = self._range_candidate_subset(
                    video_candidates, target_idx, 1
                )
            else:
                candidates = [
                    candidate_idx
                    for candidate_idx in video_candidates
                    if candidate_idx != target_idx
                ]
                candidates = self._candidate_subset(candidates)
        if not candidates:
            identity = target_item.video_id.split("_", 1)[0].upper()
            candidates = self._identity_fallback_candidates(
                identity, {target_idx}
            )
        if not candidates:
            return target_idx
        if self.compact_hdtf_index and self.mouth_alignment_root is not None:
            return self._choose_compact_source_by_metadata(
                target_idx, candidates
            )

        target_geometry = self._geometry(target_idx)
        target_pose = self._pose(target_idx)
        scored: list[tuple[float, float, int]] = []
        for candidate_idx in candidates:
            geometry = self._geometry(candidate_idx)
            pose = self._pose(candidate_idx)
            pose_distance = float(np.mean(np.abs(target_pose[:6] - pose[:6])))
            mouth_distance = float(np.mean(np.abs(target_geometry[:80] - geometry[:80])))
            mouth_distance += 0.15 * float(abs(target_geometry[80] - geometry[80]))
            scored.append((pose_distance, mouth_distance, candidate_idx))

        scored.sort(key=lambda row: row[0])
        pose_matched_count = max(1, int(np.ceil(len(scored) * self.pose_candidate_fraction)))
        pose_matched = scored[:pose_matched_count]
        return max(pose_matched, key=lambda row: row[1])[2]

    def _choose_reference_indices(
        self,
        target_idx: int,
        source_idx: int,
    ) -> list[int]:
        item = self.base.items[target_idx]
        video_candidates = self.by_video.get(item.video_id, [target_idx])
        excluded = {target_idx, source_idx}
        if isinstance(video_candidates, range):
            available_count = len(video_candidates) - sum(
                int(index in video_candidates)
                for index in excluded
            )
            sample_count = min(self.reference_count, max(0, available_count))
            candidates = []
            if sample_count > 0 and self.split_name == "train":
                while len(candidates) < sample_count:
                    candidate = random.randrange(
                        video_candidates.start,
                        video_candidates.stop,
                    )
                    if candidate not in excluded and candidate not in candidates:
                        candidates.append(candidate)
            elif sample_count > 0:
                positions = np.linspace(
                    video_candidates.start,
                    video_candidates.stop - 1,
                    sample_count + len(excluded) + 2,
                    dtype=np.int64,
                )
                candidates = [
                    int(candidate)
                    for candidate in positions
                    if candidate not in excluded
                ][:sample_count]
        else:
            candidates = [
                candidate_idx
                for candidate_idx in video_candidates
                if candidate_idx not in excluded
            ]
            if self.split_name == "train":
                random.shuffle(candidates)
            else:
                candidates = [
                    candidates[index]
                    for index in np.linspace(
                        0,
                        len(candidates) - 1,
                        min(self.reference_count, len(candidates)),
                        dtype=np.int64,
                    )
                ] if candidates else []
            candidates = candidates[: self.reference_count]
        if not candidates:
            identity = item.video_id.split("_", 1)[0].upper()
            candidates = self._identity_fallback_candidates(
                identity, excluded
            )
        if not candidates:
            candidates = [source_idx]
        repeatable = list(candidates)
        while len(candidates) < self.reference_count:
            candidates.append(
                repeatable[
                    (len(candidates) - len(repeatable)) % len(repeatable)
                ]
            )
        return candidates[: self.reference_count]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        target_idx = self.indices[idx]
        source_idx = self._choose_source_index(target_idx)
        reference_indices = self._choose_reference_indices(
            target_idx,
            source_idx,
        )
        target_item = self.base.items[target_idx]
        source_item = self.base.items[source_idx]
        reference_items = [
            self.base.items[reference_idx]
            for reference_idx in reference_indices
        ]

        geometry = self._geometry(target_idx)
        pose = self._pose(target_idx)
        features, speed_stats = self._audio(target_item.video_id)
        audio_window, audio_center_idx = build_wav2vec_window(
            features,
            target_item.frame_idx,
            self.audio_spec,
            speed_stats=speed_stats,
        )
        sample = {
            "source": load_image_tensor(source_item.roi_path, self.base.image_size),
            "reference": torch.stack(
                [
                    load_image_tensor(
                        reference_item.roi_path,
                        self.base.image_size,
                    )
                    for reference_item in reference_items
                ]
            ),
            "target": load_image_tensor(target_item.roi_path, self.base.image_size),
            "geometry": torch.from_numpy(geometry),
            "pose": torch.from_numpy(pose),
            "source_geometry": torch.from_numpy(self._geometry(source_idx)),
            "source_pose": torch.from_numpy(self._pose(source_idx)),
            "audio_window": torch.from_numpy(audio_window),
            "video_id": target_item.video_id,
            "frame_idx": target_item.frame_idx,
            "source_frame_idx": source_item.frame_idx,
            "reference_frame_idx": torch.as_tensor(
                [
                    reference_item.frame_idx
                    for reference_item in reference_items
                ],
                dtype=torch.int64,
            ),
            "audio_center_idx": audio_center_idx,
            "audio_feature_path": str(self._audio_path_by_video[target_item.video_id]),
            "source_path": str(source_item.roi_path),
            "reference_path": [
                str(reference_item.roi_path)
                for reference_item in reference_items
            ],
            "target_path": str(target_item.roi_path),
        }
        if self.mouth_alignment_root is not None:
            sample["mouth_alignment5"] = torch.from_numpy(
                self._mouth_alignment(target_idx)
            )
            sample["mouth_alignment_path"] = str(
                self._alignment_path_by_video[target_item.video_id]
            )
        if self.mouth_projection_root is not None:
            sample["mouth_projection63"] = torch.from_numpy(
                self._mouth_projection(target_idx)
            )
            sample["mouth_projection_path"] = str(
                self._projection_path_by_video[target_item.video_id]
            )
        if self.include_rgb_quality:
            quality = self._rgb_quality(target_idx)
            sample["rgb_resize_scale"] = float(quality[0])
            sample["rgb_native_lip_width"] = float(quality[1])
            sample["rgb_native_lip_height"] = float(quality[2])
        return sample


class AudioConditionedRoiClipDataset(PoseAwareRoiClipDataset):
    """Stable SyncNet clips augmented with source-swapped ROI and wav2vec windows."""

    def __init__(
        self,
        roi_root: str | Path,
        geometry_root: str | Path,
        pose_root: str | Path,
        audio_feature_root: str | Path,
        split_path: str | Path,
        split_name: str,
        face_root: str | Path,
        roi_metadata_root: str | Path,
        audio_root: str | Path,
        audio_mel_cache_dir: str | Path,
        mouth_alignment_root: str | Path | None = None,
        mouth_projection_root: str | Path | None = None,
        image_size: int = 192,
        sync_face_size: int = 256,
        num_frames: int = 16,
        source_fps: float = 29.97,
        sync_fps: float = 25.0,
        clip_stride: int = 8,
        allow_missing_pose: bool = False,
        max_samples: int = 0,
        audio_spec: AudioWindowSpec | None = None,
        source_swap_probability: float = 1.0,
        min_source_frame_gap: int = 8,
        source_candidate_count: int = 24,
        pose_candidate_fraction: float = 0.5,
        reference_count: int = 5,
        require_mouth_alignment: bool = False,
        require_mouth_projection: bool = False,
    ) -> None:
        super().__init__(
            roi_root=roi_root,
            geometry_root=geometry_root,
            pose_root=pose_root,
            split_path=split_path,
            split_name=split_name,
            face_root=face_root,
            roi_metadata_root=roi_metadata_root,
            audio_root=audio_root,
            audio_mel_cache_dir=audio_mel_cache_dir,
            image_size=image_size,
            sync_face_size=sync_face_size,
            num_frames=num_frames,
            source_fps=source_fps,
            sync_fps=sync_fps,
            clip_stride=clip_stride,
            allow_missing_pose=allow_missing_pose,
            max_samples=max_samples,
        )
        self.audio_pairs = AudioConditionedRoiDataset(
            roi_root=roi_root,
            geometry_root=geometry_root,
            pose_root=pose_root,
            audio_feature_root=audio_feature_root,
            mouth_alignment_root=mouth_alignment_root,
            mouth_projection_root=mouth_projection_root,
            split_path=split_path,
            split_name=split_name,
            image_size=image_size,
            allow_missing_pose=allow_missing_pose,
            max_samples=0,
            audio_spec=audio_spec,
            source_swap_probability=source_swap_probability,
            min_source_frame_gap=min_source_frame_gap,
            source_candidate_count=source_candidate_count,
            pose_candidate_fraction=pose_candidate_fraction,
            reference_count=reference_count,
            require_mouth_alignment=require_mouth_alignment,
            require_mouth_projection=require_mouth_projection,
        )
        available_pair_indices = set(self.audio_pairs.indices)
        self._pair_index_by_key = {
            (item.video_id, item.frame_idx): base_idx
            for base_idx, item in enumerate(self.audio_pairs.base.items)
            if base_idx in available_pair_indices
        }
        self.clips = [
            clip
            for clip in self.clips
            if all(
                (
                    self.base.items[item_idx].video_id,
                    self.base.items[item_idx].frame_idx,
                )
                in self._pair_index_by_key
                for item_idx in clip.item_indices
            )
        ]
        if not self.clips:
            raise RuntimeError(
                "No Stable SyncNet clips have matching wav2vec layer-6 features."
            )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = super().__getitem__(idx)
        clip = self.clips[idx]
        sources: list[torch.Tensor] = []
        references: list[torch.Tensor] = []
        audio_windows: list[torch.Tensor] = []
        source_frame_indices: list[int] = []
        reference_frame_indices: list[torch.Tensor] = []
        audio_center_indices: list[int] = []
        mouth_alignments: list[torch.Tensor] = []
        mouth_projections: list[torch.Tensor] = []

        for clip_item_idx in clip.item_indices:
            item = self.base.items[clip_item_idx]
            pair_target_idx = self._pair_index_by_key[(item.video_id, item.frame_idx)]
            source_idx = self.audio_pairs._choose_source_index(pair_target_idx)
            source_item = self.audio_pairs.base.items[source_idx]
            reference_indices = self.audio_pairs._choose_reference_indices(
                pair_target_idx,
                source_idx,
            )
            reference_frame_indices.append(
                torch.as_tensor(
                    [
                        self.audio_pairs.base.items[
                            reference_idx
                        ].frame_idx
                        for reference_idx in reference_indices
                    ],
                    dtype=torch.int64,
                )
            )
            features, speed_stats = self.audio_pairs._audio(item.video_id)
            audio_window, audio_center_idx = build_wav2vec_window(
                features,
                item.frame_idx,
                self.audio_pairs.audio_spec,
                speed_stats=speed_stats,
            )
            sources.append(
                load_image_tensor(source_item.roi_path, self.base.image_size)
            )
            references.append(
                torch.stack(
                    [
                        load_image_tensor(
                            self.audio_pairs.base.items[
                                reference_idx
                            ].roi_path,
                            self.base.image_size,
                        )
                        for reference_idx in reference_indices
                    ]
                )
            )
            audio_windows.append(torch.from_numpy(audio_window))
            if self.audio_pairs.mouth_alignment_root is not None:
                mouth_alignments.append(
                    torch.from_numpy(
                        self.audio_pairs._mouth_alignment(pair_target_idx)
                    )
                )
            if self.audio_pairs.mouth_projection_root is not None:
                mouth_projections.append(
                    torch.from_numpy(
                        self.audio_pairs._mouth_projection(pair_target_idx)
                    )
                )
            source_frame_indices.append(source_item.frame_idx)
            audio_center_indices.append(audio_center_idx)

        sample["source"] = torch.stack(sources)
        sample["reference"] = torch.stack(references)
        sample["audio_window"] = torch.stack(audio_windows)
        sample["source_frame_idx"] = torch.tensor(
            source_frame_indices,
            dtype=torch.int64,
        )
        sample["reference_frame_idx"] = torch.stack(
            reference_frame_indices
        )
        sample["audio_center_idx"] = torch.tensor(
            audio_center_indices,
            dtype=torch.int64,
        )
        if mouth_alignments:
            sample["mouth_alignment5"] = torch.stack(mouth_alignments)
        if mouth_projections:
            sample["mouth_projection63"] = torch.stack(mouth_projections)
        return sample
