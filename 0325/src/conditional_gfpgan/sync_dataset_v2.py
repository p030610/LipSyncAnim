from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from pose_aware_roi_generator.audio_conditioning import (
    AudioWindowSpec,
    build_wav2vec_window,
    load_wav2vec_features,
    resolve_wav2vec_feature_path,
)
from pose_aware_roi_generator.dataset import _latentsync_melspectrogram
from stage1_0319.audio_windows import compute_speed_stats


class ConditionalGFPGANSyncClipDataset(Dataset):
    """Fast compact HDTF 16-frame loader for Stable SyncNet supervision."""

    num_frames = 16
    source_fps = 25.0

    def __init__(
        self,
        probe_root: str | Path,
        hdtf_root: str | Path,
        split_name: str,
        max_samples: int = 0,
        clip_stride: int = 8,
        audio_spec: AudioWindowSpec | None = None,
        seed: int = 42,
    ) -> None:
        self.probe_root = Path(probe_root)
        self.hdtf_root = Path(hdtf_root)
        self.audio_spec = audio_spec or AudioWindowSpec(
            video_to_audio_scale=2.0,
            contexts=(1, 2, 3),
            speed_aware=True,
        )
        split_payload = json.loads(
            (self.probe_root / "splits" / "hdtf_identity_split_v1.json").read_text(
                encoding="utf-8"
            )
        )
        clip_ids = split_payload.get(split_name, [])
        fixed_index_path = (
            self.hdtf_root
            / "cache"
            / f"conditional_gfpgan_sync_index_{split_name}.json"
        )
        fixed_candidates = None
        if fixed_index_path.exists():
            fixed_payload = json.loads(fixed_index_path.read_text(encoding="utf-8"))
            fixed_candidates = [
                (str(row["video_id"]), int(row["start"]))
                for row in fixed_payload.get("clips", [])
            ]
            fixed_clip_ids = {video_id for video_id, _ in fixed_candidates}
            clip_ids = [clip_id for clip_id in clip_ids if clip_id in fixed_clip_ids]
        self.paths: dict[str, dict[str, Path]] = {}
        candidates: list[tuple[str, int]] = []
        for clip_id in clip_ids:
            identity = clip_id.rsplit("_", 1)[0]
            compact = (
                self.probe_root
                / "processed"
                / "roi_metadata_frontal2d_v2"
                / f"{identity}_roi"
                / clip_id
            )
            legacy = (
                self.hdtf_root
                / "processed"
                / "roi_metadata"
                / f"{identity}_roi"
                / clip_id
            )
            paths = {
                "geometry": compact / "geometry81.npy",
                "pose": compact / "pose6.npy",
                "projection": compact / "mouth_projection63.npy",
                "boxes": legacy / "lip_rois.npy",
                "faces": self.hdtf_root / "processed" / "facial" / clip_id,
                "audio": self.hdtf_root / "raw" / "audio" / f"{identity}_16khz" / f"{clip_id}.wav",
            }
            if not all(path.exists() for path in paths.values()):
                continue
            frame_count = min(
                np.load(paths["geometry"], mmap_mode="r").shape[0],
                np.load(paths["pose"], mmap_mode="r").shape[0],
                np.load(paths["projection"], mmap_mode="r").shape[0],
                np.load(paths["boxes"], mmap_mode="r").shape[0],
            )
            if frame_count < self.num_frames:
                continue
            self.paths[clip_id] = paths
            if fixed_candidates is None:
                candidates.extend(
                    (clip_id, start)
                    for start in range(
                        0,
                        frame_count - self.num_frames + 1,
                        max(1, clip_stride),
                    )
                )
        if fixed_candidates is not None:
            candidates = [
                (video_id, start)
                for video_id, start in fixed_candidates
                if video_id in self.paths
            ]
        elif max_samples > 0 and len(candidates) > max_samples:
            rng = np.random.default_rng(seed)
            selected = np.sort(rng.choice(len(candidates), max_samples, replace=False))
            candidates = [candidates[int(index)] for index in selected]
        if not candidates:
            raise RuntimeError(f"No compact 16-frame clips found for split={split_name}")
        self.clips = candidates
        self._array_cache: OrderedDict[str, tuple[np.ndarray, ...]] = OrderedDict()
        self._audio_cache: OrderedDict[str, tuple[np.ndarray, tuple[np.ndarray, float]]] = OrderedDict()
        self._mel_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.mel_cache_dir = self.hdtf_root / "cache" / "latentsync_mel"
        self.mel_cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.clips)

    def _arrays(self, video_id: str) -> tuple[np.ndarray, ...]:
        cached = self._array_cache.pop(video_id, None)
        if cached is None:
            paths = self.paths[video_id]
            cached = tuple(
                np.load(paths[name], mmap_mode="r")
                for name in ("geometry", "pose", "projection", "boxes")
            )
        self._array_cache[video_id] = cached
        while len(self._array_cache) > 8:
            self._array_cache.popitem(last=False)
        return cached

    def _audio(self, video_id: str) -> tuple[np.ndarray, tuple[np.ndarray, float]]:
        cached = self._audio_cache.pop(video_id, None)
        if cached is None:
            path = resolve_wav2vec_feature_path(
                self.probe_root / "processed" / "features_layer6", video_id
            )
            features = load_wav2vec_features(path, self.audio_spec.feature_dim)
            cached = (features, compute_speed_stats(features))
        self._audio_cache[video_id] = cached
        while len(self._audio_cache) > 8:
            self._audio_cache.popitem(last=False)
        return cached

    def _mel(self, video_id: str) -> torch.Tensor:
        cached = self._mel_cache.pop(video_id, None)
        if cached is None:
            cache_path = self.mel_cache_dir / f"{video_id}_mel.pt"
            if cache_path.exists():
                cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            else:
                cached = _latentsync_melspectrogram(self.paths[video_id]["audio"])
                temporary = cache_path.with_suffix(f".{os.getpid()}.tmp")
                torch.save(cached, temporary)
                os.replace(temporary, cache_path)
        self._mel_cache[video_id] = cached
        while len(self._mel_cache) > 8:
            self._mel_cache.popitem(last=False)
        return cached

    @staticmethod
    def _face(path: Path) -> torch.Tensor:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)

    def __getitem__(self, index: int):
        video_id, start = self.clips[index]
        geometry, pose, projection, boxes = self._arrays(video_id)
        features, speed_stats = self._audio(video_id)
        frame_indices = np.arange(start, start + self.num_frames, dtype=np.int64)
        faces = []
        boxes_xyxy = []
        audio_windows = []
        for frame_idx in frame_indices:
            stem = f"{video_id}_f{int(frame_idx):06d}.jpg"
            faces.append(self._face(self.paths[video_id]["faces"] / stem))
            x, y, width, height = [float(value) for value in boxes[frame_idx]]
            boxes_xyxy.append(
                torch.tensor(
                    [x * 0.5, y * 0.5, (x + width) * 0.5, (y + height) * 0.5],
                    dtype=torch.int64,
                )
            )
            window, _ = build_wav2vec_window(
                features,
                int(frame_idx),
                self.audio_spec,
                speed_stats=speed_stats,
            )
            audio_windows.append(torch.from_numpy(window))
        mel = self._mel(video_id)
        mel_start = int(80.0 * (float(start) / self.source_fps))
        mel_length = int(np.ceil(self.num_frames / 5.0 * 16.0))
        mel_window = mel[:, mel_start : mel_start + mel_length]
        if mel_window.shape[1] < mel_length:
            mel_window = torch.cat(
                [
                    mel_window,
                    torch.full(
                        (mel_window.shape[0], mel_length - mel_window.shape[1]),
                        -4.0,
                        dtype=mel_window.dtype,
                    ),
                ],
                dim=1,
            )
        return {
            "target_face": torch.stack(faces),
            "roi_box_xyxy": torch.stack(boxes_xyxy),
            "geometry81": torch.from_numpy(np.asarray(geometry[frame_indices], dtype=np.float32).copy()),
            "pose6": torch.from_numpy(np.asarray(pose[frame_indices, :6], dtype=np.float32).copy()),
            "projection63": torch.from_numpy(np.asarray(projection[frame_indices], dtype=np.float32).copy()),
            "audio_window": torch.stack(audio_windows),
            "mel": mel_window.unsqueeze(0).contiguous(),
            "video_id": video_id,
            "frame_idx": torch.from_numpy(frame_indices),
        }


__all__ = ["ConditionalGFPGANSyncClipDataset"]
