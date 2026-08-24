from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import Config

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class TeethSample:
    audio_window_seq: torch.Tensor
    geometry: torch.Tensor
    label: torch.Tensor
    video_id: str
    frame_idx: int


@dataclass
class TeethBatch:
    audio_window_seq: torch.Tensor
    geometry: torch.Tensor
    label: torch.Tensor
    video_ids: list[str]
    frame_idx: torch.Tensor


class TeethDataset(Dataset):
    def __init__(self, cfg: Config, split_name: str):
        self.cfg = cfg
        self.split_name = split_name
        self.audio_root = self._resolve_root(cfg.data.audio_root, [PROJECT_ROOT / "data/processed/features_layer6"])
        self.label_root = self._resolve_root(
            cfg.data.label_root,
            [
                PROJECT_ROOT / "frontalized_facial81_with_only_trainsets",
                PROJECT_ROOT / "0319/frontalized_facial81_with_only_trainsets",
                PROJECT_ROOT / "data/processed/landmarks_final_fix",
                PROJECT_ROOT / "landmarks",
                PROJECT_ROOT / "landmarks_npy",
                PROJECT_ROOT / "data/processed/mediapipe_2d_single/landmarks",
            ],
        )
        self.window_size = int(2 * cfg.data.context_frames + 1)
        self.items: list[dict[str, Any]] = []
        self.audio_cache: dict[Path, np.ndarray] = {}
        self._build_index()

    @staticmethod
    def _resolve_root(configured_root: str, fallbacks: list[Path]) -> Path:
        configured = Path(configured_root)
        candidates = [configured, PROJECT_ROOT / configured, *fallbacks]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Could not resolve data root from {configured_root}")

    @staticmethod
    def _extract_video_id(path: Path) -> str:
        return path.parent.name

    @staticmethod
    def _extract_frame_idx(path: Path) -> int:
        for token in path.stem.split("_"):
            if token.startswith("f") and token[1:].isdigit():
                return int(token[1:])
        raise ValueError(f"Could not parse frame index from {path}")

    def _audio_map(self) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for path in sorted(self.audio_root.rglob("*.npy")):
            out[path.stem] = path
        return out

    def _match_audio_path(self, audio_map: dict[str, Path], video_id: str) -> Path | None:
        speaker_id = video_id.split("_", 1)[0]
        candidates = [video_id, f"{video_id}_c", f"{video_id}_16khz"]
        for key in candidates:
            if key in audio_map:
                return audio_map[key]
        nested = self.audio_root / f"{speaker_id}_16khz" / f"{video_id}_c.npy"
        if nested.exists():
            return nested
        return None

    @staticmethod
    def _load_geometry_and_label(path: Path) -> tuple[np.ndarray, np.ndarray]:
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 1 and arr.shape[0] >= 121:
            coords = arr[:120].reshape(40, 3)[:, :2].reshape(-1)
            label = np.asarray([arr[120]], dtype=np.float32)
            return coords.astype(np.float32), label
        if arr.ndim == 1 and arr.shape[0] >= 81:
            coords = arr[:80].reshape(-1).astype(np.float32)
            label = np.asarray([arr[80]], dtype=np.float32)
            return coords, label
        if arr.shape == (40, 3):
            return arr[:, :2].reshape(-1).astype(np.float32), np.zeros((1,), dtype=np.float32)
        if arr.shape == (40, 2):
            return arr.reshape(-1).astype(np.float32), np.zeros((1,), dtype=np.float32)
        raise ValueError(f"Unsupported geometry/label shape for {path}: {arr.shape}")

    def _build_index(self) -> None:
        audio_map = self._audio_map()
        matched_by_video: dict[str, list[dict[str, Any]]] = {}

        for path in sorted(self.label_root.rglob("*.npy")):
            try:
                video_id = self._extract_video_id(path)
                frame_idx = self._extract_frame_idx(path)
                audio_path = self._match_audio_path(audio_map, video_id)
                if audio_path is None:
                    continue
                geometry, label = self._load_geometry_and_label(path)
            except Exception:
                continue

            matched_by_video.setdefault(video_id, []).append(
                {
                    "video_id": video_id,
                    "frame_idx": frame_idx,
                    "audio_path": audio_path,
                    "geometry": geometry.astype(np.float32),
                    "label": (label > 0).astype(np.float32),
                }
            )

        if not matched_by_video:
            raise RuntimeError(
                f"No matched pairs found. audio_root={self.audio_root} label_root={self.label_root}"
            )

        for entries in matched_by_video.values():
            entries = sorted(entries, key=lambda item: int(item["frame_idx"]))
            runs: list[list[dict[str, Any]]] = []
            current_run: list[dict[str, Any]] = []
            prev_frame_idx: int | None = None
            for entry in entries:
                frame_idx = int(entry["frame_idx"])
                if prev_frame_idx is None or frame_idx == prev_frame_idx + 1:
                    current_run.append(entry)
                else:
                    runs.append(current_run)
                    current_run = [entry]
                prev_frame_idx = frame_idx
            if current_run:
                runs.append(current_run)

            for run in runs:
                if len(run) < self.window_size:
                    continue
                # 训练阶段不做边界复制，首尾各丢掉 context_frames 帧，只保留能形成完整窗口的目标帧。
                for center_offset in range(self.cfg.data.context_frames, len(run) - self.cfg.data.context_frames):
                    center_entry = run[center_offset]
                    audio_seq = self._load_audio(Path(center_entry["audio_path"]))
                    audio_center = int(round(float(center_entry["frame_idx"]) * float(self.cfg.data.video_to_audio_scale)))
                    ctx = int(self.cfg.data.context_frames)
                    if audio_center - ctx < 0 or audio_center + ctx >= len(audio_seq):
                        continue
                    self.items.append(
                        {
                            "video_id": str(center_entry["video_id"]),
                            "audio_path": Path(center_entry["audio_path"]),
                            "frame_idx": int(center_entry["frame_idx"]),
                            "geometry": np.asarray(center_entry["geometry"], dtype=np.float32),
                            "label": np.asarray(center_entry["label"], dtype=np.float32),
                        }
                    )

        self.audio_cache = {
            path: self.audio_cache[path]
            for path in sorted({Path(item["audio_path"]) for item in self.items})
        }

    def _load_audio(self, path: Path) -> np.ndarray:
        cached = self.audio_cache.get(path)
        if cached is None:
            cached = np.load(path).astype(np.float32)
            self.audio_cache[path] = cached
        return cached

    def _audio_window(self, audio_seq: np.ndarray, center_idx: int) -> np.ndarray:
        ctx = int(self.cfg.data.context_frames)
        start = center_idx - ctx
        end = center_idx + ctx + 1
        if start < 0 or end > len(audio_seq):
            raise IndexError(f"center_idx={center_idx} cannot form full window with ctx={ctx}")
        return audio_seq[start:end].astype(np.float32)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> TeethSample:
        item = self.items[index]
        audio_seq = self.audio_cache[Path(item["audio_path"])]
        frame_idx = int(item["frame_idx"])
        pos = int(round(float(frame_idx) * float(self.cfg.data.video_to_audio_scale)))
        audio_window_seq = self._audio_window(audio_seq, pos)

        return TeethSample(
            audio_window_seq=torch.from_numpy(np.asarray(audio_window_seq, dtype=np.float32)),
            geometry=torch.from_numpy(np.asarray(item["geometry"], dtype=np.float32)),
            label=torch.from_numpy(np.asarray(item["label"], dtype=np.float32)),
            video_id=str(item["video_id"]),
            frame_idx=int(item["frame_idx"]),
        )


def teeth_collate(samples: list[TeethSample]) -> TeethBatch:
    return TeethBatch(
        audio_window_seq=torch.stack([sample.audio_window_seq for sample in samples], dim=0),
        geometry=torch.stack([sample.geometry for sample in samples], dim=0),
        label=torch.stack([sample.label for sample in samples], dim=0),
        video_ids=[sample.video_id for sample in samples],
        frame_idx=torch.tensor([sample.frame_idx for sample in samples], dtype=torch.long),
    )
