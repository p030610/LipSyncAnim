from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from pathlib import PureWindowsPath
import re
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .audio_windows import build_audio_window, compute_speed_stats, required_audio_context
from .config import Config
from .losses import inner_lip_gap
from .topology import MouthTopology

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PAT_FRAME = re.compile(r"crop_f(?P<frame>\d+)_p\d+_mask", re.IGNORECASE)


@dataclass
class Stage1Sample:
    audio_window_seq: torch.Tensor
    coords: torch.Tensor
    teeth: torch.Tensor
    class_id: torch.Tensor
    rounded_mask: torch.Tensor
    valid_mask: torch.Tensor


@dataclass
class Stage1Batch:
    audio_window_seq: torch.Tensor
    coords: torch.Tensor
    teeth: torch.Tensor
    class_id: torch.Tensor
    rounded_mask: torch.Tensor
    valid_mask: torch.Tensor


class Stage1Dataset(Dataset):
    """
    Stage1 逐帧数据集。

    输出：
    - audio_window_seq: [W, 768]
    - coords: [40, 2]
    - teeth: [1]
    - valid_mask: [1]
    """

    def __init__(self, cfg: Config, split_name: str):
        self.cfg = cfg
        self.split_name = split_name
        self.audio_root = self._resolve_root(cfg.data.audio_root, [PROJECT_ROOT / "data/processed/features_layer6"])
        self.landmark_root = self._resolve_root(
            cfg.data.landmark_root,
            [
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
        self.speed_stats_cache: dict[Path, tuple[np.ndarray, float]] = {}
        self.topology = MouthTopology(num_points=cfg.data.num_points)
        self.label_map = self._load_label_map(self._resolve_label_path())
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

    @staticmethod
    def _parse_label_key(key: str) -> tuple[str, int] | None:
        path = PureWindowsPath(key)
        video_id = path.parent.name
        match = PAT_FRAME.search(path.stem)
        if match is None:
            return None
        return video_id, int(match.group("frame"))

    def _resolve_label_path(self) -> Path | None:
        configured_value = str(getattr(self.cfg.ablation, "label_path", "")).strip()
        if not configured_value:
            return None
        configured = Path(configured_value)
        candidates = [
            configured,
            PROJECT_ROOT / configured,
            Path(r"C:\LipSyncAnim") / configured,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Could not resolve ablation label path from {configured_value}")

    def _load_label_map(self, path: Path | None) -> dict[tuple[str, int], int]:
        if path is None:
            return {}
        raw = np.load(path, allow_pickle=True).item()
        if not isinstance(raw, dict):
            raise TypeError(f"Expected dict labels at {path}, got {type(raw)!r}")
        out: dict[tuple[str, int], int] = {}
        for key, value in raw.items():
            parsed = self._parse_label_key(str(key))
            if parsed is not None:
                out[parsed] = int(value)
        return out

    def _audio_map(self) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for path in sorted(self.audio_root.rglob("*.npy")):
            out[path.stem] = path
        return out

    def _match_audio_path(self, audio_map: dict[str, Path], video_id: str) -> Path | None:
        speaker_id = video_id.split("_", 1)[0]
        candidates = [
            video_id,
            f"{video_id}_c",
            f"{video_id}_16khz",
        ]
        for key in candidates:
            if key in audio_map:
                return audio_map[key]
        nested = self.audio_root / f"{speaker_id}_16khz" / f"{video_id}_c.npy"
        if nested.exists():
            return nested
        return None

    def _load_landmark_frame(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 1 and arr.shape[0] >= 121:
            coords = arr[:120].reshape(40, 3)[:, :2]
            teeth = np.asarray([arr[120]], dtype=np.float32)
            return coords, teeth
        if arr.ndim == 1 and arr.shape[0] >= 81:
            return arr[:80].reshape(40, 2), np.asarray([arr[80]], dtype=np.float32)
        if arr.shape == (40, 3):
            coords = arr[:, :2]
            teeth = np.zeros((1,), dtype=np.float32)
            return coords, teeth
        if arr.shape == (40, 2):
            return arr, np.zeros((1,), dtype=np.float32)
        raise ValueError(f"Unsupported landmark shape for {path}: {arr.shape}")

    @staticmethod
    def _center_coords(coords: np.ndarray) -> np.ndarray:
        center = coords.mean(axis=0, keepdims=True)
        return (coords - center).astype(np.float32)

    def _geometry_rounded_mask(self, coords: np.ndarray) -> float:
        inner = coords[list(self.topology.inner_nodes)]
        outer = coords[list(self.topology.outer_nodes)]
        inner_width = float(inner[:, 0].max() - inner[:, 0].min())
        outer_width = max(float(outer[:, 0].max() - outer[:, 0].min()), 1e-6)
        width_ratio = inner_width / outer_width
        aperture = float(abs(inner_lip_gap(torch.from_numpy(coords).view(1, 1, 40, 2), self.topology).item()))
        ratio_threshold = float(getattr(self.cfg.ablation, "rounded_geometry_width_ratio_threshold", 0.55))
        aperture_min = float(getattr(self.cfg.ablation, "rounded_geometry_aperture_min", 0.0))
        return 1.0 if width_ratio <= ratio_threshold and aperture >= aperture_min else 0.0

    def _rounded_mask_for(self, video_id: str, frame_idx: int, coords: np.ndarray) -> tuple[int, float]:
        class_id = int(self.label_map.get((video_id, frame_idx), -1))
        rounded_classes = {int(value) for value in getattr(self.cfg.ablation, "rounded_classes", [18, 9, 17, 23])}
        if class_id >= 0:
            return class_id, 1.0 if class_id in rounded_classes else 0.0
        source = str(getattr(self.cfg.ablation, "rounded_source", "label_or_geometry")).lower()
        if "geometry" in source:
            return class_id, self._geometry_rounded_mask(coords)
        return class_id, 0.0

    def _build_index(self) -> None:
        audio_map = self._audio_map()
        matched_by_video: dict[str, list[dict[str, Any]]] = {}

        for path in sorted(self.landmark_root.rglob("*.npy")):
            try:
                video_id = self._extract_video_id(path)
                frame_idx = self._extract_frame_idx(path)
                audio_path = self._match_audio_path(audio_map, video_id)
                if audio_path is None:
                    continue
                coords, teeth = self._load_landmark_frame(path)
            except Exception:
                continue

            matched_by_video.setdefault(video_id, []).append(
                {
                    "video_id": video_id,
                    "frame_idx": frame_idx,
                    "audio_path": audio_path,
                    "coords": self._center_coords(coords),
                    "teeth": teeth,
                }
            )

        if not matched_by_video:
            raise RuntimeError(
                f"No matched pairs found. audio_root={self.audio_root} landmark_root={self.landmark_root}"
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
                min_run = max(self.window_size, 2 * int(self.cfg.data.context_frames) + 1)
                if len(run) < min_run:
                    continue
                # 训练阶段不做边界复制，首尾各丢掉 context_frames 帧，只保留能形成完整窗口的目标帧。
                for center_offset in range(self.cfg.data.context_frames, len(run) - self.cfg.data.context_frames):
                    center_entry = run[center_offset]
                    audio_seq = self._load_audio(Path(center_entry["audio_path"]))
                    audio_center = int(round(float(center_entry["frame_idx"]) * float(self.cfg.data.video_to_audio_scale)))
                    ctx = required_audio_context(self.cfg)
                    if audio_center - ctx < 0 or audio_center + ctx >= len(audio_seq):
                        continue
                    class_id, rounded_mask = self._rounded_mask_for(
                        str(center_entry["video_id"]),
                        int(center_entry["frame_idx"]),
                        np.asarray(center_entry["coords"], dtype=np.float32),
                    )
                    self.items.append(
                        {
                            "video_id": str(center_entry["video_id"]),
                            "audio_path": Path(center_entry["audio_path"]),
                            "frame_idx": int(center_entry["frame_idx"]),
                            "coords": np.asarray(center_entry["coords"], dtype=np.float32),
                            "teeth": np.asarray(center_entry["teeth"], dtype=np.float32),
                            "class_id": class_id,
                            "rounded_mask": np.asarray([rounded_mask], dtype=np.float32),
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
        return build_audio_window(audio_seq, center_idx, self.cfg)

    def _speed_stats(self, path: Path, audio_seq: np.ndarray) -> tuple[np.ndarray, float]:
        cached = self.speed_stats_cache.get(path)
        if cached is None:
            cached = compute_speed_stats(audio_seq)
            self.speed_stats_cache[path] = cached
        return cached

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Stage1Sample:
        item = self.items[index]
        audio_seq = self.audio_cache[Path(item["audio_path"])]
        audio_path = Path(item["audio_path"])
        frame_idx = int(item["frame_idx"])
        pos = int(round(float(frame_idx) * float(self.cfg.data.video_to_audio_scale)))
        audio_window_seq = build_audio_window(audio_seq, pos, self.cfg, speed_stats=self._speed_stats(audio_path, audio_seq))

        return Stage1Sample(
            audio_window_seq=torch.from_numpy(np.asarray(audio_window_seq, dtype=np.float32)),
            coords=torch.from_numpy(np.asarray(item["coords"], dtype=np.float32)),
            teeth=torch.from_numpy(np.asarray(item["teeth"], dtype=np.float32)),
            class_id=torch.tensor([int(item["class_id"])], dtype=torch.long),
            rounded_mask=torch.from_numpy(np.asarray(item["rounded_mask"], dtype=np.float32)),
            valid_mask=torch.ones((1,), dtype=torch.float32),
        )


def stage1_collate(samples: list[Stage1Sample]) -> Stage1Batch:
    return Stage1Batch(
        audio_window_seq=torch.stack([sample.audio_window_seq for sample in samples], dim=0),
        coords=torch.stack([sample.coords for sample in samples], dim=0),
        teeth=torch.stack([sample.teeth for sample in samples], dim=0),
        class_id=torch.stack([sample.class_id for sample in samples], dim=0),
        rounded_mask=torch.stack([sample.rounded_mask for sample in samples], dim=0),
        valid_mask=torch.stack([sample.valid_mask for sample in samples], dim=0),
    )
