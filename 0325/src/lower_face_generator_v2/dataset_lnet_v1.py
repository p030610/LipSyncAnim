from __future__ import annotations
# noqa: SIZE_OK - the additive V5 frame and sequence adapters share cache ownership.

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .contract_lnet_v1 import REFERENCE_COUNT, select_wav2vec_window
from .catalog_lnet_v1 import ClipCatalog
from .dataset_v5 import LowerFaceTextureDatasetV5
from .index_lnet_v1 import LNetV1IndexError, load_lnet_v1_index, load_wav2vec_cache
from .sampler_lnet_v1 import SampleToken
from .stage_routing_lnet_v1 import StageRoutingError, audio_supervision
from .syncnet_mel_lnet_v1 import SyncNetMelError, crop_syncnet_mel, load_syncnet_mel_cache


SampleValue = torch.Tensor | str | int | float | bool | list[str]
LNetV1Sample = dict[str, SampleValue]


class LowerFaceLNetV1Dataset(LowerFaceTextureDatasetV5):
    coordinate_mode = "lnet_v1_explicit_driver"

    def __init__(
        self,
        manifest: str | Path,
        index: str | Path,
        split: str,
        *,
        expected_feature_stride_seconds: float | None = None,
        chunk_cache_size: int = 12,
        metadata_cache_size: int = 8,
        image_cache_size: int = 96,
        audio_cache_size: int = 4,
    ) -> None:
        super().__init__(
            manifest,
            split,
            reference_count=REFERENCE_COUNT,
            chunk_cache_size=chunk_cache_size,
            metadata_cache_size=metadata_cache_size,
            image_cache_size=image_cache_size,
        )
        self.index_path = Path(index)
        self.sidecar = load_lnet_v1_index(
            manifest,
            index,
            expected_feature_stride_seconds=expected_feature_stride_seconds,
        )
        self.feature_stride_seconds = float(self.sidecar["feature_stride_seconds"])
        self.reference_temporal_radius = int(self.sidecar["reference_temporal_radius"])
        self.records = [record for record in self.sidecar["records"] if record["split"] == split]
        if not self.records:
            raise LNetV1IndexError(f"No L-Net index records for split {split!r}")
        self.clip_indices = {str(row["clip_id"]): index for index, row in enumerate(self.rows)}
        for record in self.records:
            clip_id = str(record["clip_id"])
            if clip_id not in self.clip_indices:
                raise LNetV1IndexError(f"L-Net index clip {clip_id!r} is absent from split {split!r}")
            row = self.rows[self.clip_indices[clip_id]]
            if record["identity"] != row["identity"]:
                raise LNetV1IndexError(f"L-Net index identity leakage for clip {clip_id!r}")
        self.audio_cache_size = max(1, int(audio_cache_size))
        self._audio_arrays: OrderedDict[Path, np.ndarray] = OrderedDict()
        self._syncnet_mels: OrderedDict[Path, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self.records)

    def _audio(self, row: dict) -> np.ndarray:
        path = Path(row["audio_features"])
        value = self._audio_arrays.get(path)
        if value is None:
            value = load_wav2vec_cache(path, str(row["clip_id"]))
            self._audio_arrays[path] = value
            while len(self._audio_arrays) > self.audio_cache_size:
                self._audio_arrays.popitem(last=False)
        else:
            self._audio_arrays.move_to_end(path)
        return value

    def require_stage_token(
        self, catalog: ClipCatalog, token: SampleToken
    ) -> None:
        rows = tuple(row for row in catalog.clips if row.clip_id == token.clip_id)
        if (
            token.catalog_sha256 != catalog.catalog_sha256
            or token.catalog_version != catalog.version
            or token.audio_capability_version != catalog.audio_capability_version
            or len(rows) != 1
        ):
            raise LNetV1IndexError("stage audio capability provenance is stale")
        row = rows[0]
        if (
            token.split != row.split
            or token.domain != row.domain
            or token.identity != row.identity
        ):
            raise LNetV1IndexError("stage audio capability provenance is stale")
        try:
            expected = audio_supervision(
                row,
                token.stage,
                driver_frame=token.driver_frame,
                sequence_start=token.sequence_start,
            )
        except StageRoutingError as error:
            raise LNetV1IndexError(str(error)) from error
        if expected != token.audio_supervision_valid:
            raise LNetV1IndexError("stage audio capability supervision is stale")

    def audio_windows_for_token(
        self, catalog: ClipCatalog, token: SampleToken
    ) -> torch.Tensor:
        self.require_stage_token(catalog, token)
        if not any(token.audio_supervision_valid):
            raise LNetV1IndexError("stage token is visual-only; audio supervision is disabled")
        clip_index = self.clip_indices.get(token.clip_id)
        if clip_index is None:
            raise LNetV1IndexError("stage token clip is absent from the active dataset split")
        row = self.rows[clip_index]
        frames = (
            range(token.sequence_start, token.sequence_start + 16)
            if token.sequence_start is not None
            else (token.driver_frame,)
        )
        audio = self._audio(row)
        windows: list[np.ndarray] = []
        for frame in frames:
            window = select_wav2vec_window(
                frame_timestamp_seconds=frame / float(row["fps"]),
                feature_stride_seconds=self.feature_stride_seconds,
                feature_count=len(audio),
            )
            if not all(window.valid_mask):
                raise LNetV1IndexError("declared stage audio capability is not fully unpadded")
            windows.append(np.asarray(audio[list(window.indices)], dtype=np.float32).copy())
        return torch.from_numpy(np.stack(windows))

    def _frame_masks(self, clip_index: int, frame: int) -> dict[str, torch.Tensor]:
        row = self.rows[clip_index]
        chunk, local = self._chunk(row, frame)
        masks: dict[str, torch.Tensor] = {}
        for name, value in chunk.items():
            if name in {"source_frame_indices", "target_points_px", "target_frame_start"}:
                continue
            frame_value = np.asarray(value[local], dtype=np.float32).copy()
            if name == "alpha_target" and np.issubdtype(value.dtype, np.integer):
                frame_value /= 255.0
            masks[f"{name}_mask"] = torch.from_numpy(frame_value)[None]
        return masks

    def _references(
        self, clip_index: int, frames: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.rows[clip_index]
        points = self._metadata_arrays(clip_index)["points"]
        rgb: list[torch.Tensor] = []
        skin: list[torch.Tensor] = []
        reference_points: list[torch.Tensor] = []
        for frame in frames:
            image = self._image(row, frame)
            mouth = self._frame_masks(clip_index, frame)["target_lip_support_mask"]
            rgb.append(image)
            skin.append(image * (1 - mouth))
            reference_points.append(
                torch.from_numpy(np.asarray(points[frame], dtype=np.float32).copy())
            )
        return torch.stack(rgb), torch.stack(skin), torch.stack(reference_points)

    def _counterfactual_references(self, record: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        identity = record["counterfactual_identity"]
        clip_id = record["counterfactual_clip_id"]
        frames = record["counterfactual_reference_frames"]
        if not isinstance(identity, str) or identity == record["identity"]:
            raise LNetV1IndexError("Counterfactual reference identity must differ from source identity")
        if not isinstance(clip_id, str) or clip_id not in self.clip_indices or not isinstance(frames, list):
            raise LNetV1IndexError("Counterfactual reference clip is absent from the active split")
        clip_index = self.clip_indices[clip_id]
        row = self.rows[clip_index]
        if row["identity"] != identity or row["split"] != record["split"]:
            raise LNetV1IndexError("Counterfactual reference identity/split metadata mismatch")
        expected_paths = [str(self._image_path(row, frame).resolve()) for frame in frames]
        if expected_paths != record["counterfactual_reference_paths"]:
            raise LNetV1IndexError("Counterfactual reference path metadata mismatch")
        return self._references(clip_index, [int(frame) for frame in frames])

    def _syncnet_mel(self, record: dict) -> torch.Tensor:
        path = Path(record["syncnet_mel_path"])
        value = self._syncnet_mels.get(path)
        if value is None:
            try:
                value = load_syncnet_mel_cache(path, str(record["syncnet_mel_sha256"]))
            except SyncNetMelError as error:
                raise LNetV1IndexError(f"SyncNet mel is stale or malformed: {error}") from error
            if [int(item) for item in value.shape] != record["syncnet_mel_shape"]:
                raise LNetV1IndexError("SyncNet mel shape does not match sidecar")
            self._syncnet_mels[path] = value
            while len(self._syncnet_mels) > self.audio_cache_size:
                self._syncnet_mels.popitem(last=False)
        else:
            self._syncnet_mels.move_to_end(path)
        window = crop_syncnet_mel(value, int(record["syncnet_mel_start"]))
        if not np.isfinite(window).all():
            raise LNetV1IndexError("SyncNet mel window must be finite")
        return torch.from_numpy(window.copy()).unsqueeze(0)

    def _default_references(self, frame_count: int, source: int, driver: int) -> list[int]:
        candidates = [
            frame
            for frame in range(frame_count)
            if abs(frame - source) > self.reference_temporal_radius
            and abs(frame - driver) > self.reference_temporal_radius
        ]
        if len(candidates) < REFERENCE_COUNT:
            raise LNetV1IndexError("Clip cannot supply five temporally valid references")
        return candidates[:REFERENCE_COUNT]

    def _frame_sample(
        self,
        clip_id: str,
        source_frame: int,
        driver_frame: int,
        reference_frames: list[int],
        supervision: dict[str, bool],
        tuple_type: str,
    ) -> LNetV1Sample:
        clip_index = self.clip_indices[clip_id]
        row = self.rows[clip_index]
        frame_count = int(row["frame_count"])
        if min(source_frame, driver_frame, *reference_frames) < 0 or max(
            source_frame, driver_frame, *reference_frames
        ) >= frame_count:
            raise LNetV1IndexError(f"L-Net index frame is outside clip {clip_id!r}")
        arrays = self._metadata_arrays(clip_index)
        source_masks = self._frame_masks(clip_index, source_frame)
        driver_masks = self._frame_masks(clip_index, driver_frame)
        source_rgb = self._image(row, source_frame)
        target_rgb = self._image(row, driver_frame)
        references_rgb, references_skin, reference_points = self._references(
            clip_index, reference_frames
        )
        driver_chunk, driver_local = self._chunk(row, driver_frame)
        timestamp = driver_frame / float(row["fps"])
        audio = self._audio(row)
        window = select_wav2vec_window(
            frame_timestamp_seconds=timestamp,
            feature_stride_seconds=self.feature_stride_seconds,
            feature_count=len(audio),
        )
        edit = driver_masks["edit_union_mask"]
        return {
            "source_rgb": source_rgb,
            "source_masked": source_rgb * (1 - edit),
            "target_rgb": target_rgb,
            "references_rgb": references_rgb,
            "references_skin_rgb": references_skin,
            "reference_points_px": reference_points,
            "source_points_px": torch.from_numpy(
                np.asarray(arrays["points"][source_frame], dtype=np.float32).copy()
            ),
            "target_points_px": torch.from_numpy(
                np.asarray(driver_chunk["target_points_px"][driver_local], dtype=np.float32).copy()
            ),
            "geometry81": torch.from_numpy(
                np.asarray(arrays["geometry81"][driver_frame], dtype=np.float32).copy()
            ),
            "teeth_score": torch.from_numpy(
                np.asarray(arrays["geometry81"][driver_frame, 80:81], dtype=np.float32).copy()
            ),
            "source_lip_support_mask": source_masks["source_lip_support_mask"],
            **{name: value for name, value in driver_masks.items() if name != "source_lip_support_mask"},
            "oral_cavity_mask": driver_masks["target_lip_support_mask"].clone(),
            "audio_window": torch.from_numpy(np.asarray(audio[list(window.indices)], dtype=np.float32).copy()),
            "audio_window_indices": torch.tensor(window.indices, dtype=torch.int64),
            "audio_window_valid": torch.tensor(window.valid_mask, dtype=torch.bool),
            "audio_window_fully_valid": all(window.valid_mask),
            "frame_timestamp_seconds": timestamp,
            "feature_stride_seconds": self.feature_stride_seconds,
            "domain": str(row["domain"]),
            "identity": str(row["identity"]),
            "clip_id": clip_id,
            "frame_index": driver_frame,
            "source_frame_index": source_frame,
            "reference_frame_indices": torch.tensor(reference_frames, dtype=torch.int64),
            "tuple_type": tuple_type,
            "aligned_target_rgb_valid": supervision["aligned_target_rgb"],
            "geometry_supervision_valid": supervision["geometry"],
            "audio_supervision_valid": supervision["audio"],
            "counterfactual_supervision_valid": supervision["counterfactual"],
            "temporal_supervision_valid": supervision["temporal"],
            "coordinate_mode": self.coordinate_mode,
        }

    def frame_sample(
        self, clip_id: str, *, source_frame: int, driver_frame: int
    ) -> LNetV1Sample:
        clip_index = self.clip_indices[clip_id]
        references = self._default_references(
            int(self.rows[clip_index]["frame_count"]), source_frame, driver_frame
        )
        return self._frame_sample(
            clip_id,
            source_frame,
            driver_frame,
            references,
            {
                "aligned_target_rgb": source_frame == driver_frame,
                "geometry": True,
                "audio": True,
                "counterfactual": False,
                "temporal": False,
            },
            "reconstruction" if source_frame == driver_frame else "cross_articulation",
        )

    def _sequence(self, record: dict) -> LNetV1Sample:
        frames = [int(frame) for frame in record["sequence_frames"]]
        samples = [
            self._frame_sample(
                str(record["clip_id"]),
                frame,
                frame,
                [int(value) for value in record["reference_frames"]],
                record["supervision"],
                "sequence16",
            )
            for frame in frames
        ]
        result: LNetV1Sample = {"tuple_type": "sequence16"}
        for name, value in samples[0].items():
            if isinstance(value, torch.Tensor):
                result[name] = torch.stack([sample[name] for sample in samples])
            elif name in {
                "frame_index",
                "source_frame_index",
                "frame_timestamp_seconds",
                "audio_window_fully_valid",
            }:
                result[name] = torch.tensor([sample[name] for sample in samples])
            elif name == "clip_id":
                result[name] = [sample[name] for sample in samples]
            elif name != "tuple_type":
                result[name] = value
        return result

    def __getitem__(self, index: int) -> LNetV1Sample:
        record = self.records[index]
        if record["tuple_type"] == "sequence16":
            result = self._sequence(record)
            result["syncnet_mel"] = self._syncnet_mel(record)
        else:
            result = self._frame_sample(
                str(record["clip_id"]),
                int(record["source_frame"]),
                int(record["driver_frame"]),
                [int(value) for value in record["reference_frames"]],
                record["supervision"],
                str(record["tuple_type"]),
            )
        if record["supervision"]["counterfactual"]:
            rgb, skin, points = self._counterfactual_references(record)
            if record["tuple_type"] == "sequence16":
                rgb = rgb.unsqueeze(0).expand(16, -1, -1, -1, -1).contiguous()
                skin = skin.unsqueeze(0).expand(16, -1, -1, -1, -1).contiguous()
                points = points.unsqueeze(0).expand(16, -1, -1, -1).contiguous()
            result["counterfactual_references_rgb"] = rgb
            result["counterfactual_references_skin_rgb"] = skin
            result["counterfactual_reference_points_px"] = points
            result["counterfactual_identity"] = str(record["counterfactual_identity"])
            result["counterfactual_clip_id"] = str(record["counterfactual_clip_id"])
            result["counterfactual_reference_frame_indices"] = torch.tensor(
                record["counterfactual_reference_frames"], dtype=torch.int64
            )
        return result


__all__ = ["LowerFaceLNetV1Dataset"]
