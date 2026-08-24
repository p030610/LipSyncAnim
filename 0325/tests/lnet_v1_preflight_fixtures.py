from __future__ import annotations

import json
import wave
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lower_face_generator_v2.catalog_lnet_v1 import CatalogBuildConfig, build_clip_catalog
from lower_face_generator_v2.mask_cache_v5 import (
    MASK_CACHE_V5_BINARY_NAMES,
    MASK_CACHE_V5_VERSION,
    encode_mask_chunk_v5,
)


@dataclass(frozen=True, slots=True)
class CorpusFixture:
    manifest: Path
    catalog: Path
    rows: tuple[dict[str, str | int | float], ...]


def _write_wav(path: Path, seconds: float) -> None:
    samples = np.arange(int(16_000 * seconds), dtype=np.float64)
    signal = np.asarray(np.sin(samples * (2.0 * np.pi * 220.0 / 16_000.0)) * 8_000, dtype=np.int16)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(signal.tobytes())


def _write_row(root: Path, domain: str, identity: str, split: str) -> dict[str, str | int | float]:
    clip_id = f"{identity}_0"
    clip_root = root / domain / split / identity / clip_id
    crops = clip_root / "crops"
    masks = clip_root / "masks"
    crops.mkdir(parents=True)
    masks.mkdir()
    frame_count = 32
    for frame in range(frame_count):
        image = np.full((256, 320, 3), 30 + frame, dtype=np.uint8)
        assert cv2.imwrite(str(crops / f"{clip_id}_f{frame:06d}.jpg"), image)
    points = np.zeros((frame_count, 93, 2), dtype=np.float32)
    geometry = np.zeros((frame_count, 81), dtype=np.float32)
    audio = np.zeros((64, 768), dtype=np.float32)
    points_path = clip_root / "points.npy"
    geometry_path = clip_root / "geometry.npy"
    audio_path = clip_root / "wav2vec.npy"
    np.save(points_path, points, allow_pickle=False)
    np.save(geometry_path, geometry, allow_pickle=False)
    np.save(audio_path, audio, allow_pickle=False)
    mask_frames = []
    for frame in range(frame_count):
        item = {
            name: np.ones((256, 320), dtype=np.uint8)
            for name in MASK_CACHE_V5_BINARY_NAMES
        }
        item["alpha_target"] = np.full((256, 320), 0.5, dtype=np.float32)
        mask_frames.append(item)
    packed, alpha = encode_mask_chunk_v5(mask_frames)
    np.savez_compressed(
        masks / "chunk_000000.npz",
        version=np.asarray(MASK_CACHE_V5_VERSION),
        binary_mask_names=np.asarray(MASK_CACHE_V5_BINARY_NAMES),
        image_height=np.asarray(256, dtype=np.int32),
        image_width=np.asarray(320, dtype=np.int32),
        target_frame_start=np.asarray(0, dtype=np.int32),
        source_frame_indices=np.arange(frame_count, dtype=np.int32),
        target_points_px=points,
        packed_masks=packed,
        alpha_target_u8=alpha,
    )
    sync_audio = clip_root / "audio.wav"
    _write_wav(sync_audio, seconds=2.0)
    return {
        "version": "lower_face_completion_dataset_v2",
        "version_v5": "lower_face_mask_cache_v5_2",
        "mask_cache_format_v5": MASK_CACHE_V5_VERSION,
        "source_pairing_v5": "same_frame_reconstruction",
        "mask_cache_chunk_frames_v5": 64,
        "domain": domain,
        "identity": identity,
        "clip_id": clip_id,
        "split": split,
        "frame_count": frame_count,
        "fps": 25.0,
        "root": str(clip_root),
        "lower_face_points": str(points_path),
        "geometry81": str(geometry_path),
        "audio_features": str(audio_path),
        "mask_cache_v5": str(masks),
        "syncnet_audio_path": str(sync_audio),
    }


def make_corpus(tmp_path: Path) -> CorpusFixture:
    rows = (
        _write_row(tmp_path, "hdtf", "speaker_train", "train"),
        _write_row(tmp_path, "voxceleb2", "speaker_val", "val"),
        _write_row(tmp_path, "hdtf", "speaker_test", "test"),
    )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    catalog = tmp_path / "catalog.json"
    build_clip_catalog(CatalogBuildConfig(manifest=manifest, output=catalog))
    return CorpusFixture(manifest=manifest, catalog=catalog, rows=rows)
