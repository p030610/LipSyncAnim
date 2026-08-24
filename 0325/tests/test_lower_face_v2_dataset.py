import json
from pathlib import Path

import cv2
import numpy as np
import torch

from lower_face_generator.geometry import (
    FACE_OVAL_ORDER,
    JAW_INDICES,
    LIP_INDICES,
    LOWER_FACE_POINT_COUNT,
    NOSE_HULL_INDICES,
)
from lower_face_generator_v2.dataset import LowerFaceCompletionDatasetV2, LowerFaceSequenceIndexV2
from lower_face_generator_v2.indexing import INDEX_VERSION
from lower_face_generator_v2.pilot import Mixed50RendererDataset, MixedSequenceRendererDataset


def _landmarks() -> np.ndarray:
    points = np.full((478, 2), (256.0, 256.0), dtype=np.float32)
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL_ORDER), endpoint=False)
    points[np.asarray(FACE_OVAL_ORDER), 0] = 256.0 + 150.0 * np.cos(angles)
    points[np.asarray(FACE_OVAL_ORDER), 1] = 250.0 + 205.0 * np.sin(angles)
    nose_angles = np.linspace(0, 2 * np.pi, len(NOSE_HULL_INDICES), endpoint=False)
    points[np.asarray(NOSE_HULL_INDICES), 0] = 256.0 + 34.0 * np.cos(nose_angles)
    points[np.asarray(NOSE_HULL_INDICES), 1] = 235.0 + 38.0 * np.sin(nose_angles)
    lip_angles = np.linspace(0, 2 * np.pi, len(LIP_INDICES), endpoint=False)
    points[np.asarray(LIP_INDICES), 0] = 256.0 + 54.0 * np.cos(lip_angles)
    points[np.asarray(LIP_INDICES), 1] = 315.0 + 22.0 * np.sin(lip_angles)
    jaw_angles = np.linspace(0.05, np.pi - 0.05, len(JAW_INDICES))
    points[np.asarray(JAW_INDICES), 0] = 256.0 + 145.0 * np.cos(jaw_angles)
    points[np.asarray(JAW_INDICES), 1] = 270.0 + 170.0 * np.sin(jaw_angles)
    return points


def _synthetic_index(tmp_path: Path) -> Path:
    frame_count = 24
    root = tmp_path / "clip0"
    crops = root / "crops"
    crops.mkdir(parents=True)
    clip_id = "speaker0_0"
    for frame in range(frame_count):
        image = np.full((256, 320, 3), (30 + frame, 80, 140), dtype=np.uint8)
        assert cv2.imwrite(str(crops / f"{clip_id}_f{frame:06d}.jpg"), image)
    landmarks = np.repeat(_landmarks()[None], frame_count, axis=0)
    points = np.zeros((frame_count, LOWER_FACE_POINT_COUNT, 2), dtype=np.float32)
    points[..., 0] = np.linspace(40, 280, LOWER_FACE_POINT_COUNT)
    points[..., 1] = np.linspace(70, 225, LOWER_FACE_POINT_COUNT)
    geometry = np.zeros((frame_count, LOWER_FACE_POINT_COUNT, 3), dtype=np.float32)
    geometry[..., :2] = points / 320.0
    geometry81 = np.zeros((frame_count, 81), dtype=np.float32)
    geometry81[:, :80] = np.linspace(-0.5, 0.5, 80)
    geometry81[:, 80] = np.linspace(0, 1, frame_count)
    projection = np.zeros((frame_count, 19), dtype=np.float32)
    projection[:, :9] = np.eye(3).reshape(-1)
    projection[:, 12] = 1.0
    projection[:, 13:19] = np.asarray([1, 0, 0, 0, 1, 0])
    np.save(root / "face_landmarks_xy.npy", landmarks)
    np.save(root / "lower_face_landmarks_crop.npy", points)
    np.save(root / "lower_face_geometry_xyz.npy", geometry)
    np.save(root / "geometry81.npy", geometry81)
    np.save(root / "lower_face_projection19.npy", projection)
    np.save(root / "pose6.npy", np.zeros((frame_count, 6), dtype=np.float32))
    np.save(root / "audio.npy", np.zeros((frame_count * 2, 768), dtype=np.float32))
    contract = {
        "crop": {"x": 96, "y": 192, "width": 320, "height": 256, "output_width": 320, "output_height": 256}
    }
    (root / "contract.json").write_text(json.dumps(contract), encoding="utf-8")
    row = {
        "clip_id": clip_id,
        "identity": "speaker0",
        "domain": "hdtf",
        "split": "train",
        "root": str(root),
        "frame_count": frame_count,
        "geometry81": str(root / "geometry81.npy"),
        "audio_features": str(root / "audio.npy"),
        "lower_face_geometry": str(root / "lower_face_geometry_xyz.npy"),
        "lower_face_points": str(root / "lower_face_landmarks_crop.npy"),
        "projection19": str(root / "lower_face_projection19.npy"),
        "pose6": str(root / "pose6.npy"),
        "face_landmarks": str(root / "face_landmarks_xy.npy"),
        "contract": str(root / "contract.json"),
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    descriptor_dim = 9
    index = tmp_path / "index.npz"
    np.savez_compressed(
        index,
        version=np.asarray(INDEX_VERSION),
        manifest=np.asarray(str(manifest)),
        clip_ids=np.asarray([clip_id]),
        clip_domains=np.asarray(["hdtf"]),
        clip_identities=np.asarray(["speaker0"]),
        clip_splits=np.asarray(["train"]),
        clip_frame_counts=np.asarray([frame_count]),
        clip_identity_indices=np.asarray([0], dtype=np.int32),
        clip_geometry_centers=np.zeros((1, LOWER_FACE_POINT_COUNT * 3), dtype=np.float32),
        identity_domains=np.asarray(["hdtf"]),
        identity_names=np.asarray(["speaker0"]),
        identity_offsets=np.asarray([0, 8]),
        reference_clip_indices=np.zeros(8, dtype=np.int32),
        reference_frame_indices=np.asarray([0, 3, 6, 9, 12, 15, 18, 23], dtype=np.int32),
        reference_descriptors=np.zeros((8, descriptor_dim), dtype=np.float32),
        descriptor_mean=np.zeros(descriptor_dim, dtype=np.float32),
        descriptor_std=np.ones(descriptor_dim, dtype=np.float32),
        pca_mean=np.zeros(LOWER_FACE_POINT_COUNT * 3, dtype=np.float32),
        pca_basis=np.zeros((2, LOWER_FACE_POINT_COUNT * 3), dtype=np.float32),
        sequence_length=np.asarray(16),
        sequence_counts=np.asarray([9]),
        sequence_ends=np.asarray([9]),
        temporal_exclusion=np.asarray(2),
    )
    return index


def test_loader_contract_and_exact_exterior(tmp_path: Path) -> None:
    dataset = LowerFaceCompletionDatasetV2(_synthetic_index(tmp_path), reference_count=5)
    sample = dataset[10]

    assert sample["source_masked"].shape == (3, 256, 320)
    assert sample["references_rgb"].shape == (5, 3, 256, 320)
    assert sample["reference_geometry_xyz"].shape == (5, LOWER_FACE_POINT_COUNT, 3)
    assert sample["wav2vec_window"].shape == (9, 768)
    assert sample["geometry81"].shape == (81,)
    assert sample["teeth_score"].shape == (1,)
    outside = sample["edit_mask"] == 0
    assert torch.equal(sample["source_masked"].expand_as(sample["target_rgb"])[outside.expand_as(sample["target_rgb"])], sample["target_rgb"][outside.expand_as(sample["target_rgb"])])
    assert torch.all((sample["nose_exclusion_mask"] * sample["edit_mask"]) == 0)
    assert not torch.any(
        (sample["reference_clip_indices"] == 0)
        & ((sample["reference_frame_indices"] - 10).abs() <= 2)
    )


def test_compact_sequence_index_stays_inside_clip(tmp_path: Path) -> None:
    index = LowerFaceSequenceIndexV2(_synthetic_index(tmp_path))
    assert len(index) == 9
    assert index[0] == {"clip_index": 0, "start_frame": 0, "length": 16}
    assert index[-1] == {"clip_index": 0, "start_frame": 8, "length": 16}


def test_mixed_sequence_uses_contiguous_source_and_fixed_references(tmp_path: Path) -> None:
    index = _synthetic_index(tmp_path)
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps({"train_clip_indices": [0], "validation_clip_indices": []}),
        encoding="utf-8",
    )
    frames = Mixed50RendererDataset(index, split, "train", reference_count=5)
    sequences = MixedSequenceRendererDataset(frames, sequence_length=4)
    sample = sequences[0]
    assert sample["source_rgb"].shape == (4, 3, 256, 320)
    assert sample["references_rgb"].shape == (4, 5, 3, 256, 320)
    assert sample["condition_start_frame"] > sample["start_frame"]
    torch.testing.assert_close(
        sample["references_rgb"],
        sample["references_rgb"][0:1].expand_as(sample["references_rgb"]),
    )
    torch.testing.assert_close(
        sample["source_frame_indices"],
        torch.arange(
            sample["condition_start_frame"],
            sample["condition_start_frame"] + 4,
        ),
    )
