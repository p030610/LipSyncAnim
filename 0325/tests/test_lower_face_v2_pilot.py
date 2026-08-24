from __future__ import annotations

import torch
import json
import numpy as np

from lower_face_generator.geometry import LOWER_FACE_POINT_COUNT
from lower_face_generator_v2.geometry_probe import LowerFaceGeometryProbeV2
from lower_face_generator_v2.pilot import build_full_dataset_split


def test_geometry_probe_shapes_and_range() -> None:
    model = LowerFaceGeometryProbeV2(base_channels=8).eval()
    with torch.no_grad():
        result = model(torch.rand(2, 3, 256, 320))
    assert result["points_normalized"].shape == (2, LOWER_FACE_POINT_COUNT, 2)
    assert result["teeth_score"].shape == (2, 1)
    assert torch.all((result["points_normalized"] >= 0) & (result["points_normalized"] <= 1))
    assert torch.all((result["teeth_score"] >= 0) & (result["teeth_score"] <= 1))


def test_full_split_uses_all_indexed_train_and_validation_clips(tmp_path) -> None:
    index = tmp_path / "index.npz"
    np.savez(
        index,
        version=np.asarray("lower_face_training_index_v2"),
        clip_splits=np.asarray(["train", "train", "val", "test"]),
        clip_domains=np.asarray(["hdtf", "voxceleb2", "hdtf", "voxceleb2"]),
        clip_identities=np.asarray(["a", "b", "c", "d"]),
        clip_frame_counts=np.asarray([10, 20, 30, 40], dtype=np.int64),
    )
    output = tmp_path / "split.json"
    result = build_full_dataset_split(index, output)
    assert result["train_clip_indices"] == [0, 1]
    assert result["validation_clip_indices"] == [2]
    assert result["train_frames"] == 30
    assert result["validation_frames"] == 30
    assert result["identity_leaks"] == 0
    assert json.loads(output.read_text(encoding="utf-8"))["train_identity_count"] == 2
