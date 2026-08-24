from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from hdtf_pipeline.metadata import parse_official_metadata
from hdtf_pipeline.prepare import (
    _face_affine,
    _interpolate_landmarks,
    _warp_face,
    build_identity_split,
    canonical_align,
    canonical_align_with_transform,
)
from hdtf_pipeline.frontal2d import (
    frontalize_lips_to_2d,
    project_frontal2d_to_roi_numpy,
)
from pose_aware_roi_generator.geometry import (
    canonical_points_to_roi_pixels,
    frontal2d_points_to_roi_pixels,
)
from pose_aware_roi_generator.model_v7_geometry_driven import GeometryImageProbe


def write_metadata_fixture(root: Path) -> None:
    (root / "RD_video_url.txt").write_text(
        "Radio1 https://example.com/one\n"
        "Radio2 https://example.com/two\n",
        encoding="utf-8",
    )
    (root / "RD_resolution.txt").write_text(
        "Radio1.mp4 1080\nRadio2.mp4 720\n",
        encoding="utf-8",
    )
    (root / "RD_annotion_time.txt").write_text(
        "Radio1.mp4 00:20-01:35 02:00-02:10\n"
        "Radio2.mp4 00:00-00:05\n",
        encoding="utf-8",
    )
    (root / "RD_crop_wh.txt").write_text(
        "Radio1_0.mp4 10 500 20 500\n"
        "Radio1_1.mp4 12 510 22 510\n"
        "Radio2_0.mp4 0 400 0 400\n",
        encoding="utf-8",
    )
    (root / "RD_crop_ratio.txt").write_text(
        "Radio1_0.mp4 1.2\nRadio1_1.mp4 1.1\nRadio2_0.mp4 1.0\n",
        encoding="utf-8",
    )


def test_official_metadata_expands_time_ranges(tmp_path: Path) -> None:
    write_metadata_fixture(tmp_path)
    clips = parse_official_metadata(tmp_path, categories=("RD",))

    assert [clip.clip_id for clip in clips] == [
        "Radio1_0",
        "Radio1_1",
        "Radio2_0",
    ]
    assert clips[0].duration_seconds == 75.0
    assert clips[0].crop_width == 500
    assert clips[1].start_seconds == 120.0
    assert clips[2].reference_height == 720


def test_landmark_interpolation_preserves_frame_count() -> None:
    first = np.zeros((4, 3), dtype=np.float32)
    last = np.full((4, 3), 4.0, dtype=np.float32)
    landmarks, valid, max_run = _interpolate_landmarks(
        [first, None, None, None, last]
    )

    assert landmarks.shape == (5, 4, 3)
    assert valid.tolist() == [True, False, False, False, True]
    assert max_run == 3
    assert np.allclose(landmarks[2], 2.0)


def test_face_affine_matches_warp_face_matrix() -> None:
    frame = np.zeros((96, 128, 3), dtype=np.uint8)
    box = (17.25, 8.5, 73.0)

    expected = _face_affine(box, 192)
    _, actual = _warp_face(frame, box, 192)

    assert np.array_equal(actual, expected)


def test_canonical_alignment_removes_translation_rotation_and_scale() -> None:
    points = np.asarray(
        [[-1.0, 0.0], [0.0, 0.4], [1.0, 0.0]],
        dtype=np.float32,
    )
    angle = np.deg2rad(31.0)
    rotation = np.asarray(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        dtype=np.float32,
    )
    transformed = (points @ rotation.T) * 17.0 + np.asarray([80.0, 30.0])

    canonical = canonical_align(transformed, 0, 2)

    assert np.allclose(canonical[0], [-0.5, 0.0], atol=1e-5)
    assert np.allclose(canonical[2], [0.5, 0.0], atol=1e-5)
    assert np.allclose(canonical[1], [0.0, 0.2], atol=1e-5)


def test_mouth_alignment5_exactly_reconstructs_roi_points() -> None:
    points = np.asarray(
        [[22.3, 51.7], [56.0, 37.5], [104.4, 70.2], [137.9, 86.1]],
        dtype=np.float32,
    )
    canonical, alignment5 = canonical_align_with_transform(points, 0, 3)

    reconstructed = canonical_points_to_roi_pixels(
        torch.from_numpy(canonical)[None],
        torch.from_numpy(alignment5)[None],
    )[0].numpy()

    rmse = float(np.sqrt(np.mean((reconstructed - points) ** 2)))
    assert rmse < 1e-4


def test_frontal2d_projection63_exactly_reconstructs_roi_points() -> None:
    rng = np.random.default_rng(7)
    lips = rng.normal(0.0, 1.0, size=(40, 3)).astype(np.float32)
    lips[:, 0] *= 24.0
    lips[:, 1] *= 11.0
    lips[:, 2] *= 5.0
    lips += np.asarray([320.0, 190.0, -14.0], dtype=np.float32)
    lips[7] = [290.0, 190.0, -13.0]
    lips[25] = [350.0, 190.0, -15.0]
    angle = np.deg2rad([9.0, -17.0, 6.0])
    rotation = (
        Rotation.from_euler("xyz", angle).as_matrix().astype(np.float32)
    )
    affine = np.asarray(
        [[0.82, 0.03, -170.0], [-0.02, 0.91, -78.0]],
        dtype=np.float32,
    )
    original_xy = lips[:, :2]
    expected_roi = original_xy @ affine[:, :2].T + affine[:, 2]

    canonical, projection = frontalize_lips_to_2d(
        lips,
        rotation,
        affine,
        7,
        25,
    )
    reconstructed_np = project_frontal2d_to_roi_numpy(
        canonical,
        projection,
    )
    reconstructed_torch = frontal2d_points_to_roi_pixels(
        torch.from_numpy(canonical)[None],
        torch.from_numpy(projection)[None],
    )[0].numpy()

    assert np.sqrt(np.mean((reconstructed_np - expected_roi) ** 2)) < 1e-4
    assert np.sqrt(np.mean((reconstructed_torch - expected_roi) ** 2)) < 1e-4


def test_frontal2d_geometry_is_invariant_to_known_head_rotation() -> None:
    phase = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    frontal = np.stack(
        [
            np.cos(phase) * 28.0,
            np.sin(phase) * 11.0,
            np.cos(phase * 2.0) * 3.0,
        ],
        axis=1,
    ).astype(np.float32)
    frontal[7] = [-30.0, 0.0, -1.0]
    frontal[25] = [30.0, 0.0, 1.0]
    affine = np.asarray(
        [[0.8, 0.0, -120.0], [0.0, 0.8, -40.0]],
        dtype=np.float32,
    )
    canonical_shapes = []
    for angles in ((0.0, 0.0, 0.0), (18.0, -24.0, 11.0)):
        rotation = Rotation.from_euler(
            "xyz",
            angles,
            degrees=True,
        ).as_matrix().astype(np.float32)
        camera = frontal @ rotation.T + np.asarray(
            [320.0, -190.0, 20.0],
            dtype=np.float32,
        )
        mediapipe_xyz = camera.copy()
        mediapipe_xyz[:, 1:] *= -1.0
        canonical, _ = frontalize_lips_to_2d(
            mediapipe_xyz,
            rotation,
            affine,
            7,
            25,
        )
        canonical_shapes.append(canonical)

    assert np.allclose(canonical_shapes[0], canonical_shapes[1], atol=1e-5)


def test_identity_split_has_no_identity_overlap(tmp_path: Path) -> None:
    qa_path = tmp_path / "qa.jsonl"
    rows = [
        {
            "clip_id": f"Person{identity}_{clip}",
            "identity": f"Person{identity}",
            "status": "ok",
            "detection_ratio": 1.0,
            "max_missing_run": 0,
        }
        for identity in range(10)
        for clip in range(2)
    ]
    qa_path.write_text(
        "\n".join(json.dumps(row) for row in rows),
        encoding="utf-8",
    )
    split = build_identity_split(qa_path, tmp_path / "split.json", seed=7)

    train = set(split["train_identities"])
    val = set(split["val_identities"])
    test = set(split["test_identities"])
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert len(split["train"]) + len(split["val"]) + len(split["test"]) == 20


def test_frozen_geometry_probe_backpropagates_only_to_generated_rgb() -> None:
    torch.manual_seed(7)
    probe = GeometryImageProbe(base_channels=4).eval()
    for parameter in probe.parameters():
        parameter.requires_grad_(False)
    generated = torch.rand(2, 3, 64, 64, requires_grad=True)
    pose = torch.rand(2, 6)
    target_geometry = torch.rand(2, 81)

    predicted_geometry = probe(generated, pose)
    loss = torch.nn.functional.smooth_l1_loss(
        predicted_geometry,
        target_geometry,
    )
    loss.backward()

    assert generated.grad is not None
    assert generated.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in probe.parameters())
