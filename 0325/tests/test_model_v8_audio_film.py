from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from pose_aware_roi_generator.audio_conditioning import (
    AudioWindowSpec,
    build_wav2vec_windows_for_frames,
)
from pose_aware_roi_generator.dataset_v8_audio import AudioConditionedRoiDataset
from pose_aware_roi_generator.evaluate_v8_audio_sensitivity import (
    per_sample_masked_charbonnier,
)
from pose_aware_roi_generator.infer_v8_audio_film import load_reference_set
from pose_aware_roi_generator.model_v8_audio_film import (
    AudioFiLMDINetGenerator,
    load_visual_weights,
)
from pose_aware_roi_generator.rasterizer import GeometryRasterizer


def make_small_model() -> AudioFiLMDINetGenerator:
    return AudioFiLMDINetGenerator(
        image_size=64,
        base_channels=8,
        audio_hidden_dim=32,
        audio_fusion_hidden_dim=32,
        reference_count=5,
    )


def test_v8_audio_film_forward_and_outside_preservation() -> None:
    torch.manual_seed(21)
    model = make_small_model()
    source = torch.rand(2, 3, 64, 64)
    reference = torch.rand(2, 5, 3, 64, 64)
    geometry = torch.rand(2, 81)
    pose = torch.rand(2, 6)
    audio = torch.rand(2, 3, 7, 768)
    out = model(source, reference, geometry, pose, audio)

    assert out["rgb"].shape == source.shape
    assert out["audio_embedding"].shape == (2, 32)
    assert out["audio_fusion_weights"].shape == (2, 3)
    assert out["geometry_lip_mask"].shape == (2, 1, 64, 64)

    support = torch.nn.functional.max_pool2d(
        out["hole_mask"],
        kernel_size=11,
        stride=1,
        padding=5,
    )
    outside = (support == 0).expand_as(source)
    assert torch.equal(out["rgb"][outside], source[outside])


def test_v8_audio_path_receives_gradient() -> None:
    torch.manual_seed(22)
    model = make_small_model()
    source = torch.rand(2, 3, 64, 64)
    reference = torch.rand(2, 5, 3, 64, 64)
    geometry = torch.rand(2, 81)
    pose = torch.rand(2, 6)
    audio = torch.rand(2, 3, 7, 768)
    model(source, reference, geometry, pose, audio)["rgb"].mean().backward()

    gradient = model.audio_encoder.frame_proj[0].weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_single_reference_checkpoint_expands_to_five_references(
    tmp_path: Path,
) -> None:
    torch.manual_seed(23)
    single = AudioFiLMDINetGenerator(
        image_size=64,
        base_channels=8,
        audio_hidden_dim=32,
        audio_fusion_hidden_dim=32,
        reference_count=1,
    ).eval()
    checkpoint = tmp_path / "single_reference.pth"
    torch.save({"model": single.state_dict()}, checkpoint)
    multi = make_small_model().eval()

    missing, unexpected = load_visual_weights(
        multi,
        str(checkpoint),
        torch.device("cpu"),
    )

    assert not missing
    assert not unexpected
    source = torch.rand(1, 3, 64, 64)
    reference = torch.rand(1, 1, 3, 64, 64)
    geometry = torch.rand(1, 81)
    pose = torch.rand(1, 6)
    audio = torch.rand(1, 3, 7, 768)
    with torch.inference_mode():
        single_rgb = single(
            source,
            reference,
            geometry,
            pose,
            audio,
        )["rgb"]
        multi_rgb = multi(
            source,
            reference.expand(-1, 5, -1, -1, -1),
            geometry,
            pose,
            audio,
        )["rgb"]
    assert torch.allclose(single_rgb, multi_rgb, atol=1e-6)


def test_exact_alignment_raster_is_independent_of_pose() -> None:
    canonical = torch.tensor(
        [[-0.5, 0.0], [-0.2, -0.15], [0.2, 0.15], [0.5, 0.0]],
        dtype=torch.float32,
    )
    points = canonical.repeat(10, 1)
    geometry = torch.cat([points.flatten(), torch.tensor([0.4])])[None]
    alignment = torch.tensor(
        [[31.0, 37.0, 42.0, np.sin(0.37), np.cos(0.37)]],
        dtype=torch.float32,
    )
    pose_a = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]])
    pose_b = torch.tensor([[0.8, 0.2, -0.6, 0.4, 0.9, -0.1]])
    rasterizer = GeometryRasterizer(
        image_size=64,
        use_mouth_topology=True,
    )

    pixels_a = rasterizer(
        geometry,
        pose_a,
        mouth_alignment5=alignment,
    )["pixel_points"]
    pixels_b = rasterizer(
        geometry,
        pose_b,
        mouth_alignment5=alignment,
    )["pixel_points"]

    assert torch.allclose(pixels_a, pixels_b, atol=1e-6)
    expected_first_x = 31.0 + 42.0 * (-0.5 * np.cos(0.37))
    expected_first_y = 37.0 + 42.0 * (-0.5 * np.sin(0.37))
    assert torch.allclose(
        pixels_a[0, 0],
        torch.tensor(
            [expected_first_x, expected_first_y],
            dtype=pixels_a.dtype,
        ),
        atol=1e-5,
    )


def test_frontal2d_projection_raster_is_independent_of_pose() -> None:
    points = np.stack(
        [
            np.linspace(-0.5, 0.5, 40),
            np.sin(np.linspace(0.0, 2.0 * np.pi, 40)) * 0.15,
        ],
        axis=1,
    ).astype(np.float32)
    geometry = torch.from_numpy(
        np.concatenate([points.reshape(-1), np.asarray([0.4], np.float32)])
    )[None]
    projection = np.concatenate(
        [
            np.eye(3, dtype=np.float32).reshape(-1),
            np.zeros(3, dtype=np.float32),
            np.asarray([0.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32),
            np.zeros(40, dtype=np.float32),
            np.asarray([40.0, 0.0, 32.0, 0.0, 40.0, 32.0], np.float32),
        ]
    )[None]
    pose_a = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]])
    pose_b = torch.tensor([[0.8, 0.2, -0.6, 0.4, 0.9, -0.1]])
    rasterizer = GeometryRasterizer(image_size=64, use_mouth_topology=True)

    pixels_a = rasterizer(
        geometry,
        pose_a,
        mouth_projection63=torch.from_numpy(projection),
    )["pixel_points"]
    pixels_b = rasterizer(
        geometry,
        pose_b,
        mouth_projection63=torch.from_numpy(projection),
    )["pixel_points"]

    expected = torch.from_numpy(points) * 40.0 + 32.0
    assert torch.allclose(pixels_a[0], expected, atol=1e-5)
    assert torch.allclose(pixels_a, pixels_b, atol=1e-6)


def test_v8_dataset_loads_frame_aligned_mouth_alignment(
    tmp_path: Path,
) -> None:
    roi_root = tmp_path / "Image"
    geometry_root = tmp_path / "geometry"
    pose_root = tmp_path / "pose"
    audio_root = tmp_path / "features"
    alignment_root = tmp_path / "roi_metadata"
    for directory in (
        roi_root / "P1_roi",
        geometry_root / "P1_1",
        pose_root / "P1_1",
        audio_root / "P1_16khz",
        alignment_root / "P1_roi" / "P1_1",
    ):
        directory.mkdir(parents=True)

    alignments = np.asarray(
        [
            [30.0, 31.0, 40.0, 0.0, 1.0],
            [32.0, 35.0, 42.0, 0.1, 0.995],
        ],
        dtype=np.float32,
    )
    for frame_idx in range(2):
        Image.new("RGB", (64, 64), (80 + frame_idx, 100, 120)).save(
            roi_root / "P1_roi" / f"P1_1_f{frame_idx:06d}.jpg"
        )
        np.save(
            geometry_root / "P1_1" / f"P1_1_f{frame_idx:06d}_mask.npy",
            np.zeros(81, dtype=np.float32),
        )
        np.save(
            pose_root / "P1_1" / f"P1_1_f{frame_idx:06d}_mask.npy",
            np.asarray([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32),
        )
    np.save(
        audio_root / "P1_16khz" / "P1_1_c.npy",
        np.zeros((8, 768), dtype=np.float32),
    )
    np.save(
        alignment_root / "P1_roi" / "P1_1" / "mouth_alignment5.npy",
        alignments,
    )
    lip_landmarks = np.zeros((2, 40, 2), dtype=np.float32)
    lip_landmarks[:, :, 0] = np.linspace(20.0, 44.0, 40)
    lip_landmarks[:, :, 1] = np.linspace(26.0, 38.0, 40)
    np.save(
        alignment_root / "P1_roi" / "P1_1" / "lip_landmarks_roi.npy",
        lip_landmarks,
    )
    (
        alignment_root / "P1_roi" / "P1_1" / "_COMPLETE.json"
    ).write_text(
        json.dumps({"clip_id": "P1_1", "frame_count": 2}),
        encoding="utf-8",
    )
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps({"train": ["P1_1"]}), encoding="utf-8")

    dataset = AudioConditionedRoiDataset(
        roi_root=roi_root,
        geometry_root=geometry_root,
        pose_root=pose_root,
        audio_feature_root=audio_root,
        mouth_alignment_root=alignment_root,
        split_path=split_path,
        split_name="train",
        image_size=64,
        source_swap_probability=0.0,
        require_mouth_alignment=True,
    )

    assert len(dataset) == 2
    assert dataset.compact_hdtf_index
    assert isinstance(dataset.indices, range)
    assert len(dataset.base.items.clips) == 1
    assert dataset[1]["reference"].shape == (5, 3, 64, 64)
    assert dataset[1]["reference_frame_idx"].shape == (5,)
    assert torch.allclose(
        dataset[1]["mouth_alignment5"],
        torch.from_numpy(alignments[1]),
    )


def test_v8_dataset_loads_frame_aligned_mouth_projection(
    tmp_path: Path,
) -> None:
    roi_root = tmp_path / "Image"
    geometry_root = tmp_path / "geometry"
    pose_root = tmp_path / "pose"
    audio_root = tmp_path / "features"
    old_metadata_root = tmp_path / "roi_metadata"
    projection_root = tmp_path / "roi_metadata_frontal2d_v2"
    for directory in (
        roi_root / "P1_roi",
        geometry_root / "P1_1",
        pose_root / "P1_1",
        audio_root / "P1_16khz",
        old_metadata_root / "P1_roi" / "P1_1",
        projection_root / "P1_roi" / "P1_1",
    ):
        directory.mkdir(parents=True)

    projections = np.zeros((2, 63), dtype=np.float32)
    projections[:, :9] = np.eye(3, dtype=np.float32).reshape(1, 9)
    projections[:, 12:17] = np.asarray(
        [0.0, 0.0, 1.0, 0.0, 1.0],
        dtype=np.float32,
    )
    projections[:, 57:63] = np.asarray(
        [40.0, 0.0, 32.0, 0.0, 40.0, 32.0],
        dtype=np.float32,
    )
    for frame_idx in range(2):
        stem = f"P1_1_f{frame_idx:06d}"
        Image.new("RGB", (64, 64), (80 + frame_idx, 100, 120)).save(
            roi_root / "P1_roi" / f"{stem}.jpg"
        )
        np.save(
            geometry_root / "P1_1" / f"{stem}_mask.npy",
            np.zeros(81, dtype=np.float32),
        )
        np.save(
            pose_root / "P1_1" / f"{stem}_mask.npy",
            np.asarray([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32),
        )
    np.save(
        audio_root / "P1_16khz" / "P1_1_c.npy",
        np.zeros((8, 768), dtype=np.float32),
    )
    np.save(
        projection_root / "P1_roi" / "P1_1" / "mouth_projection63.npy",
        projections,
    )
    np.save(
        projection_root / "P1_roi" / "P1_1" / "lip_landmarks_roi.npy",
        np.zeros((2, 40, 2), dtype=np.float32),
    )
    marker = json.dumps({"clip_id": "P1_1", "frame_count": 2})
    (old_metadata_root / "P1_roi" / "P1_1" / "_COMPLETE.json").write_text(
        marker,
        encoding="utf-8",
    )
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps({"train": ["P1_1"]}), encoding="utf-8")

    dataset = AudioConditionedRoiDataset(
        roi_root=roi_root,
        geometry_root=geometry_root,
        pose_root=pose_root,
        audio_feature_root=audio_root,
        mouth_projection_root=projection_root,
        split_path=split_path,
        split_name="train",
        image_size=64,
        source_swap_probability=0.0,
        require_mouth_projection=True,
    )

    assert len(dataset) == 2
    assert dataset[1]["reference"].shape == (5, 3, 64, 64)
    assert torch.allclose(
        dataset[1]["mouth_projection63"],
        torch.from_numpy(projections[1]),
    )


def test_wav2vec_window_alignment_and_shape() -> None:
    features = np.arange(20 * 8, dtype=np.float32).reshape(20, 8)
    spec = AudioWindowSpec(
        feature_dim=8,
        video_to_audio_scale=2.0,
        contexts=(1, 2, 3),
        speed_aware=False,
    )
    windows, centers = build_wav2vec_windows_for_frames(
        features,
        np.asarray([0, 3, 20]),
        spec,
    )

    assert windows.shape == (3, 3, 7, 8)
    assert centers.tolist() == [0, 6, 19]
    assert np.array_equal(windows[0, :, 3], features[0][None].repeat(3, axis=0))
    assert np.array_equal(windows[-1, :, 3], features[-1][None].repeat(3, axis=0))


def test_random_reference_set_is_seeded_and_has_five_unique_frames(
    tmp_path: Path,
) -> None:
    roi_root = tmp_path / "Image"
    roi_dir = roi_root / "P1_roi"
    roi_dir.mkdir(parents=True)
    for frame_idx in range(8):
        Image.new("RGB", (64, 64), (frame_idx * 20, 80, 120)).save(
            roi_dir / f"P1_1_f{frame_idx:06d}.jpg"
        )
    args = SimpleNamespace(
        reference_sequence_root=roi_root,
        reference_video_id="P1_1",
        reference_frame_start=None,
        reference_frame_end=None,
        reference_seed=19,
        reference_roi=None,
    )

    first, first_summary = load_reference_set(args, 64, 5)
    second, second_summary = load_reference_set(args, 64, 5)

    assert first.shape == (1, 5, 3, 64, 64)
    assert torch.equal(first, second)
    assert first_summary["reference_frame_indices"] == second_summary[
        "reference_frame_indices"
    ]
    assert len(set(first_summary["reference_frame_indices"])) == 5


def test_audio_sensitivity_distance_is_per_sample() -> None:
    target = torch.zeros(2, 3, 4, 4)
    prediction = target.clone()
    prediction[0] = 0.25
    prediction[1] = 0.75
    mask = torch.zeros(2, 1, 4, 4)
    mask[:, :, 1:3, 1:3] = 1.0

    distances = per_sample_masked_charbonnier(prediction, target, mask)

    assert distances.shape == (2,)
    assert torch.allclose(
        distances,
        torch.tensor([0.250002, 0.750001]),
        atol=1e-5,
    )
