from __future__ import annotations
# noqa: SIZE_OK - T3 production-sidecar regressions remain in the assigned test module.

import json
import hashlib
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from lower_face_generator_v2.contract_lnet_v1 import validate_model_batch
from lower_face_generator_v2.dataset_lnet_v1 import LowerFaceLNetV1Dataset
from lower_face_generator_v2.dataset_v5 import LowerFaceTextureDatasetV5
from lower_face_generator_v2.index_lnet_v1 import (
    LNET_V1_INDEX_VERSION,
    LNetV1IndexError,
    build_lnet_v1_index,
    load_lnet_v1_index,
)
from lower_face_generator_v2.mask_cache_v5 import (
    MASK_CACHE_V5_BINARY_NAMES,
    MASK_CACHE_V5_VERSION,
    encode_mask_chunk_v5,
)


def _write_clip(root: Path, identity: str, split: str, *, frames: int = 24) -> dict[str, str | int | float]:
    clip_id = f"{identity}_0"
    clip_root = root / split / identity / clip_id
    crop_root = clip_root / "crops"
    cache_root = root / "masks" / split / identity / clip_id
    crop_root.mkdir(parents=True)
    cache_root.mkdir(parents=True)
    points = np.zeros((frames, 93, 2), dtype=np.float32)
    geometry = np.zeros((frames, 81), dtype=np.float32)
    masks: list[dict[str, np.ndarray]] = []
    for frame in range(frames):
        points[frame, :, 0] = np.arange(93, dtype=np.float32) + 50 + frame / 10
        points[frame, :, 1] = np.arange(93, dtype=np.float32) / 2 + 120
        geometry[frame] = frame
        image = np.full((256, 320, 3), frame, dtype=np.uint8)
        assert cv2.imwrite(str(crop_root / f"{clip_id}_f{frame:06d}.jpg"), image)
        binary = np.zeros((256, 320), dtype=np.float32)
        binary[140:180, 120:200] = 1
        frame_masks = {name: binary.copy() for name in MASK_CACHE_V5_BINARY_NAMES}
        frame_masks["safe_reference_skin"][:] = 0
        frame_masks["mouth_skin_transition"][:] = 0
        frame_masks["nose_exclusion"][:] = 0
        frame_masks["alpha_target"] = binary.copy()
        masks.append(frame_masks)
    np.save(clip_root / "points.npy", points)
    np.save(clip_root / "geometry.npy", geometry)
    audio = np.repeat(np.arange(60, dtype=np.float32)[:, None], 768, axis=1)
    np.save(clip_root / "audio.npy", audio)
    audio_path = clip_root / "source.wav"
    samples = (np.sin(np.arange(16000, dtype=np.float64) * (2 * np.pi * 220 / 16000)) * 12000).astype(np.int16)
    with wave.open(str(audio_path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(samples.tobytes())
    packed, alpha = encode_mask_chunk_v5(masks)
    np.savez_compressed(
        cache_root / "chunk_000000.npz",
        version=np.asarray(MASK_CACHE_V5_VERSION),
        image_width=np.asarray(320, dtype=np.int32),
        target_frame_start=np.asarray(0, dtype=np.int32),
        source_frame_indices=np.arange(frames, dtype=np.int32),
        target_points_px=points,
        packed_masks=packed,
        alpha_target_u8=alpha,
    )
    return {
        "version": "lower_face_completion_dataset_v2",
        "version_v5": "lower_face_mask_cache_v5_2",
        "mask_cache_format_v5": MASK_CACHE_V5_VERSION,
        "source_pairing_v5": "same_frame_reconstruction",
        "domain": "fixture",
        "identity": identity,
        "clip_id": clip_id,
        "split": split,
        "frame_count": frames,
        "fps": 25.0,
        "root": str(clip_root),
        "lower_face_points": str(clip_root / "points.npy"),
        "geometry81": str(clip_root / "geometry.npy"),
        "audio_features": str(clip_root / "audio.npy"),
        "syncnet_audio_path": str(audio_path),
        "mask_cache_v5": str(cache_root),
        "mask_cache_chunk_frames_v5": frames,
    }


@pytest.fixture()
def cache_fixture(tmp_path: Path) -> tuple[Path, Path]:
    rows = [
        _write_clip(tmp_path, "train_a", "train"),
        _write_clip(tmp_path, "train_b", "train"),
        _write_clip(tmp_path, "val_a", "val"),
        _write_clip(tmp_path, "test_a", "test"),
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    index = tmp_path / "index.json"
    build_lnet_v1_index(
        manifest,
        index,
        feature_stride_seconds=0.02,
        reference_temporal_radius=3,
        seed=523,
    )
    return manifest, index


def _model_batch(sample: dict[str, torch.Tensor | str | int | bool]) -> dict[str, torch.Tensor]:
    names = (
        "source_rgb",
        "source_masked",
        "references_rgb",
        "references_skin_rgb",
        "target_points_px",
        "reference_points_px",
        "geometry81",
        "source_lip_support_mask",
        "target_lip_support_mask",
        "direct_rgb_ownership_mask",
        "safe_reference_skin_mask",
        "mouth_skin_transition_mask",
        "edit_union_mask",
        "alpha_target_mask",
        "nose_exclusion_mask",
        "audio_window",
    )
    result: dict[str, torch.Tensor] = {}
    for name in names:
        value = sample[name]
        assert isinstance(value, torch.Tensor)
        result[name] = value.unsqueeze(0)
    return result


def test_frame_samples_are_typed_model_ready_and_dataloader_safe(cache_fixture: tuple[Path, Path]) -> None:
    manifest, index = cache_fixture
    dataset = LowerFaceLNetV1Dataset(manifest, index, "train")
    sample = next(value for value in dataset if value["tuple_type"] == "reconstruction")

    validated = validate_model_batch(_model_batch(sample))
    batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False)))

    assert validated.audio_window.shape == (1, 17, 768)
    assert sample["source_rgb"].shape == (3, 256, 320)
    assert sample["references_rgb"].shape == (5, 3, 256, 320)
    assert sample["reference_points_px"].shape == (5, 93, 2)
    assert sample["oral_cavity_mask"].shape == (1, 256, 320)
    assert sample["audio_window"].dtype == torch.float32
    assert batch["audio_window"].shape[-2:] == (17, 768)


def test_audio_uses_explicit_stride_and_reports_boundary_padding(cache_fixture: tuple[Path, Path]) -> None:
    manifest, index = cache_fixture
    dataset = LowerFaceLNetV1Dataset(manifest, index, "train")
    first = dataset.frame_sample("train_a_0", source_frame=0, driver_frame=0)
    last = dataset.frame_sample("train_a_0", source_frame=23, driver_frame=23)

    assert first["audio_window_indices"].tolist() == [0] * 9 + list(range(1, 9))
    assert first["audio_window_valid"].tolist() == [False] * 8 + [True] * 9
    assert last["audio_window_indices"][8].item() == 46
    assert last["audio_window"][8, 0].item() == 46
    assert last["audio_window_valid"].all()


@pytest.mark.parametrize("failure", ("missing", "shape", "nonfinite"))
def test_audio_boundary_rejects_missing_malformed_and_nonfinite(tmp_path: Path, failure: str) -> None:
    row = _write_clip(tmp_path, "train_a", "train")
    audio_path = Path(str(row["audio_features"]))
    if failure == "missing":
        audio_path.unlink()
    elif failure == "shape":
        np.save(audio_path, np.zeros((60, 767), dtype=np.float32))
    else:
        audio = np.zeros((60, 768), dtype=np.float32)
        audio[1, 1] = np.nan
        np.save(audio_path, audio)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(LNetV1IndexError, match="Wav2Vec"):
        build_lnet_v1_index(manifest, tmp_path / "index.json", feature_stride_seconds=0.02)


def test_stride_mismatch_and_stale_index_or_cache_fail_loudly(cache_fixture: tuple[Path, Path]) -> None:
    manifest, index = cache_fixture
    with pytest.raises(LNetV1IndexError, match="feature stride"):
        LowerFaceLNetV1Dataset(manifest, index, "train", expected_feature_stride_seconds=0.04)

    payload = json.loads(index.read_text(encoding="utf-8"))
    payload["version"] = "stale"
    index.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(LNetV1IndexError, match="index version"):
        LowerFaceLNetV1Dataset(manifest, index, "train")

    build_lnet_v1_index(manifest, index, feature_stride_seconds=0.02, reference_temporal_radius=3)
    first_row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    chunk = Path(first_row["mask_cache_v5"]) / "chunk_000000.npz"
    with np.load(chunk, allow_pickle=False) as source:
        values = {name: source[name] for name in source.files}
    values["version"] = np.asarray("stale")
    np.savez_compressed(chunk, **values)
    with pytest.raises((LNetV1IndexError, ValueError), match="V5 mask cache version|Unsupported V5|counterfactual_mask_sha256"):
        LowerFaceLNetV1Dataset(manifest, index, "train")[0]


def test_references_are_exactly_five_temporally_excluded_and_seeded(cache_fixture: tuple[Path, Path], tmp_path: Path) -> None:
    manifest, index = cache_fixture
    payload = json.loads(index.read_text(encoding="utf-8"))
    record = next(row for row in payload["records"] if row["split"] == "train")
    refs = record["reference_frames"]
    forbidden = {record["source_frame"], record["driver_frame"]}

    assert len(refs) == len(set(refs)) == 5
    assert all(all(abs(ref - frame) > 3 for frame in forbidden) for ref in refs)
    same = tmp_path / "same.json"
    changed = tmp_path / "changed.json"
    build_lnet_v1_index(manifest, same, feature_stride_seconds=0.02, reference_temporal_radius=3, seed=523)
    build_lnet_v1_index(manifest, changed, feature_stride_seconds=0.02, reference_temporal_radius=3, seed=524)
    assert index.read_bytes() == same.read_bytes()
    assert index.read_bytes() != changed.read_bytes()


def test_short_clip_rejected_instead_of_forbidden_reference_duplication(tmp_path: Path) -> None:
    row = _write_clip(tmp_path, "short", "train", frames=8)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(LNetV1IndexError, match="five temporally valid references"):
        build_lnet_v1_index(
            manifest,
            tmp_path / "index.json",
            feature_stride_seconds=0.02,
            reference_temporal_radius=3,
        )


def test_identity_leakage_is_rejected(tmp_path: Path) -> None:
    train = _write_clip(tmp_path, "same", "train")
    val = _write_clip(tmp_path, "same", "val")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(train) + "\n" + json.dumps(val) + "\n", encoding="utf-8")

    with pytest.raises(LNetV1IndexError, match="identity leakage"):
        build_lnet_v1_index(manifest, tmp_path / "index.json", feature_stride_seconds=0.02)


def test_tuple_supervision_never_marks_unaligned_rgb_valid(cache_fixture: tuple[Path, Path]) -> None:
    manifest, index = cache_fixture
    dataset = LowerFaceLNetV1Dataset(manifest, index, "train")
    flags = {str(sample["tuple_type"]): bool(sample["aligned_target_rgb_valid"]) for sample in dataset}

    assert flags == {
        "reconstruction": True,
        "cross_articulation": False,
        "reference_counterfactual": False,
        "source_counterfactual": False,
        "sequence16": True,
    }


def test_sequence16_is_contiguous_with_audio_and_stays_in_clip(cache_fixture: tuple[Path, Path]) -> None:
    manifest, index = cache_fixture
    dataset = LowerFaceLNetV1Dataset(manifest, index, "train")
    sequence = next(value for value in dataset if value["tuple_type"] == "sequence16")

    assert sequence["frame_index"].tolist() == list(range(sequence["frame_index"][0], sequence["frame_index"][0] + 16))
    assert sequence["audio_window"].shape == (16, 17, 768)
    assert sequence["source_rgb"].shape == (16, 3, 256, 320)
    assert sequence["syncnet_mel"].shape == (1, 80, 52)
    assert torch.isfinite(sequence["syncnet_mel"]).all()
    assert len(set(sequence["clip_id"])) == 1
    validate_model_batch({name: value for name, value in sequence.items() if isinstance(value, torch.Tensor)})


def test_counterfactual_references_are_real_different_identity_pixels(cache_fixture: tuple[Path, Path]) -> None:
    manifest, index = cache_fixture
    dataset = LowerFaceLNetV1Dataset(manifest, index, "train")
    sample = next(value for value in dataset if value["tuple_type"] == "reference_counterfactual")

    assert sample["counterfactual_supervision_valid"] is True
    assert sample["counterfactual_identity"] != sample["identity"]
    assert sample["counterfactual_references_rgb"].shape == (5, 3, 256, 320)
    assert sample["counterfactual_references_skin_rgb"].shape == (5, 3, 256, 320)
    assert sample["counterfactual_reference_points_px"].shape == (5, 93, 2)
    assert not torch.equal(sample["counterfactual_references_rgb"], sample["references_rgb"])


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    (
        ("same_identity", "counterfactual_identity"),
        ("wrong_count", "counterfactual_reference_frames"),
        ("missing_path", "counterfactual_reference_paths"),
        ("missing_hash", "counterfactual_reference_sha256"),
        ("mel_shape", "syncnet_mel_shape"),
        ("mel_alignment", "syncnet_mel_start"),
        ("mel_hash", "syncnet_mel_sha256"),
    ),
)
def test_index_loader_rejects_malformed_production_sidecars(
    cache_fixture: tuple[Path, Path], mutation: str, pattern: str
) -> None:
    manifest, index = cache_fixture
    payload = json.loads(index.read_text(encoding="utf-8"))
    counter = next(record for record in payload["records"] if record["split"] == "train")
    sequence = next(record for record in payload["records"] if record["tuple_type"] == "sequence16")
    if mutation == "same_identity":
        counter["counterfactual_identity"] = counter["identity"]
    elif mutation == "wrong_count":
        counter["counterfactual_reference_frames"] = counter["counterfactual_reference_frames"][:4]
    elif mutation == "missing_path":
        counter["counterfactual_reference_paths"][0] = ""
    elif mutation == "missing_hash":
        counter["counterfactual_reference_sha256"][0] = ""
    elif mutation == "mel_shape":
        sequence["syncnet_mel_shape"] = [79, 52]
    elif mutation == "mel_alignment":
        sequence["syncnet_mel_start"] += 1
    elif mutation == "mel_hash":
        sequence["syncnet_mel_sha256"] = "0" * 64
    else:
        raise AssertionError(mutation)
    index.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(LNetV1IndexError, match=pattern):
        load_lnet_v1_index(manifest, index)


def test_dataset_rejects_nonfinite_or_stale_syncnet_mel(cache_fixture: tuple[Path, Path]) -> None:
    manifest, index = cache_fixture
    payload = json.loads(index.read_text(encoding="utf-8"))
    sequence = next(record for record in payload["records"] if record["tuple_type"] == "sequence16")
    mel_path = Path(sequence["syncnet_mel_path"])
    mel = np.load(mel_path, allow_pickle=False)
    mel[0, 0] = np.nan
    np.save(mel_path, mel)
    mel_hash = hashlib.sha256(mel_path.read_bytes()).hexdigest()
    for record in payload["records"]:
        if record["syncnet_mel_path"] == str(mel_path):
            record["syncnet_mel_sha256"] = mel_hash
    index.write_text(json.dumps(payload), encoding="utf-8")

    dataset = LowerFaceLNetV1Dataset(manifest, index, "train")
    sequence_index = next(i for i, record in enumerate(dataset.records) if record["tuple_type"] == "sequence16")
    with pytest.raises(LNetV1IndexError, match="SyncNet mel"):
        dataset[sequence_index]


def test_manifest_hash_tampering_is_rejected(cache_fixture: tuple[Path, Path]) -> None:
    manifest, index = cache_fixture
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("\n")

    with pytest.raises(LNetV1IndexError, match="manifest hash"):
        LowerFaceLNetV1Dataset(manifest, index, "train")


def test_index_contract_version_is_current(cache_fixture: tuple[Path, Path]) -> None:
    _, index = cache_fixture
    payload = json.loads(index.read_text(encoding="utf-8"))
    assert payload["version"] == LNET_V1_INDEX_VERSION


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    (
        ("missing_supervision", "records\\[0\\]\\.supervision"),
        ("missing_split", "records\\[0\\]\\.split"),
        ("negative_radius", "reference_temporal_radius"),
        ("scalar_record", "records\\[0\\]"),
        ("bad_frame_type", "records\\[0\\]\\.source_frame"),
        ("bad_tuple_type", "records\\[0\\]\\.tuple_type"),
        ("bad_split", "records\\[0\\]\\.split"),
        ("bad_supervision_boolean", "records\\[0\\]\\.supervision\\.audio"),
        ("bad_reference_type", "records\\[0\\]\\.reference_frames\\[0\\]"),
    ),
)
def test_index_loader_rejects_malformed_record_shapes_at_boundary(
    cache_fixture: tuple[Path, Path],
    mutation: str,
    pattern: str,
) -> None:
    manifest, index = cache_fixture
    payload = json.loads(index.read_text(encoding="utf-8"))
    record = payload["records"][0]

    if mutation == "missing_supervision":
        del record["supervision"]
    elif mutation == "missing_split":
        del record["split"]
    elif mutation == "negative_radius":
        payload["reference_temporal_radius"] = -1
    elif mutation == "scalar_record":
        payload["records"][0] = 7
    elif mutation == "bad_frame_type":
        record["source_frame"] = "zero"
    elif mutation == "bad_tuple_type":
        record["tuple_type"] = "unknown"
    elif mutation == "bad_split":
        record["split"] = "unknown"
    elif mutation == "bad_supervision_boolean":
        record["supervision"]["audio"] = 1
    elif mutation == "bad_reference_type":
        record["reference_frames"][0] = "zero"
    else:
        raise AssertionError(f"Unknown mutation {mutation!r}")

    index.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(LNetV1IndexError, match=pattern):
        load_lnet_v1_index(manifest, index)


def test_legacy_v5_dataset_characterization_remains_green(cache_fixture: tuple[Path, Path]) -> None:
    manifest, _ = cache_fixture
    legacy = LowerFaceTextureDatasetV5(manifest, "train")

    sample = legacy[0]

    assert sample["source_rgb"].shape == (3, 256, 320)
    assert sample["references_rgb"].shape == (5, 3, 256, 320)
    assert sample["target_points_px"].shape == (93, 2)
    assert sample["coordinate_mode"] == "same_frame_reconstruction"
