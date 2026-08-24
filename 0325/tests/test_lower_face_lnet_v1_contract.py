from __future__ import annotations

import importlib
import re

import pytest
import torch

from lower_face_generator_v2.texture_v5 import LowerFaceTextureV5Config


def _contract():
    return importlib.import_module("lower_face_generator_v2.contract_lnet_v1")


def _batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    height, width, references = 256, 320, 5
    rgb = torch.zeros(batch_size, 3, height, width)
    mask = torch.zeros(batch_size, 1, height, width)
    target_points = torch.zeros(batch_size, 93, 2)
    return {
        "source_rgb": rgb,
        "source_masked": rgb.clone(),
        "target_rgb": rgb.clone(),
        "references_rgb": torch.zeros(batch_size, references, 3, height, width),
        "references_skin_rgb": torch.zeros(batch_size, references, 3, height, width),
        "target_points_px": target_points,
        "reference_points_px": target_points[:, None].expand(-1, references, -1, -1).clone(),
        "geometry81": torch.zeros(batch_size, 81),
        "source_lip_support_mask": mask.clone(),
        "target_lip_support_mask": mask.clone(),
        "direct_rgb_ownership_mask": mask.clone(),
        "safe_reference_skin_mask": mask.clone(),
        "mouth_skin_transition_mask": mask.clone(),
        "edit_union_mask": mask.clone(),
        "alpha_target_mask": mask.clone(),
        "nose_exclusion_mask": mask.clone(),
        "audio_window": torch.zeros(batch_size, 17, 768),
    }


def test_v5_defaults_remain_256x320_with_five_references_and_contract_imports() -> None:
    config = LowerFaceTextureV5Config()

    assert (config.image_height, config.image_width, config.reference_count) == (256, 320, 5)
    contract = _contract()
    assert contract.ARCHITECTURE_ID == "lower_face_lnet_v1_wav2vec_exclusive"
    assert contract.validate_model_batch(_batch()).audio_window.shape == (2, 17, 768)


@pytest.mark.parametrize(
    ("audio", "message"),
    [
        (
            torch.zeros(2, 1, 17, 768),
            "audio_window must have rank 3, got rank 4 with shape [2, 1, 17, 768]",
        ),
        (
            torch.zeros(2, 17, 767),
            "audio_window must have shape [B, 17, 768], got [2, 17, 767]",
        ),
        (
            torch.zeros(2, 17, 768, dtype=torch.int64),
            "audio_window must have a floating-point dtype, got torch.int64",
        ),
    ],
)
def test_validate_model_batch_rejects_malformed_audio(audio: torch.Tensor, message: str) -> None:
    batch = _batch()
    batch["audio_window"] = audio

    with pytest.raises(_contract().LNetV1ContractError, match=rf"^{re.escape(message)}$"):
        _contract().validate_model_batch(batch)


@pytest.mark.parametrize(
    "name",
    (
        "source_rgb",
        "source_masked",
        "target_rgb",
        "references_rgb",
        "references_skin_rgb",
        "target_points_px",
        "reference_points_px",
        "geometry81",
        *_contract().V5_MASK_NAMES,
        "audio_window",
    ),
)
@pytest.mark.parametrize("value", (float("nan"), float("inf")))
def test_validate_model_batch_rejects_nonfinite_floating_inputs(name: str, value: float) -> None:
    batch = _batch()
    batch[name].flatten()[0] = value

    with pytest.raises(
        _contract().LNetV1ContractError,
        match=rf"^{name} must contain only finite values$",
    ):
        _contract().validate_model_batch(batch)


@pytest.mark.parametrize(
    "name",
    ("source_rgb", "source_masked", "target_rgb", "references_rgb", "references_skin_rgb"),
)
@pytest.mark.parametrize("value", (1.25, -0.25))
def test_validate_model_batch_rejects_non_normalized_rgb(name: str, value: float) -> None:
    batch = _batch()
    batch[name].flatten()[0] = value

    with pytest.raises(
        _contract().LNetV1ContractError,
        match=rf"^{name} must have values in \[0, 1\]$",
    ):
        _contract().validate_model_batch(batch)


def test_validate_model_batch_accepts_normalized_rgb_boundaries() -> None:
    batch = _batch()
    for name in ("source_rgb", "source_masked", "target_rgb", "references_rgb", "references_skin_rgb"):
        batch[name].flatten()[0] = 1

    validated = _contract().validate_model_batch(batch)

    assert validated.source_rgb.flatten()[0].item() == 1


@pytest.mark.parametrize(
    ("name", "value"),
    (
        ("direct_rgb_ownership_mask", -0.0005),
        ("direct_rgb_ownership_mask", 1.0005),
        ("safe_reference_skin_mask", 1.0005),
        ("mouth_skin_transition_mask", 1.0005),
    ),
)
def test_validate_model_batch_rejects_out_of_range_ownership_values(
    name: str, value: float
) -> None:
    batch = _batch()
    batch[name].flatten()[0] = value

    with pytest.raises(
        _contract().LNetV1ContractError,
        match=rf"^{name} must have values in \[0, 1\]$",
    ):
        _contract().validate_model_batch(batch)


def test_validate_model_batch_rejects_overlapping_ownership_masks() -> None:
    batch = _batch()
    batch["direct_rgb_ownership_mask"].flatten()[0] = 0.75
    batch["safe_reference_skin_mask"].flatten()[0] = 0.5

    with pytest.raises(
        _contract().LNetV1ContractError,
        match=r"^V5 ownership masks must be mutually exclusive$",
    ):
        _contract().validate_model_batch(batch)


def test_validate_model_batch_preserves_exclusive_soft_ownership_masks() -> None:
    batch = _batch()
    batch["direct_rgb_ownership_mask"].flatten()[0] = 0.25
    batch["safe_reference_skin_mask"].flatten()[0] = 0.5
    batch["mouth_skin_transition_mask"].flatten()[0] = 0.25

    validated = _contract().validate_model_batch(batch)

    assert validated.direct_rgb_ownership_mask.flatten()[0].item() == 0.25
    assert validated.safe_reference_skin_mask.flatten()[0].item() == 0.5
    assert validated.mouth_skin_transition_mask.flatten()[0].item() == 0.25


def test_validate_model_batch_rejects_bad_full_reference_count() -> None:
    batch = _batch()
    batch["references_rgb"] = torch.zeros(2, 4, 3, 256, 320)

    with pytest.raises(
        _contract().LNetV1ContractError,
        match=r"^references_rgb must have shape \[B, 5, 3, 256, 320\], got \[2, 4, 3, 256, 320\]$",
    ):
        _contract().validate_model_batch(batch)


def test_validate_model_batch_rejects_missing_required_v5_mask() -> None:
    batch = _batch()
    del batch["alpha_target_mask"]

    with pytest.raises(
        _contract().LNetV1ContractError,
        match=r"^Missing required V5 masks: \['alpha_target_mask'\]$",
    ):
        _contract().validate_model_batch(batch)


def test_timestamp_centered_wav2vec_window_clamps_and_marks_padding() -> None:
    window = _contract().select_wav2vec_window(
        frame_timestamp_seconds=0.1,
        feature_stride_seconds=0.02,
        feature_count=10,
    )

    assert window.indices == (0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9, 9)
    assert window.valid_mask == (
        False,
        False,
        False,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
    )


def test_checkpoint_metadata_rejects_wrong_architecture_and_cross_stage_resume() -> None:
    contract = _contract()

    with pytest.raises(
        contract.LNetV1ContractError,
        match="^checkpoint architecture_id must be 'lower_face_lnet_v1_wav2vec_exclusive', got 'legacy_v5'$",
    ):
        contract.validate_checkpoint_metadata(
            {"architecture_id": "legacy_v5", "stage_id": "M1"}, expected_stage_id="M1"
        )
    with pytest.raises(
        contract.LNetV1ContractError,
        match="^checkpoint stage_id must equal resume stage 'M1', got 'M0'$",
    ):
        contract.validate_checkpoint_metadata(
            {"architecture_id": contract.ARCHITECTURE_ID, "stage_id": "M0"},
            expected_stage_id="M1",
        )

    metadata = contract.validate_checkpoint_metadata(
        {"architecture_id": contract.ARCHITECTURE_ID, "stage_id": "M1"},
        expected_stage_id="M1",
    )
    assert metadata.architecture_id == contract.ARCHITECTURE_ID
    assert metadata.stage_id == "M1"
