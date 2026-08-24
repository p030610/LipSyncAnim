from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import torch


ARCHITECTURE_ID: Final = "lower_face_lnet_v1_wav2vec_exclusive"
IMAGE_HEIGHT: Final = 256
IMAGE_WIDTH: Final = 320
REFERENCE_COUNT: Final = 5
AUDIO_WINDOW: Final = 17
AUDIO_DIM: Final = 768
POINT_COUNT: Final = 93
GEOMETRY_DIM: Final = 81
MASK_TOLERANCE: Final = 1e-6
V5_MASK_NAMES: Final = (
    "source_lip_support_mask",
    "target_lip_support_mask",
    "direct_rgb_ownership_mask",
    "safe_reference_skin_mask",
    "mouth_skin_transition_mask",
    "edit_union_mask",
    "alpha_target_mask",
    "nose_exclusion_mask",
)


class LNetV1ContractError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class LNetV1ModelBatch:
    source_rgb: torch.Tensor
    source_masked: torch.Tensor
    references_rgb: torch.Tensor
    references_skin_rgb: torch.Tensor
    target_points_px: torch.Tensor
    reference_points_px: torch.Tensor
    geometry81: torch.Tensor
    source_lip_support_mask: torch.Tensor
    target_lip_support_mask: torch.Tensor
    direct_rgb_ownership_mask: torch.Tensor
    safe_reference_skin_mask: torch.Tensor
    mouth_skin_transition_mask: torch.Tensor
    edit_union_mask: torch.Tensor
    alpha_target_mask: torch.Tensor
    nose_exclusion_mask: torch.Tensor
    audio_window: torch.Tensor


@dataclass(frozen=True, slots=True)
class Wav2VecWindow:
    indices: tuple[int, ...]
    valid_mask: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class LNetV1CheckpointMetadata:
    architecture_id: str
    stage_id: str


def _shape(tensor: torch.Tensor) -> str:
    return str(list(tensor.shape))


def _require_tensor(batch: Mapping[str, torch.Tensor], name: str) -> torch.Tensor:
    try:
        tensor = batch[name]
    except KeyError as error:
        raise LNetV1ContractError(f"Missing required model input: {name}") from error
    if not isinstance(tensor, torch.Tensor):
        raise LNetV1ContractError(
            f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
        )
    return tensor


def _require_float_shape(
    batch: Mapping[str, torch.Tensor], name: str, expected: tuple[int | str, ...]
) -> torch.Tensor:
    tensor = _require_tensor(batch, name)
    if tensor.ndim != len(expected):
        raise LNetV1ContractError(
            f"{name} must have rank {len(expected)}, got rank {tensor.ndim} with shape {_shape(tensor)}"
        )
    actual = tuple(tensor.shape)
    matches = all(value == observed or value == "B" for value, observed in zip(expected, actual))
    if not matches:
        expected_shape = ", ".join(str(value) for value in expected)
        raise LNetV1ContractError(
            f"{name} must have shape [{expected_shape}], got {_shape(tensor)}"
        )
    if not tensor.is_floating_point():
        raise LNetV1ContractError(
            f"{name} must have a floating-point dtype, got {tensor.dtype}"
        )
    if not torch.isfinite(tensor).all():
        raise LNetV1ContractError(f"{name} must contain only finite values")
    return tensor


def _require_normalized_rgb(
    batch: Mapping[str, torch.Tensor], name: str, expected: tuple[int | str, ...]
) -> torch.Tensor:
    tensor = _require_float_shape(batch, name, expected)
    if torch.any((tensor < 0) | (tensor > 1)):
        raise LNetV1ContractError(f"{name} must have values in [0, 1]")
    return tensor


def effective_edit_support(edit_union_mask: torch.Tensor) -> torch.Tensor:
    return edit_union_mask > MASK_TOLERANCE


def validate_model_batch(batch: Mapping[str, torch.Tensor]) -> LNetV1ModelBatch:
    missing_masks = [name for name in V5_MASK_NAMES if name not in batch]
    if missing_masks:
        raise LNetV1ContractError(f"Missing required V5 masks: {missing_masks}")

    source_rgb = _require_normalized_rgb(
        batch, "source_rgb", ("B", 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    )
    source_masked = _require_normalized_rgb(
        batch, "source_masked", ("B", 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    )
    references_rgb = _require_normalized_rgb(
        batch, "references_rgb", ("B", REFERENCE_COUNT, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    )
    references_skin_rgb = _require_normalized_rgb(
        batch, "references_skin_rgb", ("B", REFERENCE_COUNT, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    )
    if "target_rgb" in batch:
        _require_normalized_rgb(batch, "target_rgb", ("B", 3, IMAGE_HEIGHT, IMAGE_WIDTH))
    target_points_px = _require_float_shape(batch, "target_points_px", ("B", POINT_COUNT, 2))
    reference_points_px = _require_float_shape(
        batch, "reference_points_px", ("B", REFERENCE_COUNT, POINT_COUNT, 2)
    )
    geometry81 = _require_float_shape(batch, "geometry81", ("B", GEOMETRY_DIM))
    masks = tuple(
        _require_float_shape(batch, name, ("B", 1, IMAGE_HEIGHT, IMAGE_WIDTH))
        for name in V5_MASK_NAMES
    )
    audio_window = _require_float_shape(batch, "audio_window", ("B", AUDIO_WINDOW, AUDIO_DIM))

    for name, mask in zip(V5_MASK_NAMES, masks):
        if torch.any((mask < -MASK_TOLERANCE) | (mask > 1 + MASK_TOLERANCE)):
            raise LNetV1ContractError(f"{name} must have values in [0, 1]")

    ownership_masks = masks[2:5]
    ownership_union = torch.cat(ownership_masks, dim=1).sum(dim=1, keepdim=True)
    if torch.any(ownership_union > 1 + MASK_TOLERANCE):
        raise LNetV1ContractError("V5 ownership masks must be mutually exclusive")
    alpha = masks[6]
    if torch.any((alpha < 0) | (alpha > 1)):
        raise LNetV1ContractError("alpha_target_mask must have values in [0, 1]")
    if torch.any(alpha > ownership_union):
        raise LNetV1ContractError("alpha_target_mask must remain inside exclusive ownership support")
    if torch.any(alpha > masks[5]):
        raise LNetV1ContractError("alpha_target_mask must remain inside edit_union_mask")
    if torch.any((masks[7] > 0) & (alpha > 0)):
        raise LNetV1ContractError("alpha_target_mask must be zero over nose_exclusion_mask")

    batch_size = source_rgb.shape[0]
    tensors = (
        ("source_masked", source_masked),
        ("references_rgb", references_rgb),
        ("references_skin_rgb", references_skin_rgb),
        ("target_points_px", target_points_px),
        ("reference_points_px", reference_points_px),
        ("geometry81", geometry81),
        *zip(V5_MASK_NAMES, masks),
        ("audio_window", audio_window),
    )
    for name, tensor in tensors:
        if tensor.shape[0] != batch_size:
            raise LNetV1ContractError(
                f"{name} batch size {tensor.shape[0]} does not match source_rgb batch size {batch_size}"
            )

    return LNetV1ModelBatch(
        source_rgb=source_rgb,
        source_masked=source_masked,
        references_rgb=references_rgb,
        references_skin_rgb=references_skin_rgb,
        target_points_px=target_points_px,
        reference_points_px=reference_points_px,
        geometry81=geometry81,
        source_lip_support_mask=masks[0],
        target_lip_support_mask=masks[1],
        direct_rgb_ownership_mask=masks[2],
        safe_reference_skin_mask=masks[3],
        mouth_skin_transition_mask=masks[4],
        edit_union_mask=masks[5],
        alpha_target_mask=masks[6],
        nose_exclusion_mask=masks[7],
        audio_window=audio_window,
    )


def select_wav2vec_window(
    *,
    frame_timestamp_seconds: float,
    feature_stride_seconds: float,
    feature_count: int,
) -> Wav2VecWindow:
    if not math.isfinite(frame_timestamp_seconds) or frame_timestamp_seconds < 0:
        raise LNetV1ContractError(
            f"frame_timestamp_seconds must be finite and non-negative, got {frame_timestamp_seconds}"
        )
    if not math.isfinite(feature_stride_seconds) or feature_stride_seconds <= 0:
        raise LNetV1ContractError(
            f"feature_stride_seconds must be finite and positive, got {feature_stride_seconds}"
        )
    if feature_count < 1:
        raise LNetV1ContractError(f"feature_count must be positive, got {feature_count}")

    center = math.floor(frame_timestamp_seconds / feature_stride_seconds + 0.5)
    radius = AUDIO_WINDOW // 2
    raw_indices = tuple(center + offset for offset in range(-radius, radius + 1))
    return Wav2VecWindow(
        indices=tuple(min(max(index, 0), feature_count - 1) for index in raw_indices),
        valid_mask=tuple(0 <= index < feature_count for index in raw_indices),
    )


def validate_checkpoint_metadata(
    metadata: Mapping[str, str], *, expected_stage_id: str
) -> LNetV1CheckpointMetadata:
    architecture_id = metadata.get("architecture_id")
    if architecture_id != ARCHITECTURE_ID:
        raise LNetV1ContractError(
            f"checkpoint architecture_id must be '{ARCHITECTURE_ID}', got '{architecture_id}'"
        )
    stage_id = metadata.get("stage_id")
    if stage_id != expected_stage_id:
        raise LNetV1ContractError(
            f"checkpoint stage_id must equal resume stage '{expected_stage_id}', got '{stage_id}'"
        )
    return LNetV1CheckpointMetadata(architecture_id=architecture_id, stage_id=stage_id)


__all__ = [
    "ARCHITECTURE_ID",
    "AUDIO_DIM",
    "AUDIO_WINDOW",
    "GEOMETRY_DIM",
    "IMAGE_HEIGHT",
    "IMAGE_WIDTH",
    "MASK_TOLERANCE",
    "LNetV1CheckpointMetadata",
    "LNetV1ContractError",
    "LNetV1ModelBatch",
    "POINT_COUNT",
    "REFERENCE_COUNT",
    "V5_MASK_NAMES",
    "Wav2VecWindow",
    "effective_edit_support",
    "select_wav2vec_window",
    "validate_checkpoint_metadata",
    "validate_model_batch",
]
