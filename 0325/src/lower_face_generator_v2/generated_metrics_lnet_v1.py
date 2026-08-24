from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Protocol

import numpy as np
import torch
import torch.nn.functional as functional


LPIPS_PACKAGE: Final = "lpips==0.1.4"
LPIPS_BACKBONE: Final = "alex"
LPIPS_INPUT_RANGE: Final = "[-1,1]"
BRANCH_HEAD_NAMES: Final = ("direct_mouth_rgb", "reference_skin_rgb", "transition_rgb")


class EvaluationContractError(ValueError):
    pass


class PerceptualModel(Protocol):
    def __call__(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True, slots=True)
class ReconstructionMetrics:
    surface: str
    editable_mse: float
    mouth_mse: float
    editable_ssim: float
    mouth_ssim: float
    editable_psnr: float
    mouth_psnr: float
    editable_lpips_alex: float | None = None
    mouth_lpips_alex: float | None = None
    lip_lmd: float | None = None
    temporal_lpips_velocity_error: float | None = None
    landmark_velocity_error: float | None = None
    laplacian_energy_ratio: float | None = None
    high_frequency_energy_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class BranchMetric:
    head: str
    support_pixels: int
    mse: float


def _rgb(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 4 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise EvaluationContractError(f"{name} must be finite [F,3,H,W] RGB")
    return array


def _support(value: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    mask = np.asarray(value, dtype=np.float64)
    if mask.shape != (shape[0], 1, shape[2], shape[3]):
        raise EvaluationContractError(f"{name} support shape is malformed")
    if not np.isfinite(mask).all() or np.any((mask != 0) & (mask != 1)):
        raise EvaluationContractError(f"{name} support must be finite and binary")
    if not np.any(mask):
        raise EvaluationContractError(f"{name} support is empty")
    return mask


def _masked_mean(values: np.ndarray, support: np.ndarray) -> float:
    return float((values * support).sum() / (support.sum() * values.shape[1]))


def _spatial_ssim(prediction: np.ndarray, target: np.ndarray, support: np.ndarray) -> float:
    predicted = torch.from_numpy(prediction).float()
    expected = torch.from_numpy(target).float()
    mask = torch.from_numpy(support).float()
    mean_prediction = functional.avg_pool2d(predicted, 11, 1, 5)
    mean_target = functional.avg_pool2d(expected, 11, 1, 5)
    prediction_variance = functional.avg_pool2d(predicted.square(), 11, 1, 5) - mean_prediction.square()
    target_variance = functional.avg_pool2d(expected.square(), 11, 1, 5) - mean_target.square()
    covariance = functional.avg_pool2d(predicted * expected, 11, 1, 5) - mean_prediction * mean_target
    c1, c2 = 0.01**2, 0.03**2
    score = (
        (2 * mean_prediction * mean_target + c1) * (2 * covariance + c2)
        / ((mean_prediction.square() + mean_target.square() + c1)
           * (prediction_variance + target_variance + c2)).clamp_min(1e-8)
    ).mean(1, keepdim=True)
    return float((score * mask).sum() / mask.sum())


def _psnr(mse: float) -> float:
    return -10.0 * math.log10(max(mse, 1e-12))


def masked_reconstruction_metrics(
    completed: np.ndarray,
    target: np.ndarray,
    edit_union: np.ndarray,
    mouth_support: np.ndarray,
) -> ReconstructionMetrics:
    predicted = _rgb(completed, "completed_lower_face")
    expected = _rgb(target, "target")
    if predicted.shape != expected.shape:
        raise EvaluationContractError("completed lower face and target shapes differ")
    editable = _support(edit_union, predicted.shape, "edit_union")
    mouth = _support(mouth_support, predicted.shape, "mouth")
    if np.any(mouth > editable):
        raise EvaluationContractError("mouth support escapes fixed edit_union")
    squared = np.square(predicted - expected)
    editable_mse = _masked_mean(squared, editable)
    mouth_mse = _masked_mean(squared, mouth)
    return ReconstructionMetrics(
        surface="completed_lower_face_pre_alpha",
        editable_mse=editable_mse,
        mouth_mse=mouth_mse,
        editable_ssim=_spatial_ssim(predicted, expected, editable),
        mouth_ssim=_spatial_ssim(predicted, expected, mouth),
        editable_psnr=_psnr(editable_mse),
        mouth_psnr=_psnr(mouth_mse),
    )


def branch_head_metrics(
    heads: np.ndarray,
    target: np.ndarray,
    ownership: np.ndarray,
) -> tuple[BranchMetric, ...]:
    expected = _rgb(target, "target")
    predicted = np.asarray(heads, dtype=np.float64)
    masks = np.asarray(ownership, dtype=np.float64)
    if predicted.shape != (expected.shape[0], 3, 3, expected.shape[2], expected.shape[3]):
        raise EvaluationContractError("branch heads must be [F,3,3,H,W]")
    if masks.shape != (expected.shape[0], 3, expected.shape[2], expected.shape[3]):
        raise EvaluationContractError("ownership must be [F,3,H,W]")
    if not np.isfinite(predicted).all() or not np.isfinite(masks).all():
        raise EvaluationContractError("branch arrays must be finite")
    if np.any((masks != 0) & (masks != 1)):
        raise EvaluationContractError("branch ownership must be binary")
    result: list[BranchMetric] = []
    for index, name in enumerate(BRANCH_HEAD_NAMES):
        support = masks[:, index : index + 1]
        if not np.any(support):
            raise EvaluationContractError(f"{name} ownership support is empty")
        squared = np.square(predicted[:, index] - expected)
        result.append(BranchMetric(name, int(support.sum()), _masked_mean(squared, support)))
    return tuple(result)


def target_filled_lpips_inputs(
    prediction: torch.Tensor,
    target: torch.Tensor,
    support: torch.Tensor,
    crop: tuple[int, int, int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 3:
        raise EvaluationContractError("LPIPS RGB arrays must share [F,3,H,W]")
    if support.shape != (prediction.shape[0], 1, prediction.shape[2], prediction.shape[3]):
        raise EvaluationContractError("LPIPS support shape is malformed")
    top, bottom, left, right = crop
    if not (0 <= top < bottom <= prediction.shape[2] and 0 <= left < right <= prediction.shape[3]):
        raise EvaluationContractError("LPIPS crop is malformed")
    mask = support.to(dtype=prediction.dtype)
    filled = prediction * mask + target * (1 - mask)
    return filled[:, :, top:bottom, left:right], target[:, :, top:bottom, left:right]


def official_lpips(
    perceptual: PerceptualModel,
    prediction: np.ndarray,
    target: np.ndarray,
    support: np.ndarray,
    crop: tuple[int, int, int, int],
) -> float:
    predicted = torch.from_numpy(_rgb(prediction, "LPIPS prediction")).float()
    expected = torch.from_numpy(_rgb(target, "LPIPS target")).float()
    mask = torch.from_numpy(_support(support, predicted.shape, "LPIPS")).float()
    filled, carrier = target_filled_lpips_inputs(predicted, expected, mask, crop)
    values = perceptual(filled * 2 - 1, carrier * 2 - 1).flatten()
    if not torch.isfinite(values).all():
        raise EvaluationContractError("LPIPS produced non-finite values")
    return float(values.mean())


def target_relative_temporal_lpips(
    perceptual: PerceptualModel,
    prediction: np.ndarray,
    target: np.ndarray,
    support: np.ndarray,
    crop: tuple[int, int, int, int],
) -> float:
    predicted = torch.from_numpy(_rgb(prediction, "temporal LPIPS prediction")).float()
    expected = torch.from_numpy(_rgb(target, "temporal LPIPS target")).float()
    mask = torch.from_numpy(_support(support, predicted.shape, "temporal LPIPS")).float()
    if len(predicted) < 2:
        return 0.0
    filled, carrier = target_filled_lpips_inputs(predicted, expected, mask, crop)
    generated_velocity = perceptual(filled[1:] * 2 - 1, filled[:-1] * 2 - 1).flatten()
    target_velocity = perceptual(carrier[1:] * 2 - 1, carrier[:-1] * 2 - 1).flatten()
    difference = (generated_velocity - target_velocity).abs()
    if not torch.isfinite(difference).all():
        raise EvaluationContractError("temporal LPIPS produced non-finite values")
    return float(difference.mean())


def lip_landmark_metrics(predicted: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    output = np.asarray(predicted, dtype=np.float64)
    expected = np.asarray(target, dtype=np.float64)
    if output.shape != expected.shape or output.ndim != 3 or output.shape[2] != 2:
        raise EvaluationContractError("lip landmarks must share [F,P,2]")
    if not np.isfinite(output).all() or not np.isfinite(expected).all():
        raise EvaluationContractError("lip landmarks must be finite")
    lmd = float(np.linalg.norm(output - expected, axis=2).mean())
    velocity = 0.0 if len(output) < 2 else float(
        np.linalg.norm(np.diff(output, axis=0) - np.diff(expected, axis=0), axis=2).mean()
    )
    return lmd, velocity


def frequency_ratios(prediction: np.ndarray, target: np.ndarray, support: np.ndarray) -> tuple[float, float]:
    predicted = torch.from_numpy(_rgb(prediction, "frequency prediction")).float()
    expected = torch.from_numpy(_rgb(target, "frequency target")).float()
    mask = torch.from_numpy(_support(support, predicted.shape, "frequency")).float()
    laplacian = predicted.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    kernel = laplacian.expand(3, 1, 3, 3)
    predicted_lap = functional.conv2d(predicted, kernel, padding=1, groups=3)
    target_lap = functional.conv2d(expected, kernel, padding=1, groups=3)
    predicted_energy = float((predicted_lap.square() * mask).sum())
    target_energy = float((target_lap.square() * mask).sum())
    predicted_high = float(((predicted - functional.avg_pool2d(predicted, 5, 1, 2)).square() * mask).sum())
    target_high = float(((expected - functional.avg_pool2d(expected, 5, 1, 2)).square() * mask).sum())
    return predicted_energy / max(target_energy, 1e-12), predicted_high / max(target_high, 1e-12)
