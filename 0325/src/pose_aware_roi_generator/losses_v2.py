from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F


def gaussian_kernel(channels: int, kernel_size: int = 5, sigma: float = 1.0, device: torch.device | None = None) -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=torch.float32, device=device) - (kernel_size - 1) / 2.0
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(grid_x.square() + grid_y.square()) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum().clamp_min(1e-8)
    return kernel.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)


def gaussian_blur(x: torch.Tensor, kernel_size: int = 5, sigma: float = 1.0) -> torch.Tensor:
    kernel = gaussian_kernel(x.shape[1], kernel_size=kernel_size, sigma=sigma, device=x.device)
    pad = kernel_size // 2
    return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), kernel, groups=x.shape[1])


def downsample(x: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(x, kernel_size=2, stride=2)


def laplacian_pyramid(x: torch.Tensor, levels: int = 3) -> list[torch.Tensor]:
    current = x
    pyr: list[torch.Tensor] = []
    for _ in range(max(1, int(levels))):
        blurred = gaussian_blur(current, kernel_size=5, sigma=1.0)
        low = downsample(blurred)
        up = F.interpolate(low, size=current.shape[-2:], mode="bilinear", align_corners=False)
        pyr.append(current - up)
        current = low
    pyr.append(current)
    return pyr


def _resize_mask(mask: torch.Tensor | None, shape: tuple[int, int]) -> torch.Tensor | None:
    if mask is None:
        return None
    return F.interpolate(mask, size=shape, mode="bilinear", align_corners=False).clamp(0.0, 1.0)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    loss = (pred - target).abs()
    if mask is None:
        return loss.mean()
    weight = 1.0 + mask
    return (loss * weight).sum() / weight.expand_as(loss).sum().clamp_min(1.0)


def laplacian_pyramid_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    levels: int = 3,
    high_weight: float = 1.5,
) -> torch.Tensor:
    pred_pyr = laplacian_pyramid(pred, levels=levels)
    target_pyr = laplacian_pyramid(target, levels=levels)
    total = pred.new_tensor(0.0)
    for idx, (p, t) in enumerate(zip(pred_pyr, target_pyr)):
        level_mask = _resize_mask(mask, p.shape[-2:])
        weight = float(high_weight) if idx < len(pred_pyr) - 1 else 1.0
        total = total + weight * masked_l1(p, t, level_mask)
    return total / float(len(pred_pyr))


def high_frequency_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    kernel_size: int = 9,
) -> torch.Tensor:
    pred_hf = pred - gaussian_blur(pred, kernel_size=kernel_size, sigma=1.6)
    target_hf = target - gaussian_blur(target, kernel_size=kernel_size, sigma=1.6)
    return masked_l1(pred_hf, target_hf, mask)


def masked_gradient_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    if mask is None:
        return F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)
    mask_dx = mask[..., :, 1:].clamp(0.0, 1.0)
    mask_dy = mask[..., 1:, :].clamp(0.0, 1.0)
    return masked_l1(pred_dx, target_dx, mask_dx) + masked_l1(pred_dy, target_dy, mask_dy)


@lru_cache(maxsize=4)
def _imagenet_stats(device_type: str) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device(device_type)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return mean, std


class VggPerceptualLoss(nn.Module):
    def __init__(self, layers: int = 16, local_files_only: bool = False) -> None:
        super().__init__()
        try:
            from torchvision.models import VGG16_Weights, vgg16
        except Exception as exc:  # pragma: no cover - depends on optional torchvision import
            raise RuntimeError("torchvision is required for VGG perceptual loss") from exc

        weights = VGG16_Weights.IMAGENET1K_FEATURES
        if local_files_only:
            # Torchvision has no direct local_files_only switch. This env hint
            # keeps accidental downloads visible in training logs/configs.
            import os

            os.environ.setdefault("TORCH_HOME", os.environ.get("TORCH_HOME", ""))
        model = vgg16(weights=weights).features[: int(layers)].eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.features = model

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mean, std = _imagenet_stats(pred.device.type)
        pred_norm = (pred.clamp(0.0, 1.0) - mean) / std
        target_norm = (target.clamp(0.0, 1.0) - mean) / std
        return F.l1_loss(self.features(pred_norm), self.features(target_norm))
