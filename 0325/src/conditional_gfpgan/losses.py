from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask.expand_as(value)
    return (value * expanded).sum() / expanded.sum().clamp_min(1.0)


def charbonnier(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    epsilon: float = 1e-3,
) -> torch.Tensor:
    value = torch.sqrt((prediction - target).square() + epsilon * epsilon)
    return value.mean() if mask is None else masked_mean(value, mask)


def image_gradients(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx = image[..., :, 1:] - image[..., :, :-1]
    dy = image[..., 1:, :] - image[..., :-1, :]
    return dx, dy


def edge_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    pred_dx, pred_dy = image_gradients(prediction)
    target_dx, target_dy = image_gradients(target)
    return 0.5 * (
        masked_mean((pred_dx - target_dx).abs(), mask[..., :, 1:])
        + masked_mean((pred_dy - target_dy).abs(), mask[..., 1:, :])
    )


def laplacian(image: torch.Tensor) -> torch.Tensor:
    kernel = image.new_tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]
    )[None, None]
    kernel = kernel.expand(image.shape[1], 1, 3, 3)
    return F.conv2d(image, kernel, padding=1, groups=image.shape[1])


def laplacian_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    return masked_mean(
        (laplacian(prediction) - laplacian(target)).abs(), mask
    )
