from __future__ import annotations

import torch
import torch.nn.functional as F


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((pred - target).square() + eps * eps).mean()


def weighted_charbonnier_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mouth_mask: torch.Tensor,
    teeth_map: torch.Tensor,
    mouth_weight: float = 2.0,
    teeth_weight: float = 1.0,
    eps: float = 1e-3,
) -> torch.Tensor:
    weight = 1.0 + float(mouth_weight) * mouth_mask + float(teeth_weight) * teeth_map * mouth_mask
    loss = torch.sqrt((pred - target).square() + eps * eps)
    return (loss * weight).sum() / weight.expand_as(loss).sum().clamp_min(1.0)


def image_gradient(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    return dx, dy


def edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pdx, pdy = image_gradient(pred)
    tdx, tdy = image_gradient(target)
    return F.l1_loss(pdx, tdx) + F.l1_loss(pdy, tdy)


def temporal_smoothness_loss(sequence: torch.Tensor) -> torch.Tensor:
    if sequence.shape[0] < 2:
        return sequence.new_tensor(0.0)
    return F.l1_loss(sequence[1:], sequence[:-1])


def psnr_from_mse(mse: float) -> float:
    if mse <= 1e-12:
        return 99.0
    import math

    return float(-10.0 * math.log10(mse))
