from __future__ import annotations

import cv2
import numpy as np
import torch


def _binary(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask[..., 0]
    return (mask > 0.5).astype(np.uint8)


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    result = _binary(mask)
    radius = max(0, int(radius))
    if radius > 0:
        size = radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        result = cv2.dilate(result, kernel)
    return result.astype(np.float32)


def erode_mask(mask: np.ndarray, radius: int, min_keep_fraction: float = 0.2) -> np.ndarray:
    """Erode a binary mask without deleting small, nearly closed mouths."""
    source = _binary(mask)
    area = int(source.sum())
    if area == 0:
        return source.astype(np.float32)
    for candidate in range(max(0, int(radius)), -1, -1):
        if candidate == 0:
            result = source
        else:
            size = candidate * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            result = cv2.erode(source, kernel)
        if int(result.sum()) >= max(1, int(round(area * float(min_keep_fraction)))):
            return result.astype(np.float32)
    return source.astype(np.float32)


def build_outer_feather(core_mask: np.ndarray, radius: int) -> np.ndarray:
    """Return alpha=1 in the core and a smooth distance falloff outside it."""
    core = _binary(core_mask)
    radius = max(0, int(radius))
    if radius == 0:
        return core.astype(np.float32)

    size = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    outer = cv2.dilate(core, kernel)
    distance = cv2.distanceTransform(outer, cv2.DIST_L2, 5)
    alpha = np.clip(distance / float(radius + 1), 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    alpha[core > 0] = 1.0
    return alpha.astype(np.float32)


def build_union_masks(
    original_lip: np.ndarray,
    generated_lip: np.ndarray,
    core_dilate: int = 1,
    feather_radius: int = 3,
    keep_erode: int = 4,
    keep_feather: int = 2,
) -> dict[str, np.ndarray]:
    original = _binary(original_lip)
    generated = _binary(generated_lip)
    union = np.maximum(original, generated).astype(np.float32)
    core = dilate_mask(union, core_dilate)
    base_alpha = build_outer_feather(core, feather_radius)
    ring = np.clip(base_alpha - core, 0.0, 1.0).astype(np.float32)
    keep_core = erode_mask(generated, keep_erode)
    keep_alpha = np.minimum(build_outer_feather(keep_core, keep_feather), generated).astype(np.float32)
    hole = np.clip(original.astype(np.float32) - keep_core, 0.0, 1.0)
    completion = np.clip(core - keep_core, 0.0, 1.0).astype(np.float32)
    inner_ring = np.clip(generated.astype(np.float32) - keep_core, 0.0, 1.0)
    return {
        "original_lip": original.astype(np.float32),
        "generated_lip": generated.astype(np.float32),
        "union": union,
        "core": core,
        "base_alpha": base_alpha,
        "ring": ring,
        "keep_core": keep_core,
        "keep_alpha": keep_alpha,
        "hole": hole.astype(np.float32),
        "completion": completion,
        "inner_ring": inner_ring.astype(np.float32),
    }


def make_hole_context(original_rgb: np.ndarray, core_mask: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Remove all original-mouth pixels before the completion network sees them."""
    image = original_rgb.astype(np.float32).copy()
    if image.max() > 1.5:
        image /= 255.0
    image[_binary(core_mask) > 0] = float(fill)
    return image.clip(0.0, 1.0)


def constrained_alpha(
    base_alpha: torch.Tensor,
    core_mask: torch.Tensor,
    alpha_delta: torch.Tensor,
    max_delta: float = 0.25,
) -> torch.Tensor:
    """Learn only the feather shape while preserving alpha endpoints.

    The correction is multiplied by W(1-W), so it is zero where the fixed
    feather W is exactly zero or one. The mouth-union core is then forced to 1.
    """
    base = base_alpha.clamp(0.0, 1.0)
    delta = torch.tanh(alpha_delta) * float(max_delta)
    alpha = (base + base * (1.0 - base) * delta).clamp(0.0, 1.0)
    return torch.where(core_mask > 0.5, torch.ones_like(alpha), alpha)


def composite_completed_rgb(
    completed_rgb: torch.Tensor,
    original_rgb: torch.Tensor,
    core_mask: torch.Tensor,
    base_alpha: torch.Tensor,
    alpha_delta: torch.Tensor,
    max_delta: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    alpha = constrained_alpha(base_alpha, core_mask, alpha_delta, max_delta=max_delta)
    rgb = alpha * completed_rgb + (1.0 - alpha) * original_rgb
    return rgb.clamp(0.0, 1.0), alpha


def composite_region_preserving_rgb(
    completed_rgb: torch.Tensor,
    restored_rgb: torch.Tensor,
    original_rgb: torch.Tensor,
    keep_alpha: torch.Tensor,
    core_mask: torch.Tensor,
    base_alpha: torch.Tensor,
    alpha_delta: torch.Tensor,
    ring_residual: torch.Tensor | None = None,
    inner_ring: torch.Tensor | None = None,
    max_alpha_delta: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep restored mouth pixels, complete the hole, then correct only the outer ring."""
    keep = keep_alpha.clamp(0.0, 1.0)
    source = keep * restored_rgb + (1.0 - keep) * completed_rgb
    alpha = constrained_alpha(base_alpha, core_mask, alpha_delta, max_delta=max_alpha_delta)
    rgb = alpha * source + (1.0 - alpha) * original_rgb
    if ring_residual is not None:
        ring = (base_alpha - core_mask).clamp(0.0, 1.0)
        if inner_ring is not None:
            ring = torch.maximum(ring, inner_ring.clamp(0.0, 1.0))
        rgb = rgb + ring * ring_residual
    return rgb.clamp(0.0, 1.0), alpha, source.clamp(0.0, 1.0)
