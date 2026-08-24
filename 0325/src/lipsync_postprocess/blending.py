from __future__ import annotations

import cv2
import numpy as np


def laplacian_pyramid_blend(source: np.ndarray, target: np.ndarray, mask: np.ndarray, levels: int = 6) -> np.ndarray:
    source_f = source.astype(np.float32)
    target_f = target.astype(np.float32)
    mask_f = mask.astype(np.float32)
    if mask_f.ndim == 2:
        mask_f = mask_f[:, :, None]

    min_size = max(2, min(source_f.shape[:2]))
    max_levels = max(1, int(np.floor(np.log2(min_size))) - 1)
    levels = int(np.clip(levels, 1, max_levels))

    gp_source = [source_f]
    gp_target = [target_f]
    gp_mask = [mask_f]
    for _ in range(int(levels)):
        gp_source.append(cv2.pyrDown(gp_source[-1]))
        gp_target.append(cv2.pyrDown(gp_target[-1]))
        gp_mask.append(cv2.pyrDown(gp_mask[-1]))

    lp_source = [gp_source[-1]]
    lp_target = [gp_target[-1]]
    for i in range(len(gp_source) - 1, 0, -1):
        size = (gp_source[i - 1].shape[1], gp_source[i - 1].shape[0])
        up_source = cv2.resize(cv2.pyrUp(gp_source[i]), size, interpolation=cv2.INTER_LINEAR)
        up_target = cv2.resize(cv2.pyrUp(gp_target[i]), size, interpolation=cv2.INTER_LINEAR)
        lp_source.append(gp_source[i - 1] - up_source)
        lp_target.append(gp_target[i - 1] - up_target)

    reversed_masks = list(reversed(gp_mask))
    blended_levels = []
    for src_level, tgt_level, mask_level in zip(lp_source, lp_target, reversed_masks):
        if mask_level.shape[:2] != src_level.shape[:2]:
            mask_level = cv2.resize(mask_level, (src_level.shape[1], src_level.shape[0]), interpolation=cv2.INTER_LINEAR)
        if mask_level.ndim == 2:
            mask_level = mask_level[:, :, None]
        blended_levels.append(src_level * mask_level + tgt_level * (1.0 - mask_level))

    current = blended_levels[0]
    for level in blended_levels[1:]:
        size = (level.shape[1], level.shape[0])
        current = cv2.resize(cv2.pyrUp(current), size, interpolation=cv2.INTER_LINEAR)
        current = current + level
    return np.uint8(np.clip(current, 0, 255))


def seamless_clone_with_mask(source_bgr: np.ndarray, background_bgr: np.ndarray, soft_mask: np.ndarray) -> np.ndarray:
    hard_mask = (soft_mask > 0.10).astype(np.uint8) * 255
    hard_mask = cv2.morphologyEx(
        hard_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    nz = cv2.findNonZero(hard_mask)
    if nz is None:
        return background_bgr.copy()

    x, y, w, h = cv2.boundingRect(nz)
    height, width = background_bgr.shape[:2]
    center = (
        int(np.clip(x + w * 0.5, 1, max(1, width - 2))),
        int(np.clip(y + h * 0.5, 1, max(1, height - 2))),
    )
    try:
        return cv2.seamlessClone(source_bgr, background_bgr, hard_mask, center, cv2.NORMAL_CLONE)
    except cv2.error:
        return background_bgr.copy()


def blend_with_mask(
    source_bgr: np.ndarray,
    background_bgr: np.ndarray,
    mask: np.ndarray,
    strength: float,
    laplacian_levels: int,
    method: str,
) -> np.ndarray:
    strength = float(np.clip(strength, 0.0, 1.0))
    mask = (mask * strength).clip(0.0, 1.0).astype(np.float32)

    if source_bgr.shape[:2] != background_bgr.shape[:2]:
        source_bgr = cv2.resize(source_bgr, background_bgr.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    if mask.shape[:2] != background_bgr.shape[:2]:
        mask = cv2.resize(mask, background_bgr.shape[1::-1], interpolation=cv2.INTER_LINEAR)

    if float(mask.max()) <= 1e-6:
        return background_bgr.copy()
    if float(mask.min()) >= 1.0 - 1e-6:
        return source_bgr.copy()

    if method in {"poisson", "laplacian_poisson"}:
        poisson = seamless_clone_with_mask(source_bgr, background_bgr, mask)
        if method == "poisson":
            return poisson
        source_bgr = poisson

    if method in {"laplacian", "laplacian_poisson"} and laplacian_levels > 0:
        blended = laplacian_pyramid_blend(source_bgr, background_bgr, mask, int(laplacian_levels))
        opaque = mask >= 1.0 - 1e-6
        blended[opaque] = source_bgr[opaque]
        return blended

    alpha = mask[:, :, None]
    out = source_bgr.astype(np.float32) * alpha + background_bgr.astype(np.float32) * (1.0 - alpha)
    return np.uint8(np.clip(out, 0, 255))
