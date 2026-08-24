from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .model import GeometryAnchoredAlignNet


def load_alignnet(
    checkpoint: str | Path, device: torch.device
) -> tuple[GeometryAnchoredAlignNet, dict]:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if payload.get("stage") != GeometryAnchoredAlignNet.architecture_version:
        raise ValueError(f"Unsupported AlignNet checkpoint stage: {payload.get('stage')}")
    config = payload.get("config", {})
    model = GeometryAnchoredAlignNet(
        base_channels=int(config.get("base_channels", 40)),
        max_flow_pixels=float(config.get("max_flow_pixels", 6.0)),
    ).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return model, payload


def _local_tensor(
    image_bgr: np.ndarray,
    roi_box: tuple[int, int, int, int],
    device: torch.device,
    grayscale: bool = False,
) -> torch.Tensor:
    x, y, width, height = roi_box
    crop = image_bgr[y : y + height, x : x + width]
    crop = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_LINEAR)
    if grayscale:
        if crop.ndim == 3:
            crop = crop[..., 0]
        return torch.from_numpy(crop.astype(np.float32))[None, None].to(device)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return (
        torch.from_numpy(rgb.astype(np.float32) / 255.0)
        .permute(2, 0, 1)[None]
        .to(device)
    )


def build_dilated_square_alpha(
    alpha: np.ndarray,
    dilation_px: int = 8,
    feather_px: int = 5,
    previous_box: tuple[int, int, int, int] | None = None,
    temporal_ema: float = 0.85,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Build a soft square support around the nonzero candidate-alpha extent."""
    alpha = np.asarray(alpha, dtype=np.float32)
    if alpha.ndim != 2:
        raise ValueError(f"Expected 2D alpha, got {alpha.shape}")
    height, width = alpha.shape
    ys, xs = np.where(alpha > 0.05)
    if len(xs) == 0:
        side = max(1, min(height, width) // 2)
        center_x, center_y = width // 2, height * 5 // 8
    else:
        center_x = int(round(0.5 * (int(xs.min()) + int(xs.max()))))
        center_y = int(round(0.5 * (int(ys.min()) + int(ys.max()))))
        side = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    side = max(1, side + 2 * max(0, int(dilation_px)))
    side = min(side, height, width)
    x0 = int(np.clip(center_x - side // 2, 0, width - side))
    y0 = int(np.clip(center_y - side // 2, 0, height - side))
    if previous_box is not None:
        weight = float(np.clip(temporal_ema, 0.0, 0.999))
        previous = np.asarray(previous_box, dtype=np.float32)
        current = np.asarray((x0, y0, side, side), dtype=np.float32)
        smoothed = np.rint(weight * previous + (1.0 - weight) * current).astype(
            np.int32
        )
        side = int(np.clip(max(smoothed[2], smoothed[3]), 1, min(height, width)))
        x0 = int(np.clip(smoothed[0], 0, width - side))
        y0 = int(np.clip(smoothed[1], 0, height - side))
    x1, y1 = x0 + side, y0 + side

    hard = np.zeros((height, width), dtype=np.float32)
    hard[y0:y1, x0:x1] = 1.0
    feather = max(0, int(feather_px))
    if feather > 0:
        hard = cv2.GaussianBlur(
            hard,
            (0, 0),
            sigmaX=max(0.5, feather / 2.0),
            sigmaY=max(0.5, feather / 2.0),
            borderType=cv2.BORDER_CONSTANT,
        )
        hard = np.clip(hard, 0.0, 1.0)
    return hard, (x0, y0, side, side)


def align_face(
    model: GeometryAnchoredAlignNet,
    source_bgr: np.ndarray,
    candidate_bgr: np.ndarray,
    candidate_alpha: np.ndarray,
    geometry81: np.ndarray,
    pose6: np.ndarray,
    projection63: np.ndarray,
    original_geometry81: np.ndarray,
    original_projection63: np.ndarray,
    roi_box: tuple[int, int, int, int],
    device: torch.device,
    composite_mask_mode: str = "learned",
    square_dilation_px: int = 8,
    square_feather_px: int = 5,
    previous_square_box: tuple[int, int, int, int] | None = None,
    square_temporal_ema: float = 0.85,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x, y, width, height = roi_box
    source = _local_tensor(source_bgr, roi_box, device)
    candidate = _local_tensor(candidate_bgr, roi_box, device)
    alpha_image = np.asarray(candidate_alpha, dtype=np.float32)
    if alpha_image.shape != source_bgr.shape[:2]:
        raise ValueError(
            f"Expected full-face alpha {source_bgr.shape[:2]}, got {alpha_image.shape}"
        )
    alpha = _local_tensor(alpha_image, roi_box, device, grayscale=True)
    tensors = [geometry81, pose6, projection63, original_geometry81, original_projection63]
    with torch.inference_mode(), torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    ):
        output = model(
            source,
            candidate,
            alpha,
            *[
                torch.from_numpy(
                    np.asarray(value, dtype=np.float32).copy()
                )[None].to(device)
                for value in tensors
            ],
        )
    local_rgb = np.uint8(
        output["output"][0].float().cpu().permute(1, 2, 0).numpy().clip(0, 1)
        * 255.0
        + 0.5
    )
    local_bgr = cv2.cvtColor(local_rgb, cv2.COLOR_RGB2BGR)
    learned_alpha = output["alpha"][0, 0].float().cpu().numpy().clip(0, 1)
    square_box: tuple[int, int, int, int] | None = None
    if composite_mask_mode == "learned":
        local_alpha = learned_alpha
    elif composite_mask_mode == "dilated-square":
        local_alpha, square_box = build_dilated_square_alpha(
            alpha[0, 0].float().cpu().numpy(),
            dilation_px=square_dilation_px,
            feather_px=square_feather_px,
            previous_box=previous_square_box,
            temporal_ema=square_temporal_ema,
        )
    else:
        raise ValueError(f"Unsupported composite mask mode: {composite_mask_mode}")
    fitted = cv2.resize(local_bgr, (width, height), interpolation=cv2.INTER_LANCZOS4)
    fitted_alpha = cv2.resize(local_alpha, (width, height), interpolation=cv2.INTER_LINEAR)[..., None]
    result = source_bgr.copy()
    region = source_bgr[y : y + height, x : x + width].astype(np.float32)
    result[y : y + height, x : x + width] = np.uint8(
        np.clip(fitted.astype(np.float32) * fitted_alpha + region * (1.0 - fitted_alpha), 0, 255)
        + 0.5
    )
    debug: dict[str, np.ndarray] = {}
    for name in ("core", "hole", "ring", "union", "alpha", "confidence"):
        debug[name] = output[name][0, 0].float().cpu().numpy()
    debug["composite_alpha"] = local_alpha
    if square_box is not None:
        debug["square_box"] = np.asarray(square_box, dtype=np.int32)
    debug["flow"] = output["flow"][0].float().cpu().numpy()
    return result, debug


__all__ = ["align_face", "build_dilated_square_alpha", "load_alignnet"]
