from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


MANUAL_OUTER_CONTOUR_IDXS = [0, 22, 23, 24, 38, 25, 35, 33, 37, 30, 3, 12, 19, 15, 17, 7, 20, 6, 5, 4]
MANUAL_INNER_CONTOUR_IDXS = [1, 29, 28, 27, 39, 26, 34, 32, 36, 31, 2, 13, 18, 14, 16, 8, 21, 9, 10, 11]


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    nz = cv2.findNonZero(mask.astype(np.uint8))
    if nz is None:
        h, w = mask.shape[:2]
        return 0, 0, w, h
    x, y, bw, bh = cv2.boundingRect(nz)
    return int(x), int(y), int(bw), int(bh)


def square_boxes_from_masks_torch(masks: torch.Tensor, margin: int = 10) -> list[tuple[int, int, int, int]]:
    boxes: list[tuple[int, int, int, int]] = []
    masks_cpu = masks.detach().float().cpu()
    if masks_cpu.ndim == 4:
        masks_cpu = masks_cpu[:, 0]
    for mask in masks_cpu:
        h, w = mask.shape[-2:]
        coords = torch.nonzero(mask > 0.5, as_tuple=False)
        if coords.numel() == 0:
            boxes.append((0, h, 0, w))
            continue
        y0 = int(coords[:, 0].min().item())
        y1 = int(coords[:, 0].max().item()) + 1
        x0 = int(coords[:, 1].min().item())
        x1 = int(coords[:, 1].max().item()) + 1
        y0 = max(0, y0 - int(margin))
        y1 = min(h, y1 + int(margin))
        x0 = max(0, x0 - int(margin))
        x1 = min(w, x1 + int(margin))
        box_h = max(1, y1 - y0)
        box_w = max(1, x1 - x0)
        side = max(box_h, box_w)
        cy = 0.5 * float(y0 + y1)
        cx = 0.5 * float(x0 + x1)
        y0 = max(0, min(h - side, int(round(cy - side / 2.0))))
        x0 = max(0, min(w - side, int(round(cx - side / 2.0))))
        y1 = min(h, y0 + side)
        x1 = min(w, x0 + side)
        boxes.append((y0, y1, x0, x1))
    return boxes


def crop_batch_with_boxes(images: torch.Tensor, boxes: Sequence[tuple[int, int, int, int]], crop_size: int) -> torch.Tensor:
    crops = []
    for idx, (y0, y1, x0, x1) in enumerate(boxes):
        patch = images[idx : idx + 1, :, y0:y1, x0:x1]
        if patch.shape[-2] == 0 or patch.shape[-1] == 0:
            patch = images[idx : idx + 1]
        patch = F.interpolate(patch, size=(int(crop_size), int(crop_size)), mode="bilinear", align_corners=False)
        crops.append(patch)
    return torch.cat(crops, dim=0)


def feather_mask_torch(mask: torch.Tensor, radius: int = 0) -> torch.Tensor:
    radius = max(0, int(radius))
    if radius <= 0:
        return torch.clamp(mask, 0.0, 1.0)
    kernel = radius * 2 + 1
    return torch.clamp(F.avg_pool2d(mask.float(), kernel_size=kernel, stride=1, padding=radius), 0.0, 1.0)


def dilate_mask_torch(mask: torch.Tensor, radius: int = 0) -> torch.Tensor:
    radius = max(0, int(radius))
    if radius <= 0:
        return torch.clamp(mask, 0.0, 1.0)
    kernel = radius * 2 + 1
    return torch.clamp(F.max_pool2d(mask.float(), kernel_size=kernel, stride=1, padding=radius), 0.0, 1.0)


def build_expanded_blend_mask(mask: torch.Tensor, expand_radius: int = 0, feather_radius: int = 0) -> torch.Tensor:
    expanded = dilate_mask_torch(mask, radius=expand_radius)
    return feather_mask_torch(expanded, radius=feather_radius)


def paste_batch_with_boxes(
    base_images: torch.Tensor,
    crops: torch.Tensor,
    boxes: Sequence[tuple[int, int, int, int]],
    blend_masks: torch.Tensor | None = None,
    feather_radius: int = 0,
) -> torch.Tensor:
    out = base_images.clone()
    for idx, (y0, y1, x0, x1) in enumerate(boxes):
        patch = F.interpolate(crops[idx : idx + 1], size=(max(1, y1 - y0), max(1, x1 - x0)), mode="bilinear", align_corners=False)
        if blend_masks is None:
            out[idx : idx + 1, :, y0:y1, x0:x1] = patch
            continue
        blend = F.interpolate(
            blend_masks[idx : idx + 1],
            size=(max(1, y1 - y0), max(1, x1 - x0)),
            mode="bilinear",
            align_corners=False,
        )
        blend = feather_mask_torch(blend, radius=feather_radius)
        base_patch = out[idx : idx + 1, :, y0:y1, x0:x1]
        out[idx : idx + 1, :, y0:y1, x0:x1] = base_patch * (1.0 - blend) + patch * blend
    return out


def _rotate_points(pts: np.ndarray, angle_rad: float) -> np.ndarray:
    cos_a = float(np.cos(angle_rad))
    sin_a = float(np.sin(angle_rad))
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    return pts @ rot.T


def _estimate_pose_from_points(pts: np.ndarray, fallback_hw: tuple[int, int] | None = None) -> tuple[np.ndarray, float, float, float]:
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    valid = np.isfinite(pts).all(axis=1)
    pts = pts[valid]
    if pts.shape[0] < 2:
        if fallback_hw is not None:
            h, w = fallback_hw
            center = np.array([float(w) * 0.5, float(h) * 0.5], dtype=np.float32)
            return center, 0.0, max(8.0, float(w) * 0.5), max(8.0, float(h) * 0.25)
        return np.zeros((2,), dtype=np.float32), 0.0, 8.0, 8.0

    center = pts.mean(axis=0)
    centered = pts - center[None, :]
    cov = np.cov(centered.T)
    if cov.shape != (2, 2) or not np.isfinite(cov).all():
        cov = np.eye(2, dtype=np.float32)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float32))
    order = np.argsort(eigvals)[::-1]
    major_vec = eigvecs[:, order[0]].astype(np.float32)
    angle_rad = float(np.arctan2(float(major_vec[1]), float(major_vec[0])))
    local = _rotate_points(centered, -angle_rad)
    span_x = float(max(1.0, local[:, 0].max() - local[:, 0].min()))
    span_y = float(max(1.0, local[:, 1].max() - local[:, 1].min()))
    if span_y > span_x:
        angle_rad = float(angle_rad + np.pi * 0.5)
        local = _rotate_points(centered, -angle_rad)
        span_x = float(max(1.0, local[:, 0].max() - local[:, 0].min()))
        span_y = float(max(1.0, local[:, 1].max() - local[:, 1].min()))
    return center.astype(np.float32), angle_rad, span_x, span_y


def _estimate_pose_from_mask(hole_mask: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    ys, xs = np.nonzero(hole_mask.astype(np.uint8) > 0)
    if xs.size < 5:
        h, w = hole_mask.shape[:2]
        x, y, bw, bh = _bbox_from_mask(hole_mask)
        center = np.array([float(x) + float(bw) * 0.5, float(y) + float(bh) * 0.5], dtype=np.float32)
        return center, 0.0, max(8.0, float(bw)), max(8.0, float(bh))
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    return _estimate_pose_from_points(pts, fallback_hw=hole_mask.shape[:2])


def _roll_angle_from_pose_vec(pose_vec: np.ndarray | None) -> float | None:
    if pose_vec is None:
        return None
    pose_vec = np.asarray(pose_vec, dtype=np.float32).reshape(-1)
    if pose_vec.shape[0] < 6 or not np.isfinite(pose_vec[:6]).all():
        return None
    return float(np.arctan2(float(pose_vec[4]), float(pose_vec[5])))


def _euler_from_pose_vec(pose_vec: np.ndarray | None) -> tuple[float, float, float]:
    if pose_vec is None:
        return 0.0, 0.0, 0.0
    pose_vec = np.asarray(pose_vec, dtype=np.float32).reshape(-1)
    if pose_vec.shape[0] < 6 or not np.isfinite(pose_vec[:6]).all():
        return 0.0, 0.0, 0.0
    yaw = float(np.arctan2(float(pose_vec[0]), float(pose_vec[1])))
    pitch = float(np.arctan2(float(pose_vec[2]), float(pose_vec[3])))
    roll = float(np.arctan2(float(pose_vec[4]), float(pose_vec[5])))
    return yaw, pitch, roll


def inverse_frontalize_geometry(geometry: np.ndarray, pose_vec: np.ndarray | None = None) -> np.ndarray:
    geometry = np.asarray(geometry, dtype=np.float32).reshape(-1)
    if geometry.size < 80:
        return geometry.astype(np.float32)
    yaw, pitch, roll = _euler_from_pose_vec(pose_vec)
    pts = geometry[:80].reshape(40, 2).astype(np.float32)
    center = pts.mean(axis=0, keepdims=True)
    local = pts - center

    yaw_strength = float(np.sin(yaw))
    pitch_strength = float(np.sin(pitch))
    scale_x = float(np.clip(np.cos(abs(yaw)), 0.55, 1.0))
    scale_y = float(np.clip(np.cos(abs(pitch)), 0.65, 1.0))
    local[:, 0] *= scale_x
    local[:, 1] *= scale_y

    mouth_h = float(max(1.0, np.max(local[:, 1]) - np.min(local[:, 1])))
    mouth_w = float(max(1.0, np.max(local[:, 0]) - np.min(local[:, 0])))
    local[:, 0] += 0.12 * yaw_strength * (local[:, 1] / mouth_h) * mouth_w
    local[:, 1] += 0.10 * pitch_strength * (local[:, 0] / mouth_w) * mouth_h

    local = _rotate_points(local, roll)
    pts_view = local + center

    out = geometry.copy()
    out[:80] = pts_view.reshape(-1)
    return out.astype(np.float32)


def build_geometry_condition_vector(
    geometry_front: np.ndarray,
    pose_vec: np.ndarray | None = None,
    include_view_geometry: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    geometry_front = np.asarray(geometry_front, dtype=np.float32).reshape(-1)
    geometry_view = inverse_frontalize_geometry(geometry_front, pose_vec=pose_vec)
    if bool(include_view_geometry):
        geometry_condition = np.concatenate([geometry_front, geometry_view], axis=0).astype(np.float32)
    else:
        geometry_condition = geometry_front.astype(np.float32)
    return geometry_condition, geometry_view.astype(np.float32)


def pose_vector_to_angular_features(pose_vec: np.ndarray | None, angular_dim: int = 4) -> np.ndarray:
    dims = max(0, int(angular_dim))
    feat = np.zeros((dims,), dtype=np.float32)
    if dims <= 0 or pose_vec is None:
        return feat
    pose_vec = np.asarray(pose_vec, dtype=np.float32).reshape(-1)
    if pose_vec.shape[0] < 6 or not np.isfinite(pose_vec[:6]).all():
        return feat
    values = [
        float(pose_vec[4]),  # sin(roll)
        float(pose_vec[5]),  # cos(roll)
        float(pose_vec[0]),  # sin(yaw)
        float(pose_vec[1]),  # cos(yaw)
        float(pose_vec[2]),  # sin(pitch)
        float(pose_vec[3]),  # cos(pitch)
    ]
    feat[: min(dims, len(values))] = np.asarray(values[: min(dims, len(values))], dtype=np.float32)
    return feat


def extract_angular_features(
    hole_mask: np.ndarray,
    angular_dim: int = 4,
    pose_vec: np.ndarray | None = None,
    angular_source: str = "auto",
) -> np.ndarray:
    dims = max(0, int(angular_dim))
    if dims <= 0:
        return np.zeros((0,), dtype=np.float32)
    source = str(angular_source).lower()
    pose_feat = pose_vector_to_angular_features(pose_vec, angular_dim=dims)
    if source == "pose":
        return pose_feat
    if source == "auto" and pose_vec is not None and np.any(np.abs(pose_feat) > 1e-6):
        return pose_feat
    center, angle_rad, span_x, span_y = _estimate_pose_from_mask(hole_mask)
    h, w = hole_mask.shape[:2]
    area_ratio = float(np.count_nonzero(hole_mask)) / max(1.0, float(h * w))
    aspect = float(span_x / max(span_y, 1e-6))
    feat = np.zeros((dims,), dtype=np.float32)
    values = [
        float(np.sin(angle_rad)),
        float(np.cos(angle_rad)),
        float(np.tanh(np.log(max(aspect, 1e-4)))),
        float(np.clip(area_ratio * 16.0, 0.0, 1.0)),
        float((center[0] / max(float(w), 1.0)) * 2.0 - 1.0),
        float((center[1] / max(float(h), 1.0)) * 2.0 - 1.0),
    ]
    feat[: min(dims, len(values))] = np.asarray(values[: min(dims, len(values))], dtype=np.float32)
    return feat


def _scale_points_to_hole(pts: np.ndarray, hole_mask: np.ndarray, pose_vec: np.ndarray | None = None) -> np.ndarray:
    h, w = hole_mask.shape[:2]
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    valid = np.isfinite(pts).all(axis=1)
    if not valid.any():
        return np.zeros((pts.shape[0], 2), dtype=np.int32)
    pts_valid = pts[valid]
    src_center, src_angle, src_span_x, src_span_y = _estimate_pose_from_points(pts_valid, fallback_hw=hole_mask.shape[:2])
    tgt_center, tgt_angle, tgt_span_x, tgt_span_y = _estimate_pose_from_mask(hole_mask)
    pose_roll = _roll_angle_from_pose_vec(pose_vec)
    if pose_roll is not None:
        tgt_angle = pose_roll

    pts_local = _rotate_points(pts - src_center[None, :], -src_angle)
    scale_x = max(6.0, float(tgt_span_x) * 0.82) / max(float(src_span_x), 1.0)
    scale_y = max(6.0, float(tgt_span_y) * 0.82) / max(float(src_span_y), 1.0)
    pts_local[:, 0] *= scale_x
    pts_local[:, 1] *= scale_y
    pts_scaled = _rotate_points(pts_local, tgt_angle) + tgt_center[None, :]
    pts_scaled[:, 0] = np.clip(pts_scaled[:, 0], 0.0, float(w - 1))
    pts_scaled[:, 1] = np.clip(pts_scaled[:, 1], 0.0, float(h - 1))
    return np.round(pts_scaled).astype(np.int32)


def render_geometry_as_maps(
    geometry: np.ndarray,
    hole_mask: np.ndarray,
    geometry_render_channels: int = 4,
    pose_vec: np.ndarray | None = None,
) -> np.ndarray:
    h, w = hole_mask.shape[:2]
    channels = max(1, int(geometry_render_channels))
    channel_maps = [np.zeros((h, w), dtype=np.uint8) for _ in range(channels)]
    geometry = np.asarray(geometry, dtype=np.float32).reshape(-1)
    if geometry.size < 80:
        return np.stack(channel_maps, axis=2)

    pts = geometry[:80].reshape(40, 2)
    teeth = float(geometry[80]) if geometry.size > 80 else 0.0
    teeth = float(np.clip(teeth, 0.0, 1.0))
    pts_scaled = _scale_points_to_hole(pts, hole_mask, pose_vec=pose_vec)
    outer = pts_scaled[MANUAL_OUTER_CONTOUR_IDXS].reshape(-1, 1, 2)
    inner = pts_scaled[MANUAL_INNER_CONTOUR_IDXS].reshape(-1, 1, 2)
    thickness = max(1, int(round(min(h, w) / 128.0)))

    cv2.polylines(channel_maps[0], [outer], True, 255, thickness, cv2.LINE_AA)
    if channels > 1:
        cv2.polylines(channel_maps[1], [inner], True, 255, thickness, cv2.LINE_AA)
    if channels > 2:
        cv2.fillPoly(channel_maps[2], [outer], 255, cv2.LINE_AA)
    if channels > 3:
        cv2.fillPoly(channel_maps[3], [inner], int(round(255.0 * teeth)), cv2.LINE_AA)
    return np.stack(channel_maps, axis=2)


class FiLMGenerator(nn.Module):
    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        hidden = max(channels * 2, 64)
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels * 2),
        )

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma_beta = self.net(cond)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        return gamma[:, :, None, None], beta[:, :, None, None]


class FiLMResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int):
        super().__init__()
        groups = 8 if out_channels >= 8 else 1
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.film1 = FiLMGenerator(cond_dim, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.film2 = FiLMGenerator(cond_dim, out_channels)
        self.skip = None if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        residual = x if self.skip is None else self.skip(x)
        gamma1, beta1 = self.film1(cond)
        gamma2, beta2 = self.film2(cond)

        x = self.conv1(x)
        x = self.norm1(x)
        x = x * (1.0 + gamma1) + beta1
        x = F.silu(x, inplace=True)

        x = self.conv2(x)
        x = self.norm2(x)
        x = x * (1.0 + gamma2) + beta2
        x = F.silu(x + residual, inplace=True)
        return x


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int):
        super().__init__()
        self.block = FiLMResBlock(in_channels, out_channels, cond_dim)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.block(x, cond)
        return feat, self.pool(feat)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, cond_dim: int):
        super().__init__()
        self.block = FiLMResBlock(in_channels + skip_channels, out_channels, cond_dim)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.block(x, cond)


class MouthROIRefiner(nn.Module):
    def __init__(self, input_channels: int, cond_dim: int, base_channels: int):
        super().__init__()
        c = max(16, int(base_channels))
        self.stem = nn.Conv2d(input_channels, c, kernel_size=3, padding=1)
        self.block1 = FiLMResBlock(c, c, cond_dim)
        self.block2 = FiLMResBlock(c, c, cond_dim)
        self.block3 = FiLMResBlock(c, c, cond_dim)
        self.head = nn.Conv2d(c, 4, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[3].fill_(-1.5)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.silu(self.stem(x), inplace=True)
        x = self.block1(x, cond)
        x = self.block2(x, cond)
        x = self.block3(x, cond)
        out = self.head(x)
        rgb = torch.sigmoid(out[:, :3])
        alpha = torch.sigmoid(out[:, 3:4])
        return rgb, alpha


class MaskedFaceConditionedUNet(nn.Module):
    def __init__(
        self,
        image_channels: int = 9,
        cond_dim: int = 768,
        geometry_dim: int = 81,
        angular_dim: int = 4,
        viseme_dim: int = 0,
        base_channels: int = 32,
        alpha_bias: float = -2.0,
        geometry_render_channels: int = 4,
        skip_mouth_scale: float = 0.15,
        temporal_enabled: bool = True,
        temporal_layers: int = 1,
        use_absolute_compositor: bool = False,
        use_roi_refiner: bool = False,
        roi_refine_size: int = 96,
        **_: object,
    ):
        super().__init__()
        self.geometry_dim = int(geometry_dim)
        self.angular_dim = int(angular_dim)
        self.viseme_dim = int(viseme_dim)
        self.geometry_render_channels = int(geometry_render_channels)
        self.skip_mouth_scale = float(skip_mouth_scale)
        self.temporal_enabled = bool(temporal_enabled)
        self.use_absolute_compositor = bool(use_absolute_compositor)
        self.use_roi_refiner = bool(use_roi_refiner)
        self.roi_refine_size = int(roi_refine_size)
        fused_cond_dim = max(base_channels * 4, 128)
        self.cond_fuser = nn.Sequential(
            nn.Linear(int(cond_dim) + max(self.viseme_dim, 0) + max(self.geometry_dim, 0) + max(self.angular_dim, 0), fused_cond_dim),
            nn.LayerNorm(fused_cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(fused_cond_dim, fused_cond_dim),
            nn.LayerNorm(fused_cond_dim),
            nn.SiLU(inplace=True),
        )
        if self.temporal_enabled:
            self.temporal_encoder = nn.GRU(
                input_size=fused_cond_dim,
                hidden_size=fused_cond_dim,
                num_layers=max(1, int(temporal_layers)),
                batch_first=True,
                bidirectional=True,
            )
            self.temporal_proj = nn.Sequential(
                nn.Linear(fused_cond_dim * 2, fused_cond_dim),
                nn.LayerNorm(fused_cond_dim),
                nn.SiLU(inplace=True),
            )
        else:
            self.temporal_encoder = None
            self.temporal_proj = None

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.stem = FiLMResBlock(image_channels, c1, fused_cond_dim)
        self.down1 = DownBlock(c1, c2, fused_cond_dim)
        self.down2 = DownBlock(c2, c3, fused_cond_dim)
        self.down3 = DownBlock(c3, c4, fused_cond_dim)
        self.bottleneck = FiLMResBlock(c4, c4, fused_cond_dim)
        self.up3 = UpBlock(c4, c4, c3, fused_cond_dim)
        self.up2 = UpBlock(c3, c3, c2, fused_cond_dim)
        self.up1 = UpBlock(c2, c2, c1, fused_cond_dim)
        self.refine = FiLMResBlock(c1 + c1, c1, fused_cond_dim)
        self.head = nn.Conv2d(c1, 4, kernel_size=1)
        self.roi_refiner = None
        if self.use_roi_refiner:
            roi_channels = 3 + 3 + 1 + 1 + int(self.geometry_render_channels)
            self.roi_refiner = MouthROIRefiner(roi_channels, fused_cond_dim, max(base_channels, 16))

        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[3].fill_(float(alpha_bias))

    def _gate_skip(self, feat: torch.Tensor, blend_mask: torch.Tensor) -> torch.Tensor:
        mask = F.interpolate(blend_mask, size=feat.shape[-2:], mode="nearest")
        gate = (1.0 - mask) + mask * self.skip_mouth_scale
        return feat * gate

    def fuse_condition(
        self,
        cond_vec: torch.Tensor,
        geometry_vec: torch.Tensor | None = None,
        angular_vec: torch.Tensor | None = None,
        viseme_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if geometry_vec is None or self.geometry_dim <= 0:
            geometry_vec = torch.zeros(
                (*cond_vec.shape[:-1], max(self.geometry_dim, 0)),
                dtype=cond_vec.dtype,
                device=cond_vec.device,
            )
        if angular_vec is None or self.angular_dim <= 0:
            angular_vec = torch.zeros(
                (*cond_vec.shape[:-1], max(self.angular_dim, 0)),
                dtype=cond_vec.dtype,
                device=cond_vec.device,
            )
        if viseme_vec is None or self.viseme_dim <= 0:
            viseme_vec = torch.zeros(
                (*cond_vec.shape[:-1], max(self.viseme_dim, 0)),
                dtype=cond_vec.dtype,
                device=cond_vec.device,
            )
        fused_input = torch.cat([cond_vec, viseme_vec, geometry_vec, angular_vec], dim=-1)
        return self.cond_fuser(fused_input)

    def temporalize_condition(
        self,
        fused_cond_seq: torch.Tensor,
        hidden_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.temporal_encoder is None or fused_cond_seq.ndim != 3 or fused_cond_seq.shape[1] <= 1:
            return fused_cond_seq, hidden_state
        temporal_out, hidden_state = self.temporal_encoder(fused_cond_seq, hidden_state)
        temporal_out = self.temporal_proj(temporal_out)
        return fused_cond_seq + temporal_out, hidden_state

    def forward(
        self,
        masked_rgb: torch.Tensor,
        mouth_mask: torch.Tensor,
        boundary_mask: torch.Tensor,
        cond_vec: torch.Tensor,
        geometry_vec: torch.Tensor | None = None,
        geometry_render: torch.Tensor | None = None,
        angular_vec: torch.Tensor | None = None,
        viseme_vec: torch.Tensor | None = None,
        fused_cond: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if geometry_render is None:
            geometry_render = torch.zeros(
                (masked_rgb.shape[0], self.geometry_render_channels, masked_rgb.shape[-2], masked_rgb.shape[-1]),
                dtype=masked_rgb.dtype,
                device=masked_rgb.device,
            )
        cond = self.fuse_condition(cond_vec, geometry_vec, angular_vec, viseme_vec=viseme_vec) if fused_cond is None else fused_cond
        blend = torch.clamp(mouth_mask + boundary_mask, 0.0, 1.0)
        x = torch.cat([masked_rgb, mouth_mask, boundary_mask, geometry_render], dim=1)

        stem = self.stem(x, cond)
        skip1, x = self.down1(stem, cond)
        skip2, x = self.down2(x, cond)
        skip3, x = self.down3(x, cond)
        x = self.bottleneck(x, cond)

        x = self.up3(x, self._gate_skip(skip3, blend), cond)
        x = self.up2(x, self._gate_skip(skip2, blend), cond)
        x = self.up1(x, self._gate_skip(skip1, blend), cond)
        x = self.refine(torch.cat([x, self._gate_skip(stem, blend)], dim=1), cond)
        out = self.head(x)
        generated_rgb = torch.sigmoid(out[:, :3]) if self.use_absolute_compositor else torch.tanh(out[:, :3])
        alpha = torch.sigmoid(out[:, 3:4])
        return generated_rgb, alpha

    def refine_roi(
        self,
        masked_crop: torch.Tensor,
        coarse_crop: torch.Tensor,
        mouth_crop: torch.Tensor,
        boundary_crop: torch.Tensor,
        geometry_render_crop: torch.Tensor,
        cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.roi_refiner is None:
            raise RuntimeError("ROI refiner is not enabled for this checkpoint/model")
        x = torch.cat([masked_crop, coarse_crop, mouth_crop, boundary_crop, geometry_render_crop], dim=1)
        return self.roi_refiner(x, cond)


def compose_generated_face(
    masked_rgb: torch.Tensor,
    generated_rgb: torch.Tensor,
    alpha: torch.Tensor,
    blend_mask: torch.Tensor,
    absolute_rgb: bool = False,
    feather_radius: int = 0,
    expand_radius: int = 0,
) -> torch.Tensor:
    expanded_blend = build_expanded_blend_mask(blend_mask, expand_radius=expand_radius, feather_radius=feather_radius)
    mix = torch.clamp(alpha * expanded_blend, 0.0, 1.0)
    if bool(absolute_rgb):
        refined = masked_rgb * (1.0 - mix) + generated_rgb * mix
    else:
        refined = masked_rgb + generated_rgb * mix
    return torch.clamp(refined, 0.0, 1.0)
