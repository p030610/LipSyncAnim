from __future__ import annotations

import torch
import torch.nn.functional as F

from .topology import MouthTopology


def _masked_mean(values: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    if valid_mask is None:
        return values.mean()
    while valid_mask.ndim < values.ndim:
        valid_mask = valid_mask.unsqueeze(-1)
    denom = valid_mask.sum() * values.shape[-1]
    return (values * valid_mask).sum() / denom.clamp_min(1.0)


def edge_length_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    topology: MouthTopology,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    pred/target: [B, T, 40, 2]
    """
    losses = []
    edges = topology.contour_edges
    for i, j in edges:
        pred_len = torch.linalg.norm(pred[..., i, :] - pred[..., j, :], dim=-1)
        target_len = torch.linalg.norm(target[..., i, :] - target[..., j, :], dim=-1)
        diff = torch.abs(pred_len - target_len)
        if valid_mask is not None:
            diff = diff * valid_mask
        losses.append(diff)
    if not losses:
        return pred.new_tensor(0.0)
    stacked = torch.stack(losses, dim=0)
    if valid_mask is None:
        return stacked.mean()
    denom = valid_mask.sum() * len(edges)
    return stacked.sum() / denom.clamp_min(1.0)


def laplacian_coordinates(coords: torch.Tensor, topology: MouthTopology) -> torch.Tensor:
    laps = []
    contour_adjacency = topology.contour_adjacency
    for node_idx in range(coords.shape[-2]):
        neighbors = contour_adjacency.get(node_idx, ())
        if not neighbors:
            laps.append(torch.zeros_like(coords[..., node_idx, :]))
            continue
        neighbor_coords = coords[..., list(neighbors), :].mean(dim=-2)
        laps.append(coords[..., node_idx, :] - neighbor_coords)
    return torch.stack(laps, dim=-2)


def laplacian_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    topology: MouthTopology,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    pred_lap = laplacian_coordinates(pred, topology)
    target_lap = laplacian_coordinates(target, topology)
    diff = torch.abs(pred_lap - target_lap)
    if valid_mask is None:
        return diff.mean()
    frame_mask = valid_mask[:, :, None, None]
    denom = frame_mask.sum() * pred.shape[-2] * pred.shape[-1]
    return (diff * frame_mask).sum() / denom.clamp_min(1.0)


def coord_loss_for_nodes(
    pred: torch.Tensor,
    target: torch.Tensor,
    node_indices: tuple[int, ...] | list[int],
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    pred_nodes = pred[..., list(node_indices), :]
    target_nodes = target[..., list(node_indices), :]
    diff = (pred_nodes - target_nodes) ** 2
    if valid_mask is None:
        return diff.mean()
    frame_mask = valid_mask[:, :, None, None]
    denom = frame_mask.sum() * pred_nodes.shape[-2] * pred_nodes.shape[-1]
    return (diff * frame_mask).sum() / denom.clamp_min(1.0)


def inner_lip_gap(coords: torch.Tensor, topology: MouthTopology) -> torch.Tensor:
    upper = coords[..., list(topology.inner_upper_nodes), 1]
    lower = coords[..., list(topology.inner_lower_nodes), 1]
    return lower.mean(dim=-1) - upper.mean(dim=-1)


def outer_lip_gap(coords: torch.Tensor, topology: MouthTopology) -> torch.Tensor:
    upper = coords[..., list(topology.outer_upper_nodes), 1]
    lower = coords[..., list(topology.outer_lower_nodes), 1]
    return lower.mean(dim=-1) - upper.mean(dim=-1)


def mouth_aperture(coords: torch.Tensor, topology: MouthTopology) -> torch.Tensor:
    return inner_lip_gap(coords, topology)


def mouth_width(coords: torch.Tensor, node_indices: tuple[int, ...] | list[int]) -> torch.Tensor:
    xs = coords[..., list(node_indices), 0]
    return xs.max(dim=-1).values - xs.min(dim=-1).values


def inner_mouth_width(coords: torch.Tensor, topology: MouthTopology) -> torch.Tensor:
    return mouth_width(coords, topology.inner_nodes)


def outer_mouth_width(coords: torch.Tensor, topology: MouthTopology) -> torch.Tensor:
    return mouth_width(coords, topology.outer_nodes)


def aperture_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    topology: MouthTopology,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    pred_aperture = mouth_aperture(pred, topology)
    target_aperture = mouth_aperture(target, topology)
    diff = torch.abs(pred_aperture - target_aperture)
    if valid_mask is None:
        return diff.mean()
    diff = diff * valid_mask
    return diff.sum() / valid_mask.sum().clamp_min(1.0)


def rounded_tail_geometry_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    topology: MouthTopology,
    rounded_mask: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    inner_width_weight: float = 1.0,
    roundness_weight: float = 1.0,
    width_ratio_weight: float = 1.0,
    aperture_weight: float = 0.0,
) -> torch.Tensor:
    pred_inner_width = inner_mouth_width(pred, topology)
    target_inner_width = inner_mouth_width(target, topology)
    pred_outer_width = outer_mouth_width(pred, topology).clamp_min(1e-6)
    target_outer_width = outer_mouth_width(target, topology).clamp_min(1e-6)
    pred_aperture = mouth_aperture(pred, topology).abs()
    target_aperture = mouth_aperture(target, topology).abs()

    pred_ratio = pred_inner_width / pred_outer_width
    target_ratio = target_inner_width / target_outer_width
    pred_roundness = pred_aperture / pred_inner_width.clamp_min(1e-6)
    target_roundness = target_aperture / target_inner_width.clamp_min(1e-6)

    loss = pred.new_zeros(pred_inner_width.shape)
    if inner_width_weight:
        loss = loss + float(inner_width_weight) * F.smooth_l1_loss(
            pred_inner_width,
            target_inner_width,
            reduction="none",
        )
    if width_ratio_weight:
        loss = loss + float(width_ratio_weight) * F.smooth_l1_loss(
            pred_ratio,
            target_ratio,
            reduction="none",
        )
    if roundness_weight:
        loss = loss + float(roundness_weight) * F.smooth_l1_loss(
            pred_roundness,
            target_roundness,
            reduction="none",
        )
    if aperture_weight:
        loss = loss + float(aperture_weight) * F.smooth_l1_loss(
            pred_aperture,
            target_aperture,
            reduction="none",
        )

    mask = rounded_mask.float()
    if mask.ndim == 1:
        mask = mask.unsqueeze(-1)
    while mask.ndim < loss.ndim:
        mask = mask.unsqueeze(-1)
    if valid_mask is not None:
        valid = valid_mask.float()
        while valid.ndim < loss.ndim:
            valid = valid.unsqueeze(-1)
        mask = mask * valid
    denom = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denom


def rounded_latent_triplet_loss(
    latent: torch.Tensor,
    rounded_mask: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    margin: float = 0.2,
) -> torch.Tensor:
    mask = rounded_mask.reshape(-1).bool()
    if valid_mask is not None:
        mask_valid = valid_mask.reshape(-1).bool()
        latent = latent[mask_valid]
        mask = mask[mask_valid]
    if latent.shape[0] < 4 or mask.sum() < 2 or (~mask).sum() < 2:
        return latent.new_tensor(0.0)

    z = F.normalize(latent, dim=-1)
    rounded = z[mask]
    non_rounded = z[~mask]
    rounded_center = F.normalize(rounded.mean(dim=0, keepdim=True), dim=-1)
    non_rounded_center = F.normalize(non_rounded.mean(dim=0, keepdim=True), dim=-1)

    rounded_pos = 1.0 - (rounded * rounded_center).sum(dim=-1)
    rounded_neg = 1.0 - (rounded * non_rounded_center).sum(dim=-1)
    non_pos = 1.0 - (non_rounded * non_rounded_center).sum(dim=-1)
    non_neg = 1.0 - (non_rounded * rounded_center).sum(dim=-1)
    return torch.cat(
        [
            F.relu(rounded_pos - rounded_neg + float(margin)),
            F.relu(non_pos - non_neg + float(margin)),
        ],
        dim=0,
    ).mean()


def symmetry_loss(coords: torch.Tensor, topology: MouthTopology) -> torch.Tensor:
    losses = []
    for i, j in topology.symmetry_pairs:
        losses.append(torch.abs(coords[..., i, 1] - coords[..., j, 1]))
    if not losses:
        return coords.new_tensor(0.0)
    return torch.stack(losses, dim=0).mean()


def center_loss(pred: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    centers = pred.mean(dim=-2)
    diff = torch.abs(centers)
    if valid_mask is None:
        return diff.mean()
    frame_mask = valid_mask[:, :, None]
    denom = frame_mask.sum() * pred.shape[-1]
    return (diff * frame_mask).sum() / denom.clamp_min(1.0)


def teeth_loss(pred_score: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    target = target.clamp(0.0, 1.0)
    loss = F.smooth_l1_loss(pred_score, target, reduction="none")
    if valid_mask is None:
        return loss.mean()
    frame_mask = valid_mask[:, :, None]
    denom = frame_mask.sum() * target.shape[-1]
    return (loss * frame_mask).sum() / denom.clamp_min(1.0)


def gap_l1_loss(
    pred_gap: torch.Tensor,
    target_gap: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = torch.abs(pred_gap - target_gap)
    if valid_mask is None:
        return loss.mean()
    return (loss * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)


def inner_teeth_loss(
    pred: torch.Tensor,
    target_teeth: torch.Tensor,
    topology: MouthTopology,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    pred_inner_gap = inner_lip_gap(pred, topology).unsqueeze(-1)
    pred_outer_gap = outer_lip_gap(pred, topology).unsqueeze(-1).clamp_min(1e-4)
    desired_ratio = 0.02 + 0.72 * target_teeth.clamp(0.0, 1.0)
    desired_inner_gap = desired_ratio * pred_outer_gap
    loss = torch.abs(pred_inner_gap - desired_inner_gap)
    if valid_mask is None:
        return loss.mean()
    frame_mask = valid_mask[:, :, None]
    return (loss * frame_mask).sum() / frame_mask.sum().clamp_min(1.0)


def outer_teeth_loss(
    pred: torch.Tensor,
    target_teeth: torch.Tensor,
    target: torch.Tensor,
    topology: MouthTopology,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    pred_outer_gap = outer_lip_gap(pred, topology).unsqueeze(-1)
    target_outer_gap = outer_lip_gap(target, topology).unsqueeze(-1).clamp_min(1e-4)
    desired_outer_ratio = 0.92 + 0.08 * target_teeth.clamp(0.0, 1.0)
    desired_outer_gap = desired_outer_ratio * target_outer_gap
    loss = torch.abs(pred_outer_gap - desired_outer_gap)
    if valid_mask is None:
        return loss.mean()
    frame_mask = valid_mask[:, :, None]
    return (loss * frame_mask).sum() / frame_mask.sum().clamp_min(1.0)


def inner_outer_ratio_loss(
    pred: torch.Tensor,
    target_teeth: torch.Tensor,
    topology: MouthTopology,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    pred_inner_gap = inner_lip_gap(pred, topology)
    pred_outer_gap = outer_lip_gap(pred, topology)
    desired_ratio = 0.02 + 0.72 * target_teeth.clamp(0.0, 1.0).squeeze(-1)
    loss = torch.abs(pred_inner_gap - desired_ratio * pred_outer_gap)
    if valid_mask is None:
        return loss.mean()
    return (loss * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)


def closed_inner_lip_loss(
    pred: torch.Tensor,
    teeth_target: torch.Tensor,
    topology: MouthTopology,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    teeth_target = teeth_target.clamp(0.0, 1.0)
    pred_gap = inner_lip_gap(pred, topology).unsqueeze(-1)
    outer_gap = outer_lip_gap(pred, topology).unsqueeze(-1).clamp_min(1e-4)
    desired_ratio = 0.02 + 0.70 * teeth_target
    desired_gap = outer_gap * desired_ratio
    loss = torch.abs(pred_gap - desired_gap)
    if valid_mask is None:
        return loss.mean()
    frame_mask = valid_mask[:, :, None]
    denom = frame_mask.sum() * loss.shape[-1]
    return (loss * frame_mask).sum() / denom.clamp_min(1.0)


def inner_lip_containment_loss(
    pred: torch.Tensor,
    topology: MouthTopology,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    upper_inner = pred[..., list(topology.inner_upper_nodes), :]
    upper_outer = pred[..., list(topology.outer_upper_nodes), :]
    lower_inner = pred[..., list(topology.inner_lower_nodes), :]
    lower_outer = pred[..., list(topology.outer_lower_nodes), :]

    upper_x_dist = torch.abs(upper_inner[..., :, None, 0] - upper_outer[..., None, :, 0])
    lower_x_dist = torch.abs(lower_inner[..., :, None, 0] - lower_outer[..., None, :, 0])
    upper_match = torch.softmax(-12.0 * upper_x_dist, dim=-1)
    lower_match = torch.softmax(-12.0 * lower_x_dist, dim=-1)

    matched_upper_y = (upper_match * upper_outer[..., None, :, 1]).sum(dim=-1)
    matched_lower_y = (lower_match * lower_outer[..., None, :, 1]).sum(dim=-1)
    upper_penalty = F.relu(matched_upper_y + 0.01 - upper_inner[..., 1])
    lower_penalty = F.relu(lower_inner[..., 1] - (matched_lower_y - 0.01))
    return _masked_mean(torch.cat([upper_penalty, lower_penalty], dim=-1), valid_mask)
