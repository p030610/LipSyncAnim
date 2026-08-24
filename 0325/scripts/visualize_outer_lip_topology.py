from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from pose_aware_roi_generator.geometry import adapt_canonical_points_to_view, load_geometry81, load_pose6, points_to_pixels
from pose_aware_roi_generator.rasterizer import INNER_LIP_NODES, OUTER_LIP_ORDER, GeometryRasterizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize the exact V4 outer-lip topology in ROI coordinates.")
    parser.add_argument("--roi", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=192)
    return parser.parse_args()


def draw_numbered_points(image: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    canvas = image.copy()
    inner = set(INNER_LIP_NODES)
    for index, (x, y) in enumerate(pixels):
        point = (int(round(x)), int(round(y)))
        color = (45, 175, 245) if index not in inner else (235, 210, 70)
        radius = 3 if index not in inner else 2
        cv2.circle(canvas, point, radius, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, str(index), (point[0] + 3, point[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (15, 15, 15), 2, cv2.LINE_AA)
        cv2.putText(canvas, str(index), (point[0] + 3, point[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, color, 1, cv2.LINE_AA)
    return canvas


def draw_outer_order(image: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    canvas = image.copy()
    polygon = np.rint(pixels[list(OUTER_LIP_ORDER)]).astype(np.int32)
    cv2.polylines(canvas, [polygon], True, (45, 190, 255), 2, cv2.LINE_AA)
    for order, index in enumerate(OUTER_LIP_ORDER):
        x, y = np.rint(pixels[index]).astype(int)
        cv2.circle(canvas, (x, y), 4, (45, 190, 255), -1, cv2.LINE_AA)
        label = f"{order}:{index}"
        cv2.putText(canvas, label, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.27, (15, 15, 15), 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.27, (45, 190, 255), 1, cv2.LINE_AA)
    return canvas


def add_title(image: np.ndarray, title: str) -> np.ndarray:
    bar = np.full((28, image.shape[1], 3), 28, dtype=np.uint8)
    cv2.putText(bar, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    return np.concatenate([bar, image], axis=0)


def main() -> None:
    args = parse_args()
    size = int(args.image_size)
    roi = cv2.imread(str(args.roi), cv2.IMREAD_COLOR)
    if roi is None:
        raise FileNotFoundError(args.roi)
    roi = cv2.resize(roi, (size, size), interpolation=cv2.INTER_AREA)
    geometry = load_geometry81(args.geometry)
    pose = load_pose6(args.pose)
    geometry_t = torch.from_numpy(geometry[None])
    pose_t = torch.from_numpy(pose[None])
    with torch.inference_mode():
        points = geometry_t[:, :80].reshape(1, 40, 2)
        view_points = adapt_canonical_points_to_view(points, pose_t)
        pixels = points_to_pixels(view_points, size, geometry_scale=0.92)[0].numpy()
        raster = GeometryRasterizer(image_size=size, geometry_scale=0.92, use_mouth_topology=True)
        soft_mask = raster(geometry_t, pose_t)["lip_mask"][0, 0].numpy()

    all_points = draw_numbered_points(roi, pixels)
    outer_order = draw_outer_order(roi, pixels)
    mask_u8 = np.uint8(np.clip(soft_mask, 0.0, 1.0) * 255)
    mask_color = cv2.applyColorMap(mask_u8, cv2.COLORMAP_TURBO)
    overlay = cv2.addWeighted(roi, 0.42, mask_color, 0.58, 0.0)
    polygon = np.rint(pixels[list(OUTER_LIP_ORDER)]).astype(np.int32)
    cv2.polylines(overlay, [polygon], True, (255, 255, 255), 1, cv2.LINE_AA)

    panels = [
        add_title(all_points, "40 points: outer orange / inner cyan"),
        add_title(outer_order, "Outer traversal: order:index"),
        add_title(overlay, "V4 soft polygon mask"),
    ]
    scale = 2
    panels = [cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) for panel in panels]
    sheet = np.concatenate(panels, axis=1)
    footer_h = 84
    footer = np.full((footer_h, sheet.shape[1], 3), 28, dtype=np.uint8)
    order_text = "OUTER_LIP_ORDER = " + ", ".join(str(index) for index in OUTER_LIP_ORDER)
    cv2.putText(footer, order_text[:125], (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(footer, order_text[125:], (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(footer, f"source: {args.roi.name}", (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (170, 170, 170), 1, cv2.LINE_AA)
    sheet = np.concatenate([sheet, footer], axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), sheet)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
