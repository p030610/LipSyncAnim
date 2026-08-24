from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from lipsync_postprocess.parsing import build_face_parser, parse_lip_masks
from pose_aware_roi_generator.geometry import adapt_canonical_points_to_view, geometry81_to_points_teeth, points_to_pixels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Erase reference lips for ROI renderer skip-path diagnostics.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--facexformer-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dilate", type=int, default=6)
    parser.add_argument("--inpaint-radius", type=float, default=5.0)
    parser.add_argument("--geometry-sequence", type=Path, default=None)
    parser.add_argument("--pose-sequence", type=Path, default=None)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=192)
    return parser.parse_args()


def geometry_lip_mask(args: argparse.Namespace, shape: tuple[int, int]) -> np.ndarray:
    if args.geometry_sequence is None or args.pose_sequence is None:
        return np.zeros(shape, dtype=np.uint8)
    geometry = np.load(args.geometry_sequence.resolve()).astype(np.float32)
    pose = np.load(args.pose_sequence.resolve()).astype(np.float32)
    index = int(np.clip(args.frame_index, 0, min(len(geometry), len(pose)) - 1))
    geometry_t = torch.from_numpy(geometry[index : index + 1])
    pose_t = torch.from_numpy(pose[index : index + 1, :6])
    points, _ = geometry81_to_points_teeth(geometry_t)
    pixels = points_to_pixels(adapt_canonical_points_to_view(points, pose_t), shape[1])
    outer = np.round(pixels[0, :20].numpy()).astype(np.int32)
    hull = cv2.convexHull(outer)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask


def chroma_lip_mask(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    a_channel = lab[..., 1]
    saturation = hsv[..., 1]
    gate = np.zeros((height, width), dtype=np.uint8)
    gate[int(height * 0.08) : int(height * 0.96), int(width * 0.08) : int(width * 0.92)] = 1
    threshold_a = max(160.0, float(np.percentile(a_channel[gate > 0], 82.0)))
    candidate = np.uint8((a_channel >= threshold_a) & (saturation >= 115) & (gate > 0))
    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 13)),
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    if count <= 1:
        return np.zeros_like(candidate)
    order = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:2] + 1
    selected = np.uint8(np.isin(labels, order))
    points = cv2.findNonZero(selected)
    if points is None:
        return np.zeros_like(candidate)
    hull = cv2.convexHull(points)
    mask = np.zeros_like(candidate)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask


def harmonic_inpaint(image: np.ndarray, mask: np.ndarray, iterations: int = 600) -> np.ndarray:
    selected = mask > 0
    solved = cv2.inpaint(image, mask * 255, 5.0, cv2.INPAINT_NS).astype(np.float32)
    fixed = image.astype(np.float32)
    kernel = np.asarray([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    for _ in range(max(1, int(iterations))):
        candidate = cv2.filter2D(solved, -1, kernel, borderType=cv2.BORDER_REFLECT_101) * 0.25
        solved[selected] = candidate[selected]
        solved[~selected] = fixed[~selected]
    return np.uint8(np.clip(solved, 0, 255))


def main() -> None:
    args = parse_args()
    image = cv2.imread(str(args.input.resolve()), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(args.input)
    image = cv2.resize(image, (args.image_size, args.image_size), interpolation=cv2.INTER_LINEAR)
    parser = build_face_parser(
        "facexformer",
        args.checkpoint.resolve(),
        device=args.device,
        facexformer_root=args.facexformer_root.resolve(),
    )
    parsed_lip = np.uint8(parse_lip_masks([image], parser, amp=True)[0] > 0.5)
    chroma_lip = chroma_lip_mask(image)
    lip = np.maximum(parsed_lip, chroma_lip)
    if not np.any(lip):
        lip = geometry_lip_mask(args, image.shape[:2])
    if not np.any(lip):
        raise RuntimeError("Neither FaceXFormer nor geometry detected lips in the ROI reference")
    radius = max(0, int(args.dilate))
    if radius:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        erase = cv2.dilate(lip, kernel)
    else:
        erase = lip
    erased = harmonic_inpaint(image, erase)

    overlay = image.copy()
    selected = erase > 0
    tint = np.zeros_like(image)
    tint[:] = (0, 255, 255)
    overlay[selected] = cv2.addWeighted(overlay[selected], 0.35, tint[selected], 0.65, 0.0)
    diagnostic = np.hstack([image, overlay, erased])
    for index, label in enumerate(("Original reference", "Erased lip mask", "Skin-context reference")):
        cv2.putText(
            diagnostic,
            label,
            (index * image.shape[1] + 5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.diagnostic.resolve().parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output.resolve()), erased)
    cv2.imwrite(str(args.diagnostic.resolve()), diagnostic)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
