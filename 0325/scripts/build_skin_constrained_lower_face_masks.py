from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from lipsync_postprocess.parsing import (
    LIP_LABELS,
    NOSE_LABEL,
    SKIN_LABEL,
    build_face_parser,
    parse_face_labels,
)
from lipsync_postprocess.nose_landmarks import detect_mediapipe_nose_points


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build cloth-safe local and full lower-face inpainting masks.")
    parser.add_argument("--original-dir", type=Path, required=True)
    parser.add_argument("--extended-mask-dir", type=Path, required=True)
    parser.add_argument("--parsing-checkpoint", type=Path, required=True)
    parser.add_argument("--parser-backend", choices=("facexformer", "parsenet"), default="facexformer")
    parser.add_argument("--facexformer-root", type=Path, default=Path("0325/vendor/facexformer"))
    parser.add_argument("--nose-source", choices=("mediapipe", "parser"), default="mediapipe")
    parser.add_argument("--face-landmarker", type=Path, default=Path("models/face_landmarker.task"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--video-id", default="P1_1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=260)
    parser.add_argument("--face-boundary-margin", type=int, default=6)
    parser.add_argument("--below-nose-offset", type=int, default=2)
    parser.add_argument(
        "--nose-exclusion-margin",
        type=int,
        default=2,
        help="Dilate the MediaPipe nose hull before excluding it from the requested union.",
    )
    parser.add_argument("--nose-smooth-passes", type=int, default=3)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--crf", type=int, default=14)
    return parser.parse_args()


def sorted_pngs(directory: Path) -> list[Path]:
    paths = sorted(directory.resolve().glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG files under {directory}")
    return paths


def read_resized(path: Path, size: int, grayscale: bool = False) -> np.ndarray:
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(path)
    interpolation = cv2.INTER_NEAREST if grayscale else cv2.INTER_AREA
    return cv2.resize(image, (size, size), interpolation=interpolation)


def interpolate_and_smooth(values: list[float | None], passes: int) -> np.ndarray:
    data = np.array([np.nan if value is None else value for value in values], dtype=np.float32)
    valid = np.isfinite(data)
    if not np.any(valid):
        raise RuntimeError("ParseNet did not detect a nose in any frame")
    indices = np.arange(len(data), dtype=np.float32)
    data = np.interp(indices, indices[valid], data[valid]).astype(np.float32)
    for _ in range(max(0, int(passes))):
        padded = np.pad(data, (1, 1), mode="edge")
        data = padded[:-2] * 0.25 + padded[1:-1] * 0.50 + padded[2:] * 0.25
    return data


def largest_component(mask: np.ndarray) -> np.ndarray:
    binary = np.uint8(mask > 0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(binary)
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.uint8(labels == component)


def robust_nose_bottom(labels: np.ndarray, min_area: int = 20) -> float | None:
    nose = largest_component(labels == NOSE_LABEL)
    if int(nose.sum()) < int(min_area):
        return None
    points = cv2.findNonZero(nose)
    return None if points is None else float(points[:, 0, 1].max())


def safe_face_support(labels: np.ndarray, boundary_margin: int) -> np.ndarray:
    face_classes = np.isin(labels, (SKIN_LABEL, NOSE_LABEL, *LIP_LABELS)).astype(np.uint8)
    face_classes = cv2.morphologyEx(
        face_classes,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    face_classes = largest_component(face_classes)
    contours, _ = cv2.findContours(face_classes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    silhouette = np.zeros_like(face_classes)
    if contours:
        cv2.drawContours(silhouette, contours, -1, 1, thickness=cv2.FILLED)
    face_classes = silhouette
    margin = max(0, int(boundary_margin))
    if margin > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
        face_classes = cv2.erode(face_classes, kernel)
    return largest_component(face_classes)


def below_nose_mask(face_support: np.ndarray, nose_bottom: float, nose_offset: int) -> np.ndarray:
    below = np.zeros_like(face_support)
    start = int(np.clip(round(nose_bottom) + int(nose_offset), 0, face_support.shape[0]))
    below[start:] = 1
    return face_support * below


def mediapipe_nose_mask(
    points: np.ndarray | None,
    shape: tuple[int, int],
    margin: int,
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    if points is None or len(points) < 3:
        return mask
    hull = cv2.convexHull(np.round(points).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1, lineType=cv2.LINE_AA)
    margin = max(0, int(margin))
    if margin > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
        mask = cv2.dilate(mask, kernel)
    return np.uint8(mask > 0)


def parsing_visualization(labels: np.ndarray) -> np.ndarray:
    colors = np.zeros((*labels.shape, 3), dtype=np.uint8)
    colors[labels == SKIN_LABEL] = (80, 190, 80)
    colors[labels == NOSE_LABEL] = (0, 220, 255)
    colors[np.isin(labels, LIP_LABELS)] = (40, 40, 255)
    return colors


def overlay(frame: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    result = frame.copy()
    selected = mask > 0
    if not np.any(selected):
        return result
    tint = np.zeros_like(frame)
    tint[:] = color
    result[selected] = cv2.addWeighted(result[selected], 0.42, tint[selected], 0.58, 0.0)
    contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, color, 1, cv2.LINE_AA)
    return result


def panel_row(panels: list[np.ndarray], labels: list[str], frame_index: int) -> np.ndarray:
    body = np.hstack(panels)
    width = panels[0].shape[1]
    header = np.full((50, body.shape[1], 3), 14, dtype=np.uint8)
    frame_label = f"FRAME {frame_index:04d}"
    (frame_width, _), _ = cv2.getTextSize(frame_label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
    cv2.putText(
        header,
        frame_label,
        (body.shape[1] - frame_width - 7, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    for index, label in enumerate(labels):
        cv2.putText(header, label, (index * width + 7, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([header, body])


def encode(frames: Path, output: Path, fps: float, crf: int) -> None:
    result = subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-framerate", f"{fps:.8f}",
            "-i", str(frames / "%06d.png"), "-c:v", "libx264", "-preset", "slow",
            "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ],
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def main() -> None:
    args = parse_args()
    original_paths = sorted_pngs(args.original_dir)
    extended_paths = sorted_pngs(args.extended_mask_dir)
    if len(original_paths) != len(extended_paths):
        raise ValueError(f"Input count mismatch: {len(original_paths)} != {len(extended_paths)}")
    frames = [read_resized(path, args.size) for path in original_paths]

    parser = build_face_parser(
        args.parser_backend,
        args.parsing_checkpoint.resolve(),
        device=args.device,
        facexformer_root=args.facexformer_root,
    )
    label_maps: list[np.ndarray] = []
    for start in tqdm(range(0, len(frames), args.batch_size), desc=f"Full {args.parser_backend} labels"):
        label_maps.extend(parse_face_labels(frames[start : start + args.batch_size], parser, amp=True))

    nose_points: list[np.ndarray | None]
    if args.nose_source == "mediapipe":
        nose_points = detect_mediapipe_nose_points(frames, args.face_landmarker, fps=args.fps)
        raw_nose_bottoms = [None if points is None else float(points[:, 1].max()) for points in nose_points]
    else:
        nose_points = [None] * len(label_maps)
        raw_nose_bottoms = [robust_nose_bottom(labels) for labels in label_maps]
    nose_bottoms = interpolate_and_smooth(raw_nose_bottoms, args.nose_smooth_passes)
    detected_nose_floor = interpolate_and_smooth(raw_nose_bottoms, passes=0)
    # Y grows downward. Temporal smoothing may lag a fast pose change and move
    # the cutoff into the current nose; never allow it above the detected nose.
    nose_bottoms = np.maximum(nose_bottoms, detected_nose_floor)

    output_dir = args.output_dir.resolve()
    local_dir = output_dir / "masks_local_skin_intersection"
    full_dir = output_dir / "masks_full_lower_face"
    nose_dir = output_dir / "masks_mediapipe_nose_exclusion"
    union_pre_nose_dir = output_dir / "masks_requested_union_before_nose_exclusion"
    union_dir = output_dir / "masks_corner_face_union_below_nose"
    diagnostic_dir = output_dir / "frames_diagnostic"
    for directory in (local_dir, full_dir, nose_dir, union_pre_nose_dir, union_dir, diagnostic_dir):
        directory.mkdir(parents=True, exist_ok=True)

    selected = {0, 16, 39, 70, 121, 126, 130, len(frames) - 1}
    selected_rows: list[np.ndarray] = []
    local_areas: list[int] = []
    full_areas: list[int] = []
    union_areas: list[int] = []
    union_extra_areas: list[int] = []
    nose_excluded_areas: list[int] = []
    for index, (frame, extended_path, labels, nose_bottom) in enumerate(
        tqdm(zip(frames, extended_paths, label_maps, nose_bottoms), total=len(frames), desc="Skin-constrained masks")
    ):
        extended = np.uint8(read_resized(extended_path, args.size, grayscale=True) > 0)
        safe_face = safe_face_support(labels, boundary_margin=args.face_boundary_margin)
        safe_lower = below_nose_mask(safe_face, nose_bottom, nose_offset=args.below_nose_offset)
        local = extended * safe_face
        full = safe_lower
        union_before_nose_exclusion = np.maximum(local, full)
        points = nose_points[index]
        nose_exclusion = mediapipe_nose_mask(points, frame.shape[:2], args.nose_exclusion_margin)
        union = union_before_nose_exclusion * (1 - nose_exclusion)
        local_areas.append(int(local.sum()))
        full_areas.append(int(full.sum()))
        union_areas.append(int(union.sum()))
        union_extra_areas.append(int(np.logical_and(union > 0, full == 0).sum()))
        nose_excluded_areas.append(int(np.logical_and(union_before_nose_exclusion > 0, nose_exclusion > 0).sum()))
        parse_view = cv2.addWeighted(frame, 0.55, parsing_visualization(labels), 0.45, 0.0)
        if points is not None:
            for x, y in points:
                cv2.circle(parse_view, (int(round(x)), int(round(y))), 1, (255, 255, 255), -1, cv2.LINE_AA)
        nose_contours, _ = cv2.findContours(nose_exclusion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(parse_view, nose_contours, -1, (255, 0, 255), 1, cv2.LINE_AA)
        cutoff_y = int(np.clip(round(nose_bottom), 0, frame.shape[0] - 1))
        cv2.line(parse_view, (0, cutoff_y), (frame.shape[1] - 1, cutoff_y), (0, 255, 255), 1, cv2.LINE_AA)
        diagnostic = panel_row(
            [
                frame,
                parse_view,
                overlay(frame, nose_exclusion, (255, 0, 255)),
                overlay(frame, extended, (255, 0, 255)),
                overlay(frame, local, (255, 128, 0)),
                overlay(frame, full, (0, 255, 255)),
                overlay(frame, union_before_nose_exclusion, (0, 165, 255)),
                overlay(frame, union, (0, 165, 255)),
            ],
            [
                "Original",
                f"{args.parser_backend} skin/nose/lips",
                "MediaPipe nose exclusion",
                "Corner-extended",
                "Corner x safe face",
                "Safe face below nose",
                "Union before nose exclusion",
                "Union x inverse MP nose",
            ],
            index,
        )
        cv2.imwrite(str(local_dir / f"{index:04d}.png"), local * 255)
        cv2.imwrite(str(full_dir / f"{index:04d}.png"), full * 255)
        cv2.imwrite(str(nose_dir / f"{index:04d}.png"), nose_exclusion * 255)
        cv2.imwrite(str(union_pre_nose_dir / f"{index:04d}.png"), union_before_nose_exclusion * 255)
        cv2.imwrite(str(union_dir / f"{index:04d}.png"), union * 255)
        cv2.imwrite(str(diagnostic_dir / f"{index:06d}.png"), diagnostic)
        if index in selected:
            selected_rows.append(diagnostic)

    figure_path = output_dir / f"{args.video_id}_skin_constrained_masks_figure.jpg"
    cv2.imwrite(str(figure_path), np.vstack(selected_rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    video_path = output_dir / f"{args.video_id}_skin_constrained_masks_diagnostic_h264.mp4"
    encode(diagnostic_dir, video_path, args.fps, args.crf)
    summary = {
        "frames": len(frames),
        "video_id": args.video_id,
        "parser_backend": args.parser_backend,
        "parsing_checkpoint": str(args.parsing_checkpoint.resolve()),
        "nose_source": args.nose_source,
        "face_landmarker": str(args.face_landmarker.resolve()) if args.nose_source == "mediapipe" else None,
        "nose_floor_constraint": "cutoff_y >= current detected nose bottom",
        "missing_nose_frames_interpolated": [index for index, value in enumerate(raw_nose_bottoms) if value is None],
        "face_boundary_margin": args.face_boundary_margin,
        "below_nose_offset": args.below_nose_offset,
        "nose_exclusion": "requested_union AND NOT dilated MediaPipe nose convex hull",
        "nose_exclusion_margin": args.nose_exclusion_margin,
        "mean_local_area": float(np.mean(local_areas)),
        "mean_full_lower_face_area": float(np.mean(full_areas)),
        "mean_requested_union_area": float(np.mean(union_areas)),
        "mean_pixels_removed_by_nose_exclusion": float(np.mean(nose_excluded_areas)),
        "mean_union_pixels_above_below_nose_domain": float(np.mean(union_extra_areas)),
        "local_mask_dir": str(local_dir),
        "full_mask_dir": str(full_dir),
        "mediapipe_nose_exclusion_mask_dir": str(nose_dir),
        "requested_union_before_nose_exclusion_mask_dir": str(union_pre_nose_dir),
        "requested_union_mask_dir": str(union_dir),
        "diagnostic": str(video_path),
        "figure": str(figure_path),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
