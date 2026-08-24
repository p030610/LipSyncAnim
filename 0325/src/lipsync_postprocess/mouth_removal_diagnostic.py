from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .inpainting import inpaint_original_mouth
from .masks import build_roi_core_from_masked_frame, parse_frame_idx, sorted_masked_paths
from .parsing import DEFAULT_FACEXFORMER_ROOT, build_face_parser, parse_lip_masks


OUTER_LIP_INDICES = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate semantic-parser mouth removal constrained by LipSyncAnim ROI rectangles."
    )
    parser.add_argument("--face-root", type=Path, required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parser-backend", choices=("facexformer", "parsenet"), default="facexformer")
    parser.add_argument("--parsing-checkpoint", type=Path, default=None)
    parser.add_argument("--facexformer-root", type=Path, default=DEFAULT_FACEXFORMER_ROOT)
    parser.add_argument("--face-landmarker", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--reuse-existing-masks",
        action="store_true",
        help="Reuse masks_parsenet and masks_mediapipe_lip_hull from the output directory.",
    )
    parser.add_argument("--roi-expand", type=float, default=1.0)
    parser.add_argument("--roi-expand-x", type=float, default=1.20)
    parser.add_argument("--roi-expand-y", type=float, default=1.10)
    parser.add_argument("--lip-prob-high", type=float, default=0.55)
    parser.add_argument("--lip-prob-low", type=float, default=0.15)
    parser.add_argument("--close-radius", type=int, default=2)
    parser.add_argument("--erase-dilate-x", type=int, default=5)
    parser.add_argument("--erase-dilate-y", type=int, default=3)
    parser.add_argument("--min-parse-pixels", type=int, default=12)
    parser.add_argument("--inpaint-method", choices=["telea", "ns"], default="telea")
    parser.add_argument("--inpaint-radius", type=float, default=5.0)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--output-size", type=int, default=310)
    parser.add_argument("--blur-samples", type=int, default=12)
    parser.add_argument("--figure-frames", default="10,65,69,117,126")
    parser.add_argument("--crf", type=int, default=16)
    return parser.parse_args()


def remove_small_components(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    binary = (mask > 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean = np.zeros_like(binary)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= int(min_pixels):
            clean[labels == label] = 1
    return clean


def expanded_rect_gate(
    bbox: tuple[int, int, int, int],
    shape: tuple[int, int],
    scale_x: float,
    scale_y: float,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    image_h, image_w = shape
    x, y, w, h = bbox
    center_x = x + w * 0.5
    center_y = y + h * 0.5
    next_w = max(1, int(round(w * float(scale_x))))
    next_h = max(1, int(round(h * float(scale_y))))
    left = int(np.clip(round(center_x - next_w * 0.5), 0, max(0, image_w - 1)))
    top = int(np.clip(round(center_y - next_h * 0.5), 0, max(0, image_h - 1)))
    right = int(np.clip(left + next_w, left + 1, image_w))
    bottom = int(np.clip(top + next_h, top + 1, image_h))
    gate = np.zeros(shape, dtype=np.float32)
    gate[top:bottom, left:right] = 1.0
    return gate, (left, top, right - left, bottom - top)


def connected_probability_region(
    probability: np.ndarray,
    roi_gate: np.ndarray,
    high_threshold: float,
    low_threshold: float,
    min_pixels: int,
) -> np.ndarray:
    gate = roi_gate > 0.5
    high = (probability >= float(high_threshold)) & gate
    low = (probability >= float(low_threshold)) & gate
    if not np.any(high):
        return np.zeros_like(probability, dtype=np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(low.astype(np.uint8), connectivity=8)
    selected_labels = set(int(value) for value in np.unique(labels[high]) if int(value) > 0)
    connected = np.zeros_like(labels, dtype=np.uint8)
    for label in selected_labels:
        if int(stats[label, cv2.CC_STAT_AREA]) >= int(min_pixels):
            connected[labels == label] = 1
    return connected


def keep_components_touching_anchor(mask: np.ndarray, anchor: np.ndarray, radius: int = 2) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    anchor_binary = (anchor > 0.5).astype(np.uint8)
    if not np.any(binary) or not np.any(anchor_binary):
        return binary

    radius = max(0, int(radius))
    if radius > 0:
        size = radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        anchor_binary = cv2.dilate(anchor_binary, kernel)

    count, labels = cv2.connectedComponents(binary, connectivity=8)
    keep = np.zeros_like(binary)
    for label in range(1, count):
        component = labels == label
        if np.any(component & (anchor_binary > 0)):
            keep[component] = 1
    return keep


def build_roi_gated_erase_mask(
    parsed_mask: np.ndarray,
    roi_gate: np.ndarray,
    close_radius: int,
    erase_dilate: int,
    min_parse_pixels: int,
    landmark_mask: np.ndarray | None = None,
    high_threshold: float = 0.55,
    low_threshold: float = 0.15,
    erase_dilate_y: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    gate = (roi_gate > 0.5).astype(np.uint8)
    gated = connected_probability_region(
        parsed_mask,
        gate,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
        min_pixels=min_parse_pixels,
    )
    support = gated.copy()
    if landmark_mask is not None:
        gated = keep_components_touching_anchor(gated, landmark_mask, radius=2)
        support = np.maximum(gated, ((landmark_mask > 0.5) & (gate > 0)).astype(np.uint8))

    close_radius = max(0, int(close_radius))
    if close_radius > 0:
        size = close_radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, kernel)

    points = cv2.findNonZero(support)
    if points is None:
        return gated.astype(np.float32), gated.astype(np.float32)

    # Filling the lip hull also covers teeth and the open-mouth cavity between lip classes.
    hull = cv2.convexHull(points)
    erase = np.zeros_like(gated)
    cv2.fillConvexPoly(erase, hull, 1)

    erase_dilate_x = max(0, int(erase_dilate))
    erase_dilate_y = erase_dilate_x if erase_dilate_y is None else max(0, int(erase_dilate_y))
    if erase_dilate_x > 0 or erase_dilate_y > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (erase_dilate_x * 2 + 1, erase_dilate_y * 2 + 1),
        )
        erase = cv2.dilate(erase, kernel)
    erase *= gate
    return gated.astype(np.float32), erase.astype(np.float32)


def detect_mediapipe_lip_hulls(
    frames: list[np.ndarray],
    model_path: Path | None,
) -> tuple[list[np.ndarray], list[int]]:
    if model_path is None:
        return [np.zeros(frame.shape[:2], dtype=np.float32) for frame in frames], list(range(len(frames)))

    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path.resolve())),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.35,
    )
    masks: list[np.ndarray] = []
    failed: list[int] = []
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for index, frame in enumerate(tqdm(frames, desc="MediaPipe lips")):
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            if result.face_landmarks:
                height, width = frame.shape[:2]
                landmarks = result.face_landmarks[0]
                points = np.asarray(
                    [[landmarks[i].x * width, landmarks[i].y * height] for i in OUTER_LIP_INDICES],
                    dtype=np.float32,
                )
                points[:, 0] = np.clip(points[:, 0], 0, width - 1)
                points[:, 1] = np.clip(points[:, 1], 0, height - 1)
                cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
            else:
                failed.append(index)
            masks.append(mask.astype(np.float32))
    return masks, failed


def probability_heatmap(frame: np.ndarray, probability: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(np.clip(probability, 0.0, 1.0) * 255), cv2.COLORMAP_TURBO)
    return cv2.addWeighted(frame, 0.45, heat, 0.55, 0.0)


def roi_laplacian_score(frame: np.ndarray, roi_gate: np.ndarray) -> float:
    x, y, w, h = cv2.boundingRect((roi_gate > 0.5).astype(np.uint8))
    if w <= 1 or h <= 1:
        return 0.0
    crop = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def mask_overlay(frame: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    output = frame.copy()
    selected = mask > 0.5
    if np.any(selected):
        tint = np.zeros_like(output)
        tint[:] = color
        output[selected] = cv2.addWeighted(output[selected], 0.42, tint[selected], 0.58, 0.0)
        contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, color, 1, cv2.LINE_AA)
    return output


def resize_square(frame: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)


def panel(frame: np.ndarray, label: str, size: int) -> np.ndarray:
    image = resize_square(frame, size)
    header = np.zeros((28, size, 3), dtype=np.uint8)
    cv2.putText(header, label, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([header, image])


def run_ffmpeg(frame_pattern: Path, output: Path, fps: float, crf: int) -> None:
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        f"{fps:.8f}",
        "-i",
        str(frame_pattern),
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(command)}\n{result.stderr}")


def main() -> None:
    args = parse_args()
    face_root = args.face_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    masked_paths = sorted_masked_paths(face_root, args.video_id)
    original_dir = face_root / args.video_id / "original"
    records: list[dict[str, object]] = []
    frames: list[np.ndarray] = []
    masked_frames: list[np.ndarray] = []
    frame_ids: list[int] = []
    roi_gates: list[np.ndarray] = []
    roi_boxes: list[tuple[int, int, int, int]] = []
    exact_roi_boxes: list[tuple[int, int, int, int]] = []

    for masked_path in masked_paths:
        frame_id = parse_frame_idx(masked_path)
        if frame_id is None:
            continue
        original_path = original_dir / masked_path.name
        frame = cv2.imread(str(original_path), cv2.IMREAD_COLOR)
        masked = cv2.imread(str(masked_path), cv2.IMREAD_COLOR)
        if frame is None or masked is None:
            raise FileNotFoundError(original_path if frame is None else masked_path)
        if masked.shape[:2] != frame.shape[:2]:
            masked = cv2.resize(masked, frame.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        _, exact_roi_box = build_roi_core_from_masked_frame(
            masked,
            frame.shape[:2],
            bbox_expand=args.roi_expand,
            top_trim=0.0,
            mask_base="roi",
        )
        roi_gate, roi_box = expanded_rect_gate(
            exact_roi_box,
            frame.shape[:2],
            scale_x=args.roi_expand_x,
            scale_y=args.roi_expand_y,
        )
        frames.append(frame)
        masked_frames.append(masked)
        frame_ids.append(frame_id)
        roi_gates.append(roi_gate)
        roi_boxes.append(roi_box)
        exact_roi_boxes.append(exact_roi_box)

    if args.reuse_existing_masks:
        parsed_masks = []
        landmark_masks = []
        mediapipe_failed_indices = []
        for index, (frame_id, frame) in enumerate(zip(frame_ids, frames)):
            parsed_path = output_dir / "masks_parsenet" / f"frame_{frame_id:04d}.png"
            landmark_path = output_dir / "masks_mediapipe_lip_hull" / f"frame_{frame_id:04d}.png"
            parsed = cv2.imread(str(parsed_path), cv2.IMREAD_GRAYSCALE)
            landmark = cv2.imread(str(landmark_path), cv2.IMREAD_GRAYSCALE)
            if parsed is None or landmark is None:
                raise FileNotFoundError(parsed_path if parsed is None else landmark_path)
            parsed_masks.append(
                cv2.resize(parsed, frame.shape[1::-1], interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            )
            landmark_mask = cv2.resize(landmark, frame.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255.0
            landmark_masks.append(landmark_mask)
            if not np.any(landmark_mask > 0.5):
                mediapipe_failed_indices.append(index)
    else:
        parser = build_face_parser(
            args.parser_backend,
            args.parsing_checkpoint,
            device=args.device,
            facexformer_root=args.facexformer_root,
        )
        if args.channels_last:
            import torch

            parser = parser.to(memory_format=torch.channels_last)
        parsed_masks = []
        for start in tqdm(range(0, len(frames), args.batch_size), desc=args.parser_backend):
            parsed_masks.extend(
                parse_lip_masks(
                    frames[start : start + args.batch_size],
                    parser,
                    min_pixels=1,
                    amp=args.amp,
                    channels_last=args.channels_last,
                    soft=True,
                )
            )

        landmark_masks, mediapipe_failed_indices = detect_mediapipe_lip_hulls(frames, args.face_landmarker)

    original_frames_dir = output_dir / "frames_original"
    diagnostic_frames_dir = output_dir / "frames_diagnostic"
    cleanplate_frames_dir = output_dir / "frames_cleanplate"
    raw_mask_dir = output_dir / "masks_parsenet"
    gated_mask_dir = output_dir / "masks_roi_gated"
    landmark_mask_dir = output_dir / "masks_mediapipe_lip_hull"
    erase_mask_dir = output_dir / "masks_erase"
    for directory in (
        original_frames_dir,
        diagnostic_frames_dir,
        cleanplate_frames_dir,
        raw_mask_dir,
        gated_mask_dir,
        landmark_mask_dir,
        erase_mask_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    diagnostic_images: dict[int, np.ndarray] = {}
    for sequence_index, (frame_id, frame, parsed, gate, roi_box, exact_roi_box, landmark_mask) in enumerate(
        tqdm(
            zip(frame_ids, frames, parsed_masks, roi_gates, roi_boxes, exact_roi_boxes, landmark_masks),
            total=len(frames),
            desc="Clean plate",
        )
    ):
        gated, erase = build_roi_gated_erase_mask(
            parsed,
            gate,
            close_radius=args.close_radius,
            erase_dilate=args.erase_dilate_x,
            min_parse_pixels=args.min_parse_pixels,
            landmark_mask=landmark_mask,
            high_threshold=args.lip_prob_high,
            low_threshold=args.lip_prob_low,
            erase_dilate_y=args.erase_dilate_y,
        )
        cleanplate = inpaint_original_mouth(
            frame,
            erase,
            radius=args.inpaint_radius,
            method=args.inpaint_method,
        )

        roi_vis = frame.copy()
        x, y, w, h = roi_box
        exact_x, exact_y, exact_w, exact_h = exact_roi_box
        cv2.rectangle(
            roi_vis,
            (exact_x, exact_y),
            (exact_x + exact_w - 1, exact_y + exact_h - 1),
            (0, 200, 255),
            1,
        )
        cv2.rectangle(roi_vis, (x, y), (x + w - 1, y + h - 1), (0, 255, 255), 2)
        parsed_vis = probability_heatmap(frame, parsed)
        gated_vis = mask_overlay(frame, gated, (0, 255, 0))
        landmark_vis = mask_overlay(frame, landmark_mask, (255, 0, 255))
        erase_vis = mask_overlay(frame, erase, (255, 128, 0))
        diagnostic = np.hstack(
            [
                panel(frame, f"Frame {frame_id} Original", args.output_size),
                panel(roi_vis, "Exact + expanded ROI", args.output_size),
                panel(parsed_vis, f"{args.parser_backend} lip probability", args.output_size),
                panel(gated_vis, "High/low connected", args.output_size),
                panel(landmark_vis, "MediaPipe lip hull", args.output_size),
                panel(erase_vis, "Final erase mask", args.output_size),
                panel(cleanplate, f"{args.inpaint_method} clean plate", args.output_size),
            ]
        )
        diagnostic_images[frame_id] = diagnostic

        cv2.imwrite(str(original_frames_dir / f"{sequence_index:06d}.png"), resize_square(frame, args.output_size))
        cv2.imwrite(str(diagnostic_frames_dir / f"{sequence_index:06d}.png"), diagnostic)
        cv2.imwrite(str(cleanplate_frames_dir / f"{sequence_index:06d}.png"), resize_square(cleanplate, args.output_size))
        cv2.imwrite(str(raw_mask_dir / f"frame_{frame_id:04d}.png"), (parsed * 255).astype(np.uint8))
        cv2.imwrite(str(gated_mask_dir / f"frame_{frame_id:04d}.png"), (gated * 255).astype(np.uint8))
        cv2.imwrite(str(landmark_mask_dir / f"frame_{frame_id:04d}.png"), (landmark_mask * 255).astype(np.uint8))
        cv2.imwrite(str(erase_mask_dir / f"frame_{frame_id:04d}.png"), (erase * 255).astype(np.uint8))

        records.append(
            {
                "sequence_index": sequence_index,
                "frame_id": frame_id,
                "width": frame.shape[1],
                "height": frame.shape[0],
                "roi_x": x,
                "roi_y": y,
                "roi_w": w,
                "roi_h": h,
                "roi_laplacian": roi_laplacian_score(frame, gate),
                "parsenet_high_pixels": int(np.count_nonzero(parsed >= args.lip_prob_high)),
                "parsenet_low_pixels": int(np.count_nonzero(parsed >= args.lip_prob_low)),
                "gated_pixels": int(np.count_nonzero(gated > 0.5)),
                "mediapipe_pixels": int(np.count_nonzero(landmark_mask > 0.5)),
                "erase_pixels": int(np.count_nonzero(erase > 0.5)),
                "segmentation_failed": int(np.count_nonzero(gated > 0.5)) < args.min_parse_pixels,
            }
        )

    original_video = output_dir / f"{args.video_id}_original_faces_h264.mp4"
    diagnostic_video = output_dir / f"{args.video_id}_roi_gated_mouth_removal_diagnostic_h264.mp4"
    cleanplate_video = output_dir / f"{args.video_id}_mouth_removed_cleanplate_h264.mp4"
    run_ffmpeg(original_frames_dir / "%06d.png", original_video, args.fps, args.crf)
    run_ffmpeg(diagnostic_frames_dir / "%06d.png", diagnostic_video, args.fps, args.crf)
    run_ffmpeg(cleanplate_frames_dir / "%06d.png", cleanplate_video, args.fps, args.crf)

    blur_records = sorted(records, key=lambda item: float(item["roi_laplacian"]))[: max(1, args.blur_samples)]
    blur_rows = [diagnostic_images[int(item["frame_id"])] for item in blur_records]
    blur_sheet = np.vstack(blur_rows)
    blur_sheet_path = output_dir / f"{args.video_id}_lowest_roi_sharpness_sheet.jpg"
    cv2.imwrite(str(blur_sheet_path), blur_sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])

    requested_figure_frames = [int(value.strip()) for value in args.figure_frames.split(",") if value.strip()]
    figure_frames = [frame_id for frame_id in requested_figure_frames if frame_id in diagnostic_images]
    if not figure_frames:
        figure_frames = [int(item["frame_id"]) for item in blur_records[:5]]
    figure_rows = [
        cv2.resize(
            diagnostic_images[frame_id],
            (7 * 220, int(round(diagnostic_images[frame_id].shape[0] * 220 / args.output_size))),
            interpolation=cv2.INTER_AREA,
        )
        for frame_id in figure_frames
    ]
    process_figure = np.vstack(figure_rows)
    process_figure_path = output_dir / f"{args.video_id}_soft_hybrid_mouth_removal_process_figure.jpg"
    cv2.imwrite(str(process_figure_path), process_figure, [cv2.IMWRITE_JPEG_QUALITY, 96])

    csv_path = output_dir / "frame_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    failed = [int(item["frame_id"]) for item in records if bool(item["segmentation_failed"])]
    summary = {
        "video_id": args.video_id,
        "frames": len(frames),
        "frame_ids": [min(frame_ids), max(frame_ids)],
        "parser_backend": args.parser_backend,
        "gate": "Soft semantic-parser hysteresis plus MediaPipe outer-lip hull, clipped by expanded ROI rectangle",
        "lip_probability_thresholds": {"high": args.lip_prob_high, "low": args.lip_prob_low},
        "roi_expansion": {"x": args.roi_expand_x, "y": args.roi_expand_y},
        "erase_dilation": {"x": args.erase_dilate_x, "y": args.erase_dilate_y},
        "failed_frame_ids": failed,
        "mediapipe_failed_frame_ids": [frame_ids[index] for index in mediapipe_failed_indices],
        "lowest_roi_sharpness_frame_ids": [int(item["frame_id"]) for item in blur_records],
        "outputs": {
            "original_faces": str(original_video),
            "diagnostic": str(diagnostic_video),
            "cleanplate": str(cleanplate_video),
            "motion_blur_sheet": str(blur_sheet_path),
            "process_figure": str(process_figure_path),
            "frame_metrics": str(csv_path),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
