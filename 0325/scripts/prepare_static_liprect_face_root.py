from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


LIP_INDICES = sorted(
    {
        0,
        13,
        14,
        17,
        37,
        39,
        40,
        61,
        78,
        80,
        81,
        82,
        84,
        87,
        88,
        91,
        95,
        146,
        178,
        181,
        185,
        191,
        267,
        269,
        270,
        291,
        308,
        310,
        311,
        312,
        314,
        317,
        318,
        321,
        324,
        375,
        402,
        405,
        409,
        415,
    }
)

NOSE_INDICES = sorted(
    {
        1,
        2,
        4,
        5,
        6,
        45,
        51,
        94,
        97,
        98,
        168,
        195,
        197,
        275,
        278,
        279,
        281,
        294,
        326,
        327,
        344,
        360,
        420,
        440,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a static LipSyncAnim face-root using a rectangular lip-landmark mouth mask.")
    parser.add_argument("--source-face", type=Path, required=True, help="512-ish original face crop image.")
    parser.add_argument("--face-landmarker", type=Path, required=True, help="MediaPipe face_landmarker.task.")
    parser.add_argument("--out-root", type=Path, required=True, help="Output run root.")
    parser.add_argument("--video-id", default="TRACER_voice_liprect13")
    parser.add_argument("--frames", type=int, default=390)
    parser.add_argument("--x-margin", type=float, default=0.50, help="Horizontal margin as a fraction of lip bbox width.")
    parser.add_argument("--top-margin", type=float, default=0.55, help="Top margin as a fraction of lip bbox height, before nose clamp.")
    parser.add_argument("--bottom-margin", type=float, default=1.40, help="Bottom margin as a fraction of lip bbox height.")
    parser.add_argument(
        "--target-width-scale",
        type=float,
        default=0.0,
        help="If > 0, set final ROI width to lip bbox width times this value instead of using x-margin.",
    )
    parser.add_argument(
        "--target-height-scale",
        type=float,
        default=0.0,
        help="If > 0, set final ROI height to lip bbox height times this value instead of using top/bottom margins.",
    )
    parser.add_argument(
        "--vertical-center-bias",
        type=float,
        default=0.0,
        help="When target-height-scale is used, shift the ROI center by this fraction of lip bbox height. Positive moves down.",
    )
    parser.add_argument("--nose-safety-px", type=int, default=8, help="Keep rect top at least this many pixels below nose landmark bottom.")
    parser.add_argument("--jpg-quality", type=int, default=95)
    return parser.parse_args()


def detect_landmarks(rgb: np.ndarray, model_path: Path):
    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        raise RuntimeError(f"No face landmarks detected in {model_path}")
    return result.face_landmarks[0]


def points_for_indices(landmarks, indices: list[int], width: int, height: int) -> np.ndarray:
    return np.asarray([[landmarks[i].x * width, landmarks[i].y * height] for i in indices], dtype=np.float32)


def clamp_box(x0: float, y0: float, x1: float, y1: float, width: int, height: int) -> tuple[int, int, int, int]:
    left = int(np.clip(round(x0), 0, max(0, width - 1)))
    top = int(np.clip(round(y0), 0, max(0, height - 1)))
    right = int(np.clip(round(x1), left + 1, width))
    bottom = int(np.clip(round(y1), top + 1, height))
    return left, top, right - left, bottom - top


def lip_rect_from_landmarks(
    landmarks,
    width: int,
    height: int,
    x_margin: float,
    top_margin: float,
    bottom_margin: float,
    target_width_scale: float,
    target_height_scale: float,
    vertical_center_bias: float,
    nose_safety_px: int,
) -> tuple[tuple[int, int, int, int], dict[str, object]]:
    lip = points_for_indices(landmarks, LIP_INDICES, width, height)
    nose = points_for_indices(landmarks, NOSE_INDICES, width, height)

    lip_min = lip.min(axis=0)
    lip_max = lip.max(axis=0)
    lip_w = float(max(1.0, lip_max[0] - lip_min[0]))
    lip_h = float(max(1.0, lip_max[1] - lip_min[1]))
    nose_bottom = float(nose[:, 1].max())

    use_target_size = target_width_scale > 0.0 or target_height_scale > 0.0
    if use_target_size:
        roi_w = lip_w * float(target_width_scale if target_width_scale > 0.0 else 1.0 + 2.0 * x_margin)
        roi_h = lip_h * float(target_height_scale if target_height_scale > 0.0 else 1.0 + top_margin + bottom_margin)
        roi_w = max(lip_w, roi_w)
        roi_h = max(lip_h, roi_h)
        cx = float((lip_min[0] + lip_max[0]) * 0.5)
        cy = float((lip_min[1] + lip_max[1]) * 0.5 + lip_h * vertical_center_bias)
        x0 = cx - roi_w * 0.5
        x1 = cx + roi_w * 0.5
        y0 = cy - roi_h * 0.5
        min_top = nose_bottom + float(nose_safety_px)
        if y0 < min_top:
            y0 = min_top
        y1 = y0 + roi_h
    else:
        x0 = lip_min[0] - lip_w * float(x_margin)
        x1 = lip_max[0] + lip_w * float(x_margin)
        y0 = lip_min[1] - lip_h * float(top_margin)
        y0 = max(y0, nose_bottom + float(nose_safety_px))
        y1 = lip_max[1] + lip_h * float(bottom_margin)

    bbox = clamp_box(x0, y0, x1, y1, width, height)
    meta = {
        "lip_bbox_xyxy": [float(lip_min[0]), float(lip_min[1]), float(lip_max[0]), float(lip_max[1])],
        "nose_bbox_xyxy": [float(nose[:, 0].min()), float(nose[:, 1].min()), float(nose[:, 0].max()), nose_bottom],
        "nose_safety_px": int(nose_safety_px),
        "margins": {
            "x_margin": float(x_margin),
            "top_margin": float(top_margin),
            "bottom_margin": float(bottom_margin),
        },
        "target_size": {
            "enabled": bool(use_target_size),
            "target_width_scale": float(target_width_scale),
            "target_height_scale": float(target_height_scale),
            "vertical_center_bias": float(vertical_center_bias),
        },
        "mouth_rect_xywh": [int(v) for v in bbox],
    }
    return bbox, meta


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        data = src.read_bytes()
        dst.write_bytes(data)


def draw_preview(original: np.ndarray, masked: np.ndarray, bbox: tuple[int, int, int, int], lip_pts: np.ndarray, nose_pts: np.ndarray) -> np.ndarray:
    x, y, w, h = bbox
    overlay = original.copy()
    cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), (0, 255, 255), 2)
    for px, py in lip_pts.astype(np.int32):
        cv2.circle(overlay, (int(px), int(py)), 2, (0, 255, 0), -1, lineType=cv2.LINE_AA)
    for px, py in nose_pts.astype(np.int32):
        cv2.circle(overlay, (int(px), int(py)), 1, (255, 0, 0), -1, lineType=cv2.LINE_AA)
    crop = original[y : y + h, x : x + w]
    crop_sq = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
    panels = [original, overlay, masked, crop_sq]
    labels = ["original", "lip landmarks + rect", "rect mouth-hole", "reference ROI crop"]
    labeled = []
    for label, panel in zip(labels, panels):
        canvas = panel.copy()
        cv2.putText(canvas, label, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, label, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
        labeled.append(canvas)
    return np.concatenate(labeled, axis=1)


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.imread(str(args.source_face), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(args.source_face)

    height, width = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    landmarks = detect_landmarks(rgb, args.face_landmarker)
    bbox, meta = lip_rect_from_landmarks(
        landmarks,
        width,
        height,
        args.x_margin,
        args.top_margin,
        args.bottom_margin,
        args.target_width_scale,
        args.target_height_scale,
        args.vertical_center_bias,
        args.nose_safety_px,
    )
    x, y, w, h = bbox

    face_root = args.out_root / "data" / "masked_landmark_out" / args.video_id
    original_dir = face_root / "original"
    masked_dir = face_root / "masked"
    original_dir.mkdir(parents=True, exist_ok=True)
    masked_dir.mkdir(parents=True, exist_ok=True)

    masked = image_bgr.copy()
    masked[y : y + h, x : x + w] = 0

    source_copy = args.out_root / "source_face.jpg"
    cv2.imwrite(str(source_copy), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(args.jpg_quality)])
    masked_one = args.out_root / "source_face_liprect_masked.jpg"
    cv2.imwrite(str(masked_one), masked, [cv2.IMWRITE_JPEG_QUALITY, int(args.jpg_quality)])

    for idx in range(int(args.frames)):
        name = f"crop_f{idx}_p1_mask.jpg"
        link_or_copy(source_copy, original_dir / name)
        cv2.imwrite(str(masked_dir / name), masked, [cv2.IMWRITE_JPEG_QUALITY, int(args.jpg_quality)])

    roi_dir = args.out_root / "data" / "Image" / "TRACER_roi"
    roi_dir.mkdir(parents=True, exist_ok=True)
    roi_crop = image_bgr[y : y + h, x : x + w]
    roi_path = roi_dir / f"{args.video_id}_f0.jpg"
    cv2.imwrite(str(roi_path), roi_crop, [cv2.IMWRITE_JPEG_QUALITY, int(args.jpg_quality)])

    lip_pts = points_for_indices(landmarks, LIP_INDICES, width, height)
    nose_pts = points_for_indices(landmarks, NOSE_INDICES, width, height)
    preview = draw_preview(image_bgr, masked, bbox, lip_pts, nose_pts)
    preview_path = args.out_root / "liprect_preprocess_preview.jpg"
    cv2.imwrite(str(preview_path), preview, [cv2.IMWRITE_JPEG_QUALITY, int(args.jpg_quality)])

    summary = {
        "video_id": args.video_id,
        "frames": int(args.frames),
        "source_face": str(args.source_face),
        "source_copy": str(source_copy),
        "face_root": str(args.out_root / "data" / "masked_landmark_out"),
        "masked_dir": str(masked_dir),
        "original_dir": str(original_dir),
        "reference_roi": str(roi_path),
        "preview": str(preview_path),
        **meta,
    }
    (args.out_root / "liprect_preprocess_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
