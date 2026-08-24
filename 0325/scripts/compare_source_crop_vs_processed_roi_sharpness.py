from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


PAT_SOURCE = re.compile(r"^crop_f(?P<frame>\d+)_p(?P<person>\d+)(?:_mask)?\.(jpg|jpeg|png)$", re.IGNORECASE)
PAT_ROI = re.compile(r"^(?P<video_id>P\d+_\d+)_f(?P<frame>\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)


@dataclass
class CompareRow:
    video_id: str
    frame: int
    source_path: str
    processed_path: str
    source_crop_width: int
    source_crop_height: int
    processed_width: int
    processed_height: int
    landmark_pixels: int
    source_laplacian_var_native: float
    processed_laplacian_var_native: float
    source_gradient_mean_native: float
    processed_gradient_mean_native: float
    source_tenengrad_native: float
    processed_tenengrad_native: float
    source_laplacian_var_192: float
    processed_laplacian_var_192: float
    source_gradient_mean_192: float
    processed_gradient_mean_192: float
    source_tenengrad_192: float
    processed_tenengrad_192: float
    laplacian_ratio_192_source_over_processed: float
    gradient_ratio_192_source_over_processed: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare mouth crops from source face-crop landmark images against "
            "processed ROI targets with sharpness metrics."
        )
    )
    parser.add_argument("--video-id", required=True, type=str)
    parser.add_argument(
        "--source-root",
        default=Path("/home/ubuntu/LipSyncAnim/image_landmarks"),
        type=Path,
        help="Root containing per-video source face-crop images such as P8_57/crop_f133_p1_mask.jpg.",
    )
    parser.add_argument(
        "--processed-roi-root",
        default=Path("/home/ubuntu/data/lipsync/processed/Image"),
        type=Path,
        help="Root containing P*_roi processed mouth ROI frames.",
    )
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--image-size", default=192, type=int)
    parser.add_argument("--sample-count", default=16, type=int)
    parser.add_argument("--margin-ratio", default=0.28, type=float)
    parser.add_argument("--min-margin", default=10, type=int)
    return parser.parse_args()


def find_source_frames(source_root: Path, video_id: str) -> dict[int, Path]:
    source_dir = source_root / video_id
    frames: dict[int, Path] = {}
    if not source_dir.exists():
        return frames
    for path in sorted(source_dir.iterdir()):
        if not path.is_file():
            continue
        match = PAT_SOURCE.match(path.name)
        if match is None:
            continue
        frame = int(match.group("frame"))
        # Prefer masked landmark images when both variants exist because they expose
        # the mouth landmark locations needed for a direct crop proxy.
        if frame not in frames or "_mask" in path.stem:
            frames[frame] = path
    return frames


def find_processed_frames(processed_roi_root: Path, video_id: str) -> dict[int, Path]:
    subject = video_id.split("_")[0]
    roi_dir = processed_roi_root / f"{subject}_roi"
    frames: dict[int, Path] = {}
    for path in sorted(roi_dir.glob(f"{video_id}_f*.jpg")) + sorted(roi_dir.glob(f"{video_id}_f*.png")):
        match = PAT_ROI.match(path.name)
        if match is None:
            continue
        frames[int(match.group("frame"))] = path
    return frames


def detect_yellow_landmarks_bgr(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    b, g, r = cv2.split(img)
    b_i = b.astype(np.int16)
    g_i = g.astype(np.int16)
    r_i = r.astype(np.int16)
    lower_face = np.zeros((h, w), dtype=np.uint8)
    lower_face[int(h * 0.42) : int(h * 0.86), int(w * 0.12) : int(w * 0.88)] = 1
    # The available source proxy contains yellow landmark overlays.  A pure HSV
    # threshold also catches skin/nose pixels after JPEG compression, so use a
    # stricter chroma test that looks for yellow dots specifically.
    yellow = (
        (r_i > 160)
        & (g_i > 130)
        & (b_i < 150)
        & ((r_i - b_i) > 50)
        & ((g_i - b_i) > 35)
        & ((((r_i + g_i) / 2) - b_i) > 55)
        & (lower_face > 0)
    ).astype(np.uint8)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    yellow = cv2.dilate(yellow, np.ones((7, 7), np.uint8), iterations=1)
    return yellow


def crop_from_landmarks(img: np.ndarray, landmark_mask: np.ndarray, margin_ratio: float, min_margin: int) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    ys, xs = np.where(landmark_mask > 0)
    if len(xs) < 8:
        return None
    h, w = img.shape[:2]
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    mx = max(min_margin, int(round(bw * margin_ratio)))
    my = max(min_margin, int(round(bh * margin_ratio)))
    x0 = max(0, x0 - mx)
    x1 = min(w, x1 + mx)
    y0 = max(0, y0 - my)
    y1 = min(h, y1 + my)
    if x1 <= x0 or y1 <= y0:
        return None
    return img[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)


def remove_landmark_overlay(img: np.ndarray, landmark_mask: np.ndarray) -> np.ndarray:
    if int(landmark_mask.sum()) == 0:
        return img
    inpaint_mask = cv2.dilate((landmark_mask > 0).astype(np.uint8) * 255, np.ones((7, 7), np.uint8), iterations=1)
    return cv2.inpaint(img, inpaint_mask, 3, cv2.INPAINT_TELEA)


def sharpness_metrics(img: np.ndarray) -> tuple[float, float, float]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    return float(lap.var()), float(grad.mean()), float((gx * gx + gy * gy).mean())


def resize_square(img: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)


def safe_ratio(num: float, den: float) -> float:
    return float(num / den) if abs(den) > 1e-12 else 0.0


def compare_frame(
    video_id: str,
    frame: int,
    source_path: Path,
    processed_path: Path,
    image_size: int,
    margin_ratio: float,
    min_margin: int,
    debug_crop_dir: Path | None = None,
) -> CompareRow | None:
    source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    processed = cv2.imread(str(processed_path), cv2.IMREAD_COLOR)
    if source is None or processed is None:
        return None

    landmark_mask = detect_yellow_landmarks_bgr(source)
    source_clean = remove_landmark_overlay(source, landmark_mask)
    cropped = crop_from_landmarks(source_clean, landmark_mask, margin_ratio, min_margin)
    if cropped is None:
        return None
    source_crop, box = cropped

    if debug_crop_dir is not None:
        debug_crop_dir.mkdir(parents=True, exist_ok=True)
        overlay = source.copy()
        x0, y0, x1, y1 = box
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 255, 255), 2)
        cv2.imwrite(str(debug_crop_dir / f"{video_id}_f{frame:04d}_source_box.jpg"), overlay)
        cv2.imwrite(str(debug_crop_dir / f"{video_id}_f{frame:04d}_source_crop_inpainted.jpg"), source_crop)
        cv2.imwrite(str(debug_crop_dir / f"{video_id}_f{frame:04d}_processed_roi.jpg"), processed)

    src_lap, src_grad, src_ten = sharpness_metrics(source_crop)
    roi_lap, roi_grad, roi_ten = sharpness_metrics(processed)
    source_192 = resize_square(source_crop, image_size)
    processed_192 = resize_square(processed, image_size)
    src_lap_192, src_grad_192, src_ten_192 = sharpness_metrics(source_192)
    roi_lap_192, roi_grad_192, roi_ten_192 = sharpness_metrics(processed_192)
    sh, sw = source_crop.shape[:2]
    rh, rw = processed.shape[:2]
    return CompareRow(
        video_id=video_id,
        frame=frame,
        source_path=str(source_path),
        processed_path=str(processed_path),
        source_crop_width=int(sw),
        source_crop_height=int(sh),
        processed_width=int(rw),
        processed_height=int(rh),
        landmark_pixels=int(landmark_mask.sum()),
        source_laplacian_var_native=src_lap,
        processed_laplacian_var_native=roi_lap,
        source_gradient_mean_native=src_grad,
        processed_gradient_mean_native=roi_grad,
        source_tenengrad_native=src_ten,
        processed_tenengrad_native=roi_ten,
        source_laplacian_var_192=src_lap_192,
        processed_laplacian_var_192=roi_lap_192,
        source_gradient_mean_192=src_grad_192,
        processed_gradient_mean_192=roi_grad_192,
        source_tenengrad_192=src_ten_192,
        processed_tenengrad_192=roi_ten_192,
        laplacian_ratio_192_source_over_processed=safe_ratio(src_lap_192, roi_lap_192),
        gradient_ratio_192_source_over_processed=safe_ratio(src_grad_192, roi_grad_192),
    )


def stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float32)
    return {
        "min": float(arr.min()),
        "p25": float(np.percentile(arr, 25)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "max": float(arr.max()),
    }


def summarize(rows: list[CompareRow]) -> dict[str, object]:
    if not rows:
        return {}
    return {
        "frames_compared": len(rows),
        "source_crop_width": stats([r.source_crop_width for r in rows]),
        "source_crop_height": stats([r.source_crop_height for r in rows]),
        "processed_width": stats([r.processed_width for r in rows]),
        "processed_height": stats([r.processed_height for r in rows]),
        "source_laplacian_var_192": stats([r.source_laplacian_var_192 for r in rows]),
        "processed_laplacian_var_192": stats([r.processed_laplacian_var_192 for r in rows]),
        "source_gradient_mean_192": stats([r.source_gradient_mean_192 for r in rows]),
        "processed_gradient_mean_192": stats([r.processed_gradient_mean_192 for r in rows]),
        "laplacian_ratio_192_source_over_processed": stats([r.laplacian_ratio_192_source_over_processed for r in rows]),
        "gradient_ratio_192_source_over_processed": stats([r.gradient_ratio_192_source_over_processed for r in rows]),
        "source_laplacian_var_native": stats([r.source_laplacian_var_native for r in rows]),
        "processed_laplacian_var_native": stats([r.processed_laplacian_var_native for r in rows]),
        "source_gradient_mean_native": stats([r.source_gradient_mean_native for r in rows]),
        "processed_gradient_mean_native": stats([r.processed_gradient_mean_native for r in rows]),
    }


def write_csv(path: Path, rows: list[CompareRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def draw_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_grid(
    path: Path,
    rows: list[CompareRow],
    image_size: int,
    sample_count: int,
    margin_ratio: float,
    min_margin: int,
) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    indices = np.rint(np.linspace(0, len(rows) - 1, min(sample_count, len(rows)))).astype(np.int64)
    panels: list[np.ndarray] = []
    for idx in indices:
        row = rows[int(idx)]
        source = cv2.imread(row.source_path, cv2.IMREAD_COLOR)
        processed = cv2.imread(row.processed_path, cv2.IMREAD_COLOR)
        if source is None or processed is None:
            continue
        mask = detect_yellow_landmarks_bgr(source)
        clean = remove_landmark_overlay(source, mask)
        cropped = crop_from_landmarks(clean, mask, margin_ratio, min_margin)
        if cropped is None:
            continue
        source_crop, _ = cropped
        source_192 = resize_square(source_crop, image_size)
        processed_192 = resize_square(processed, image_size)
        source_192 = draw_label(
            source_192,
            f"source f{row.frame} {row.source_crop_width}x{row.source_crop_height} G={row.source_gradient_mean_192:.1f}",
        )
        processed_192 = draw_label(
            processed_192,
            f"processed {row.processed_width}x{row.processed_height} G={row.processed_gradient_mean_192:.1f}",
        )
        panels.append(np.concatenate([source_192, processed_192], axis=1))
    if not panels:
        return
    cols = 2
    panel_h, panel_w = panels[0].shape[:2]
    rows_n = int(np.ceil(len(panels) / cols))
    grid = np.full((rows_n * panel_h, cols * panel_w, 3), 32, dtype=np.uint8)
    for i, panel in enumerate(panels):
        r, c = divmod(i, cols)
        y0, x0 = r * panel_h, c * panel_w
        grid[y0 : y0 + panel_h, x0 : x0 + panel_w] = panel
    cv2.imwrite(str(path), grid)


def write_markdown(
    path: Path,
    video_id: str,
    summary: dict[str, object],
    csv_path: Path,
    json_path: Path,
    grid_path: Path,
    source_frames: int,
    processed_frames: int,
) -> None:
    lines = [
        f"# Source Crop vs Processed ROI Sharpness: {video_id}",
        "",
        "## Scope",
        "",
        "- Clean original full-frame video/images were not found in the current local tree.",
        "- This diagnostic uses `image_landmarks/{video_id}/crop_f*_p*_mask.jpg` as a source-crop proxy.",
        "- The source proxy is a 311x311 face crop with landmark dots. Yellow mouth landmarks are detected only to define the crop box, then inpainted before sharpness metrics are computed.",
        "- Because this is not a clean full frame, treat the result as evidence about the preprocessing/ROI target bottleneck, not as a perfect full-frame crop test.",
        "",
        "## Coverage",
        "",
        f"- Source proxy frames found: `{source_frames}`",
        f"- Processed ROI frames found: `{processed_frames}`",
        f"- Matched frames compared: `{summary.get('frames_compared', 0)}`",
        "",
        "## Key Metrics",
        "",
    ]
    if summary:
        src_w = summary["source_crop_width"]
        src_h = summary["source_crop_height"]
        roi_w = summary["processed_width"]
        roi_h = summary["processed_height"]
        src_g = summary["source_gradient_mean_192"]
        roi_g = summary["processed_gradient_mean_192"]
        grad_ratio = summary["gradient_ratio_192_source_over_processed"]
        src_l = summary["source_laplacian_var_192"]
        roi_l = summary["processed_laplacian_var_192"]
        lap_ratio = summary["laplacian_ratio_192_source_over_processed"]
        lines += [
            f"- Source crop native size median: `{src_w['median']:.0f}x{src_h['median']:.0f}`",
            f"- Processed ROI native size median: `{roi_w['median']:.0f}x{roi_h['median']:.0f}`",
            f"- 192px gradient mean median: source `{src_g['median']:.2f}`, processed `{roi_g['median']:.2f}`, ratio `{grad_ratio['median']:.3f}x`",
            f"- 192px Laplacian variance median: source `{src_l['median']:.2f}`, processed `{roi_l['median']:.2f}`, ratio `{lap_ratio['median']:.3f}x`",
            "",
            "## Interpretation",
            "",
            "- If the source-proxy crop is visually sharper or has higher 192px sharpness metrics than processed ROI, the current processed ROI target pipeline is likely a blur bottleneck.",
            "- If processed ROI is similar or sharper, then the blur is more likely coming from the renderer/loss/model rather than target preprocessing alone.",
            "- The most important caveat is that the available source proxy is already a cropped/annotated image, so a clean full-frame re-test is still the gold standard.",
        ]
    else:
        lines.append("- No matched frames could be compared.")
    lines += [
        "",
        "## Artifacts",
        "",
        f"- CSV: `{csv_path}`",
        f"- JSON summary: `{json_path}`",
        f"- Visual grid: `{grid_path}`",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_frames = find_source_frames(args.source_root, args.video_id)
    processed_frames = find_processed_frames(args.processed_roi_root, args.video_id)
    common = sorted(set(source_frames) & set(processed_frames))
    if not common:
        raise RuntimeError(
            f"No matched frames for {args.video_id}: source={len(source_frames)}, processed={len(processed_frames)}"
        )

    debug_dir = args.out_dir / "debug_crops"
    debug_sample_frames = set(np.rint(np.linspace(0, len(common) - 1, min(args.sample_count, len(common)))).astype(np.int64))
    rows: list[CompareRow] = []
    for i, frame in enumerate(common):
        row = compare_frame(
            args.video_id,
            frame,
            source_frames[frame],
            processed_frames[frame],
            args.image_size,
            args.margin_ratio,
            args.min_margin,
            debug_dir if i in debug_sample_frames else None,
        )
        if row is not None:
            rows.append(row)
    if not rows:
        raise RuntimeError("All matched frames failed landmark crop detection.")

    csv_path = args.out_dir / f"{args.video_id}_source_crop_vs_processed_roi_sharpness.csv"
    json_path = args.out_dir / f"{args.video_id}_source_crop_vs_processed_roi_sharpness_summary.json"
    grid_path = args.out_dir / f"{args.video_id}_source_crop_vs_processed_roi_grid.jpg"
    md_path = args.out_dir / "README.md"

    write_csv(csv_path, rows)
    summary = summarize(rows)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_grid(grid_path, rows, args.image_size, args.sample_count, args.margin_ratio, args.min_margin)
    write_markdown(
        md_path,
        args.video_id,
        summary,
        csv_path,
        json_path,
        grid_path,
        source_frames=len(source_frames),
        processed_frames=len(processed_frames),
    )

    print(json.dumps(summary, indent=2))
    print(f"csv={csv_path}")
    print(f"json={json_path}")
    print(f"grid={grid_path}")
    print(f"report={md_path}")


if __name__ == "__main__":
    main()
