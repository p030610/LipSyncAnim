from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


PAT_ROI = re.compile(r"^(?P<video_id>P\d+_\d+)_f(?P<frame>\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)


@dataclass
class SharpnessRow:
    video_id: str
    frame: int
    path: str
    width: int
    height: int
    laplacian_var: float
    gradient_mean: float
    tenengrad_mean: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose sharpness and native resolution of processed ROI frames."
    )
    parser.add_argument("--video-id", type=str, required=True)
    parser.add_argument(
        "--roi-root",
        type=Path,
        default=Path("/home/ubuntu/data/lipsync/processed/Image"),
        help="Root containing P*_roi folders.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=12)
    parser.add_argument("--grid-cell", type=int, default=192)
    return parser.parse_args()


def find_roi_files(roi_root: Path, video_id: str) -> list[tuple[int, Path]]:
    subject = video_id.split("_")[0]
    roi_dir = roi_root / f"{subject}_roi"
    files: list[tuple[int, Path]] = []
    for path in sorted(roi_dir.glob(f"{video_id}_f*.jpg")) + sorted(roi_dir.glob(f"{video_id}_f*.png")):
        match = PAT_ROI.match(path.name)
        if match is None:
            continue
        files.append((int(match.group("frame")), path))
    return sorted(files, key=lambda item: item[0])


def compute_metrics(path: Path, video_id: str, frame: int) -> SharpnessRow | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    h, w = gray.shape
    return SharpnessRow(
        video_id=video_id,
        frame=frame,
        path=str(path),
        width=int(w),
        height=int(h),
        laplacian_var=float(lap.var()),
        gradient_mean=float(grad_mag.mean()),
        tenengrad_mean=float((gx * gx + gy * gy).mean()),
    )


def summarize(rows: list[SharpnessRow]) -> dict[str, object]:
    if not rows:
        return {}
    widths = np.array([r.width for r in rows], dtype=np.float32)
    heights = np.array([r.height for r in rows], dtype=np.float32)
    laps = np.array([r.laplacian_var for r in rows], dtype=np.float32)
    grads = np.array([r.gradient_mean for r in rows], dtype=np.float32)
    ten = np.array([r.tenengrad_mean for r in rows], dtype=np.float32)

    def stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "min": float(arr.min()),
            "p25": float(np.percentile(arr, 25)),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)),
            "max": float(arr.max()),
        }

    below_192 = np.logical_or(widths < 192, heights < 192)
    return {
        "frames": len(rows),
        "width": stats(widths),
        "height": stats(heights),
        "laplacian_var": stats(laps),
        "gradient_mean": stats(grads),
        "tenengrad_mean": stats(ten),
        "frames_below_192_any_axis": int(below_192.sum()),
        "frames_below_192_any_axis_ratio": float(below_192.mean()),
    }


def write_csv(path: Path, rows: list[SharpnessRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def make_grid(path: Path, rows: list[SharpnessRow], sample_count: int, grid_cell: int) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    indices = np.rint(np.linspace(0, len(rows) - 1, min(sample_count, len(rows)))).astype(np.int64)
    thumbs: list[np.ndarray] = []
    for idx in indices:
        row = rows[int(idx)]
        img = cv2.imread(row.path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        resized = cv2.resize(img, (grid_cell, grid_cell), interpolation=cv2.INTER_CUBIC)
        label = f"f{row.frame} {row.width}x{row.height} L={row.laplacian_var:.0f} G={row.gradient_mean:.1f}"
        cv2.rectangle(resized, (0, 0), (grid_cell, 28), (0, 0, 0), -1)
        cv2.putText(resized, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
        thumbs.append(resized)
    if not thumbs:
        return
    cols = 4
    rows_n = int(np.ceil(len(thumbs) / cols))
    grid = np.full((rows_n * grid_cell, cols * grid_cell, 3), 32, dtype=np.uint8)
    for i, thumb in enumerate(thumbs):
        r, c = divmod(i, cols)
        y0, x0 = r * grid_cell, c * grid_cell
        grid[y0 : y0 + grid_cell, x0 : x0 + grid_cell] = thumb
    cv2.imwrite(str(path), grid)


def write_markdown(path: Path, video_id: str, summary: dict[str, object], csv_path: Path, grid_path: Path) -> None:
    lines = [
        f"# ROI Sharpness Diagnostic: {video_id}",
        "",
        "## Scope",
        "",
        "- Current server does not contain full-frame source images/videos for this video.",
        "- This report therefore measures the native processed ROI target frames only.",
        "- If full frames are restored later, compare direct full-frame mouth crops against these ROI frames using the same metrics.",
        "",
        "## Key Result",
        "",
    ]
    if summary:
        frames = int(summary["frames"])
        width = summary["width"]
        height = summary["height"]
        lap = summary["laplacian_var"]
        grad = summary["gradient_mean"]
        ratio = float(summary["frames_below_192_any_axis_ratio"])
        lines += [
            f"- Frames measured: `{frames}`",
            f"- Native ROI width: min `{width['min']:.0f}`, median `{width['median']:.0f}`, max `{width['max']:.0f}`",
            f"- Native ROI height: min `{height['min']:.0f}`, median `{height['median']:.0f}`, max `{height['max']:.0f}`",
            f"- Frames below 192px on at least one axis: `{ratio * 100:.1f}%`",
            f"- Laplacian variance median: `{lap['median']:.2f}`",
            f"- Gradient mean median: `{grad['median']:.2f}`",
            "",
            "Interpretation: if the ROI generator trains at 192x192, most targets are being upsampled from smaller native crops. That alone can make the GT target look soft and can limit generated sharpness.",
        ]
    else:
        lines.append("- No ROI frames found.")
    lines += [
        "",
        "## Artifacts",
        "",
        f"- CSV: `{csv_path}`",
        f"- Sample grid: `{grid_path}`",
        "",
        "## Next Step",
        "",
        "To complete the intended full-frame-vs-processed-ROI comparison, restore original full frame images or source videos for the same `video_id`. Then crop the mouth ROI directly from the original frame at the landmark/bounding-box stage and run Laplacian variance / gradient mean on both image sets.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    roi_files = find_roi_files(args.roi_root, args.video_id)
    rows = [
        row
        for frame, path in roi_files
        if (row := compute_metrics(path, args.video_id, frame)) is not None
    ]
    if not rows:
        raise RuntimeError(f"No ROI frames found for {args.video_id} under {args.roi_root}")

    csv_path = args.out_dir / f"{args.video_id}_roi_sharpness.csv"
    summary_path = args.out_dir / f"{args.video_id}_roi_sharpness_summary.json"
    grid_path = args.out_dir / f"{args.video_id}_roi_sharpness_grid.jpg"
    md_path = args.out_dir / "README.md"

    write_csv(csv_path, rows)
    summary = summarize(rows)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_grid(grid_path, rows, args.sample_count, args.grid_cell)
    write_markdown(md_path, args.video_id, summary, csv_path, grid_path)

    print(json.dumps(summary, indent=2))
    print(f"csv={csv_path}")
    print(f"grid={grid_path}")
    print(f"report={md_path}")


if __name__ == "__main__":
    main()
