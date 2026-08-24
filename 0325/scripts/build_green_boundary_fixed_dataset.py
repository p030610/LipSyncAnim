from __future__ import annotations

import argparse
import csv
import heapq
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class RepairResult:
    relative_path: str
    status: str
    detected_pixels: int
    repaired_pixels: int
    image_pixels: int
    touched_sides: str
    error: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy a face-crop dataset while repairing only boundary-connected chroma-green bbox pixels."
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--border-width", type=int, default=6)
    parser.add_argument("--green-min", type=int, default=180)
    parser.add_argument("--green-margin", type=int, default=90)
    parser.add_argument("--other-max", type=int, default=96)
    parser.add_argument("--halo-dilate", type=int, default=1)
    parser.add_argument(
        "--side-strip-width",
        type=int,
        default=0,
        help=(
            "When positive, replace this many outer pixels on every side whose "
            "edge contains enough detected green bbox pixels. This also removes "
            "JPEG-discoloured halo pixels that no longer pass the green threshold."
        ),
    )
    parser.add_argument(
        "--side-min-coverage",
        type=float,
        default=0.25,
        help="Minimum detected fraction on an exact image edge before repairing its full strip.",
    )
    parser.add_argument(
        "--max-repair-fraction",
        type=float,
        default=0.15,
        help="Skip an image when the proposed repair exceeds this fraction of all pixels.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preview-count", type=int, default=12)
    parser.add_argument(
        "--resume-audit",
        type=Path,
        default=None,
        help="Process only rows with --resume-status and merge the updated rows into this existing audit.",
    )
    parser.add_argument("--resume-status", default="skipped_large_mask")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def border_band(shape: tuple[int, int], width: int) -> np.ndarray:
    height, image_width = shape
    width = max(1, min(int(width), max(1, min(height, image_width) // 3)))
    band = np.zeros((height, image_width), dtype=np.uint8)
    band[:width, :] = 1
    band[-width:, :] = 1
    band[:, :width] = 1
    band[:, -width:] = 1
    return band


def detect_boundary_green(
    image: np.ndarray,
    width: int,
    green_min: int,
    green_margin: int,
    other_max: int,
) -> tuple[np.ndarray, np.ndarray]:
    blue, green, red = cv2.split(image.astype(np.int16))
    strong_green = np.uint8(
        (green >= int(green_min))
        & (green - red >= int(green_margin))
        & (green - blue >= int(green_margin))
        & (red <= int(other_max))
        & (blue <= int(other_max))
    )
    band = border_band(image.shape[:2], width)
    candidates = strong_green * band
    count, labels, _, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
    selected = np.zeros_like(candidates)
    edge_labels = np.unique(
        np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    )
    for label in edge_labels:
        if label != 0 and label < count:
            selected[labels == label] = 1
    return selected, band


def touched_sides(mask: np.ndarray) -> str:
    sides = []
    if np.any(mask[0]):
        sides.append("top")
    if np.any(mask[-1]):
        sides.append("bottom")
    if np.any(mask[:, 0]):
        sides.append("left")
    if np.any(mask[:, -1]):
        sides.append("right")
    return "+".join(sides)


def expand_detected_side_strips(
    repair_mask: np.ndarray,
    detected: np.ndarray,
    strip_width: int,
    minimum_coverage: float,
) -> np.ndarray:
    if strip_width <= 0:
        return repair_mask

    height, width = repair_mask.shape
    strip_width = max(1, min(int(strip_width), min(height, width) // 3))
    minimum_coverage = float(np.clip(minimum_coverage, 0.0, 1.0))
    output = repair_mask.copy()
    if np.count_nonzero(detected[0]) / max(1, width) >= minimum_coverage:
        output[:strip_width, :] = 1
    if np.count_nonzero(detected[-1]) / max(1, width) >= minimum_coverage:
        output[-strip_width:, :] = 1
    if np.count_nonzero(detected[:, 0]) / max(1, height) >= minimum_coverage:
        output[:, :strip_width] = 1
    if np.count_nonzero(detected[:, -1]) / max(1, height) >= minimum_coverage:
        output[:, -strip_width:] = 1
    return output


def inward_sample(image: np.ndarray, repair_mask: np.ndarray, border_width: int) -> np.ndarray:
    output = image.copy()
    height, width = repair_mask.shape
    max_steps = max(8, int(border_width) * 3)
    ys, xs = np.nonzero(repair_mask)
    if len(ys) == 0:
        return output

    top = ys
    bottom = height - 1 - ys
    left = xs
    right = width - 1 - xs
    minimum = np.minimum.reduce((top, bottom, left, right))
    dy = (top == minimum).astype(np.int32) - (bottom == minimum).astype(np.int32)
    dx = (left == minimum).astype(np.int32) - (right == minimum).astype(np.int32)

    # At the intersection of two repaired side strips, moving along only the
    # nearest side can stay trapped in the perpendicular strip. Move diagonally
    # inward for the complete corner area instead.
    corner_extent = max(1, int(border_width))
    near_top = top < corner_extent
    near_bottom = bottom < corner_extent
    near_left = left < corner_extent
    near_right = right < corner_extent
    corner = (near_top | near_bottom) & (near_left | near_right)
    dy[corner] = near_top[corner].astype(np.int32) - near_bottom[corner].astype(np.int32)
    dx[corner] = near_left[corner].astype(np.int32) - near_right[corner].astype(np.int32)
    resolved = np.zeros(len(ys), dtype=bool)
    for step in range(1, max_steps + 1):
        yy = np.clip(ys + dy * step, 0, height - 1)
        xx = np.clip(xs + dx * step, 0, width - 1)
        newly_resolved = (~resolved) & (repair_mask[yy, xx] == 0)
        if not np.any(newly_resolved):
            continue
        sample_y = np.clip(yy + dy * 2, 0, height - 1)
        sample_x = np.clip(xx + dx * 2, 0, width - 1)
        output[ys[newly_resolved], xs[newly_resolved]] = image[
            sample_y[newly_resolved], sample_x[newly_resolved]
        ]
        resolved |= newly_resolved
        if np.all(resolved):
            break

    # JPEG interpolation can recreate a few green samples at the four exact
    # corners even after the line is repaired. Only when the detected bbox
    # reaches a corner, anchor its 3x3 block to a clean diagonal interior pixel.
    corner_size = min(max(3, int(border_width)), height, width)
    offset_y = min(height - 1, int(border_width) + 2)
    offset_x = min(width - 1, int(border_width) + 2)
    corners = (
        (slice(0, corner_size), slice(0, corner_size), offset_y, offset_x),
        (slice(0, corner_size), slice(width - corner_size, width), offset_y, width - 1 - offset_x),
        (slice(height - corner_size, height), slice(0, corner_size), height - 1 - offset_y, offset_x),
        (
            slice(height - corner_size, height),
            slice(width - corner_size, width),
            height - 1 - offset_y,
            width - 1 - offset_x,
        ),
    )
    for y_slice, x_slice, sample_y, sample_x in corners:
        if np.any(repair_mask[y_slice, x_slice]):
            output[y_slice, x_slice] = image[sample_y, sample_x]
    return output


def make_preview(before: np.ndarray, detected: np.ndarray, repaired: np.ndarray) -> np.ndarray:
    overlay = before.copy()
    selected = detected > 0
    overlay[selected] = (
        overlay[selected].astype(np.float32) * 0.25
        + np.asarray((0, 0, 255), dtype=np.float32) * 0.75
    ).astype(np.uint8)
    return np.hstack((before, overlay, repaired))


def write_image(path: Path, image: np.ndarray, jpeg_quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        # 4:4:4 avoids recreating green chroma halos around the repaired edge.
        ok = cv2.imwrite(
            str(path),
            image,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                int(jpeg_quality),
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
            ],
        )
    else:
        ok = cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f"Failed to write image: {path}")


def process_file(
    source: Path,
    input_root: Path,
    output_root: Path,
    args: argparse.Namespace,
) -> tuple[RepairResult, np.ndarray | None]:
    relative = source.relative_to(input_root)
    destination = output_root / relative
    relative_text = relative.as_posix()
    try:
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            return RepairResult(relative_text, "copied_non_image", 0, 0, 0, ""), None

        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            return RepairResult(relative_text, "copied_unreadable", 0, 0, 0, ""), None

        detected, band = detect_boundary_green(
            image,
            args.border_width,
            args.green_min,
            args.green_margin,
            args.other_max,
        )
        detected_pixels = int(detected.sum())
        if detected_pixels == 0:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            return RepairResult(relative_text, "copied_clean", 0, 0, image.shape[0] * image.shape[1], ""), None

        repair_mask = detected.copy()
        if args.halo_dilate > 0:
            radius = int(args.halo_dilate)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
            repair_mask = cv2.dilate(repair_mask, kernel) * band
        repair_mask = expand_detected_side_strips(
            repair_mask,
            detected,
            args.side_strip_width,
            args.side_min_coverage,
        )
        repaired_pixels = int(repair_mask.sum())
        image_pixels = int(image.shape[0] * image.shape[1])
        if repaired_pixels / max(1, image_pixels) > float(args.max_repair_fraction):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            return RepairResult(
                relative_text,
                "skipped_large_mask",
                detected_pixels,
                repaired_pixels,
                image_pixels,
                touched_sides(detected),
            ), make_preview(image, detected, image)

        repaired = inward_sample(image, repair_mask, args.border_width)
        write_image(destination, repaired, args.jpeg_quality)
        shutil.copystat(source, destination)
        result = RepairResult(
            relative_text,
            "repaired",
            detected_pixels,
            repaired_pixels,
            image_pixels,
            touched_sides(detected),
        )
        return result, make_preview(image, repair_mask, repaired)
    except Exception as exc:
        return RepairResult(relative_text, "error", 0, 0, 0, "", repr(exc)), None


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(input_root)
    if output_root == input_root or input_root in output_root.parents:
        raise ValueError("Output root must be separate from and outside the input root")
    if output_root.exists() and any(output_root.iterdir()) and not args.overwrite and args.resume_audit is None:
        raise FileExistsError(f"Output root is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    all_files = sorted(path for path in input_root.rglob("*") if path.is_file())
    prior_results: dict[str, RepairResult] = {}
    if args.resume_audit is not None:
        audit_source = args.resume_audit.resolve()
        with audit_source.open("r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                result = RepairResult(
                    relative_path=row["relative_path"],
                    status=row["status"],
                    detected_pixels=int(row["detected_pixels"]),
                    repaired_pixels=int(row["repaired_pixels"]),
                    image_pixels=int(row["image_pixels"]),
                    touched_sides=row["touched_sides"],
                    error=row.get("error", ""),
                )
                prior_results[result.relative_path] = result
        files = [
            path
            for path in all_files
            if prior_results.get(path.relative_to(input_root).as_posix(), RepairResult("", "", 0, 0, 0, "")).status
            == args.resume_status
        ]
    else:
        files = all_files
    preview_heap: list[tuple[int, str, np.ndarray]] = []
    results: list[RepairResult] = []

    def worker(path: Path) -> tuple[RepairResult, np.ndarray | None]:
        return process_file(path, input_root, output_root, args)

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        for result, preview in tqdm(executor.map(worker, files), total=len(files), desc="Green boundary repair"):
            results.append(result)
            if preview is not None and args.preview_count > 0:
                item = (result.repaired_pixels, result.relative_path, preview)
                if len(preview_heap) < args.preview_count:
                    heapq.heappush(preview_heap, item)
                elif item[0] > preview_heap[0][0]:
                    heapq.heapreplace(preview_heap, item)

    merged_results = dict(prior_results)
    merged_results.update({result.relative_path: result for result in results})
    final_results = [merged_results[key] for key in sorted(merged_results)]
    audit_path = output_root / "green_boundary_repair_audit.csv"
    with audit_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RepairResult.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(result.__dict__ for result in final_results)

    previews = sorted(preview_heap, key=lambda item: (-item[0], item[1]))
    preview_paths = []
    preview_dir = output_root / "_green_boundary_repair_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for index, (_, relative_path, preview) in enumerate(previews):
        path = preview_dir / f"{index:02d}_{Path(relative_path).parent.name}_{Path(relative_path).stem}.jpg"
        cv2.imwrite(str(path), preview, [cv2.IMWRITE_JPEG_QUALITY, 95])
        preview_paths.append(str(path.relative_to(output_root).as_posix()))

    status_counts: dict[str, int] = {}
    for result in final_results:
        status_counts[result.status] = status_counts.get(result.status, 0) + 1
    summary = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "files": len(all_files),
        "files_processed_this_run": len(files),
        "parameters": {
            "border_width": args.border_width,
            "green_min": args.green_min,
            "green_margin": args.green_margin,
            "other_max": args.other_max,
            "halo_dilate": args.halo_dilate,
            "max_repair_fraction": args.max_repair_fraction,
            "jpeg_quality": args.jpeg_quality,
        },
        "status_counts": status_counts,
        "detected_pixels": int(sum(result.detected_pixels for result in final_results)),
        "repaired_pixels": int(sum(result.repaired_pixels for result in final_results if result.status == "repaired")),
        "audit_csv": str(audit_path),
        "previews": preview_paths,
    }
    summary_path = output_root / "green_boundary_repair_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if status_counts.get("error", 0):
        raise RuntimeError(f"Repair completed with {status_counts['error']} errors; inspect {audit_path}")


if __name__ == "__main__":
    main()
