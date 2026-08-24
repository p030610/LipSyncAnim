from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pose_aware_roi_generator.geometry import (  # noqa: E402
    adapt_canonical_points_to_view,
    canonical_points_to_roi_pixels,
    geometry81_to_points_teeth,
    points_to_pixels,
)
from pose_aware_roi_generator.rasterizer import (  # noqa: E402
    INNER_LIP_ORDER,
    OUTER_LIP_ORDER,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate canonical geometry + mouth_alignment5 reconstruction."
    )
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\LipSyncAnim_HDTF"))
    parser.add_argument("--clip-id", default="Radio15_0")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "0325" / "runs" / "hdtf_alignment_qa",
    )
    parser.add_argument("--geometry-scale", type=float, default=0.6667)
    parser.add_argument("--sheet-frames", type=int, default=8)
    parser.add_argument("--max-rmse", type=float, default=0.5)
    return parser.parse_args()


def find_single(root: Path, pattern: str) -> Path:
    matches = sorted(root.rglob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one match for {pattern!r} under {root}, got {len(matches)}"
        )
    return matches[0]


def load_frame_arrays(directory: Path, clip_id: str) -> np.ndarray:
    paths = sorted(directory.glob(f"{clip_id}_f*_mask.npy"))
    if not paths:
        raise FileNotFoundError(f"No frame arrays in {directory}")
    return np.stack([np.load(path).astype(np.float32).reshape(-1) for path in paths])


def draw_landmarks(
    image: np.ndarray,
    points: np.ndarray | None,
    title: str,
    color: tuple[int, int, int],
    detail: str = "",
    cell_size: int = 384,
) -> np.ndarray:
    header = 58
    canvas = np.full((cell_size + header, cell_size, 3), 20, dtype=np.uint8)
    resized = cv2.resize(image, (cell_size, cell_size), interpolation=cv2.INTER_CUBIC)
    canvas[header:] = resized
    cv2.putText(
        canvas,
        title,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    if detail:
        cv2.putText(
            canvas,
            detail,
            (12, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (195, 205, 215),
            1,
            cv2.LINE_AA,
        )
    if points is None:
        return canvas

    scale = float(cell_size) / float(image.shape[1])
    scaled = np.rint(points * scale).astype(np.int32)
    for order in (OUTER_LIP_ORDER, INNER_LIP_ORDER):
        contour = scaled[np.asarray(order, dtype=np.int32)]
        cv2.polylines(canvas[header:], [contour], True, color, 2, cv2.LINE_AA)
    for x, y in scaled:
        cv2.circle(canvas[header:], (int(x), int(y)), 2, color, -1, cv2.LINE_AA)
    return canvas


def select_sheet_frames(
    frame_count: int,
    heuristic_rmse: np.ndarray,
    sheet_frames: int,
) -> list[int]:
    count = max(1, min(int(sheet_frames), frame_count))
    selected = set(
        np.linspace(0, frame_count - 1, count, dtype=np.int64).tolist()
    )
    selected.add(int(np.argmax(heuristic_rmse)))
    ranked = np.argsort(heuristic_rmse)[::-1]
    for frame_idx in ranked:
        if len(selected) >= count:
            break
        selected.add(int(frame_idx))
    if len(selected) > count:
        worst = int(np.argmax(heuristic_rmse))
        keep = [worst]
        keep.extend(idx for idx in sorted(selected) if idx != worst)
        selected = set(keep[:count])
    return sorted(selected)


def main() -> None:
    args = parse_args()
    processed = args.data_root / "processed"
    geometry_dir = processed / "frontalized_facial81_with_only_trainsets" / args.clip_id
    pose_dir = processed / "pose" / args.clip_id
    metadata_dir = find_single(
        processed / "roi_metadata",
        f"{args.clip_id}/mouth_alignment5.npy",
    ).parent
    roi_dir = find_single(
        processed / "Image",
        f"{args.clip_id}_f000000.jpg",
    ).parent

    geometry = load_frame_arrays(geometry_dir, args.clip_id)
    pose = load_frame_arrays(pose_dir, args.clip_id)[:, :6]
    direct = np.load(metadata_dir / "lip_landmarks_roi.npy").astype(np.float32)
    alignment5 = np.load(metadata_dir / "mouth_alignment5.npy").astype(np.float32)
    frame_count = min(len(geometry), len(pose), len(direct), len(alignment5))
    geometry = geometry[:frame_count]
    pose = pose[:frame_count]
    direct = direct[:frame_count]
    alignment5 = alignment5[:frame_count]

    geometry_t = torch.from_numpy(geometry)
    pose_t = torch.from_numpy(pose)
    alignment_t = torch.from_numpy(alignment5)
    canonical, _ = geometry81_to_points_teeth(geometry_t)
    heuristic = points_to_pixels(
        adapt_canonical_points_to_view(canonical, pose_t),
        image_size=192,
        geometry_scale=args.geometry_scale,
    )
    exact = canonical_points_to_roi_pixels(canonical, alignment_t)
    heuristic_np = heuristic.numpy()
    exact_np = exact.numpy()
    heuristic_rmse = np.sqrt(
        np.mean((heuristic_np - direct) ** 2, axis=(1, 2))
    )
    exact_rmse = np.sqrt(np.mean((exact_np - direct) ** 2, axis=(1, 2)))

    teeth = geometry[:, 80]
    all_zero = bool(np.all(teeth <= 1e-6))
    all_one = bool(np.all(teeth >= 1.0 - 1e-6))
    report = {
        "clip_id": args.clip_id,
        "frame_count": frame_count,
        "exact_rmse_mean_px": float(exact_rmse.mean()),
        "exact_rmse_p95_px": float(np.percentile(exact_rmse, 95)),
        "exact_rmse_max_px": float(exact_rmse.max()),
        "heuristic_rmse_mean_px": float(heuristic_rmse.mean()),
        "heuristic_rmse_p95_px": float(np.percentile(heuristic_rmse, 95)),
        "heuristic_rmse_max_px": float(heuristic_rmse.max()),
        "heuristic_worst_frame": int(np.argmax(heuristic_rmse)),
        "teeth_min": float(teeth.min()),
        "teeth_max": float(teeth.max()),
        "teeth_mean": float(teeth.mean()),
        "teeth_all_zero": all_zero,
        "teeth_all_one": all_one,
        "rmse_threshold_px": float(args.max_rmse),
        "alignment_pass": bool(exact_rmse.max() < args.max_rmse),
        "teeth_distribution_pass": not (all_zero or all_one),
    }
    report["pilot_pass"] = bool(
        report["alignment_pass"] and report["teeth_distribution_pass"]
    )

    output_dir = args.out_dir / args.clip_id
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = select_sheet_frames(
        frame_count,
        heuristic_rmse,
        args.sheet_frames,
    )
    rows: list[np.ndarray] = []
    for frame_idx in selected:
        roi_path = roi_dir / f"{args.clip_id}_f{frame_idx:06d}.jpg"
        image = cv2.imread(str(roi_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read ROI: {roi_path}")
        frame_label = f"frame {frame_idx:06d}"
        panels = [
            draw_landmarks(
                image,
                None,
                "Original ROI",
                (255, 255, 255),
                frame_label,
            ),
            draw_landmarks(
                image,
                direct[frame_idx],
                "Direct MediaPipe ROI landmark",
                (80, 240, 80),
                frame_label,
            ),
            draw_landmarks(
                image,
                heuristic_np[frame_idx],
                "Current heuristic projection",
                (40, 180, 255),
                f"{frame_label}  RMSE {heuristic_rmse[frame_idx]:.3f}px",
            ),
            draw_landmarks(
                image,
                exact_np[frame_idx],
                "Exact alignment5 reconstruction",
                (255, 180, 40),
                f"{frame_label}  RMSE {exact_rmse[frame_idx]:.6f}px",
            ),
        ]
        rows.append(np.concatenate(panels, axis=1))
    sheet = np.concatenate(rows, axis=0)
    sheet_path = output_dir / f"{args.clip_id}_alignment5_qa_sheet.png"
    cv2.imwrite(str(sheet_path), sheet)
    report["sheet_frames"] = selected
    report["sheet_path"] = str(sheet_path)
    report_path = output_dir / f"{args.clip_id}_alignment5_qa.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["pilot_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
