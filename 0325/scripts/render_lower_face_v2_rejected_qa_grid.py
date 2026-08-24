from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render rejected lower-face V2 QA samples.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\qa_rejected_voxceleb2_grid.jpg"),
    )
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--cell-width", type=int, default=960)
    return parser.parse_args()


def rejected_markers(root: Path) -> list[tuple[Path, dict]]:
    rows = []
    for marker in (root / "voxceleb2").rglob("_COMPLETE.json"):
        payload = json.loads(marker.read_text(encoding="utf-8"))
        if not payload.get("qa_pass", False):
            rows.append((marker.parent, payload))
    return sorted(rows, key=lambda value: value[1]["clip_id"])


def representative_qa(directory: Path) -> np.ndarray:
    paths = sorted(directory.glob("qa_f*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No QA frames under {directory}")
    image = cv2.imread(str(paths[len(paths) // 2]), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(paths[len(paths) // 2])
    return image


def make_cell(image: np.ndarray, payload: dict, width: int) -> np.ndarray:
    scale = width / image.shape[1]
    resized = cv2.resize(
        image,
        (width, max(1, int(round(image.shape[0] * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    label_height = 42
    cell = cv2.copyMakeBorder(
        resized,
        label_height,
        2,
        2,
        2,
        cv2.BORDER_CONSTANT,
        value=(18, 18, 18),
    )
    fraction = 100.0 * float(payload["edit_fraction_mean"])
    label = f"{payload['clip_id']}  |  edit area {fraction:.2f}%  |  rejected: below 5%"
    cv2.putText(
        cell,
        label,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return cell


def main() -> None:
    args = parse_args()
    rows = rejected_markers(args.dataset_root)
    if not rows:
        raise RuntimeError("No rejected VoxCeleb2 QA markers found")
    cells = [make_cell(representative_qa(path), payload, args.cell_width) for path, payload in rows]
    columns = max(1, int(args.columns))
    cell_height = max(cell.shape[0] for cell in cells)
    cell_width = max(cell.shape[1] for cell in cells)
    blank = np.full((cell_height, cell_width, 3), 18, dtype=np.uint8)
    padded = []
    for cell in cells:
        canvas = blank.copy()
        canvas[: cell.shape[0], : cell.shape[1]] = cell
        padded.append(canvas)
    while len(padded) % columns:
        padded.append(blank.copy())
    grid_rows = [np.concatenate(padded[index : index + columns], axis=1) for index in range(0, len(padded), columns)]
    grid = np.concatenate(grid_rows, axis=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.out), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 96]):
        raise RuntimeError(f"Could not write {args.out}")
    print(
        json.dumps(
            {
                "samples": len(rows),
                "columns": columns,
                "shape": list(grid.shape),
                "output": str(args.out.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
