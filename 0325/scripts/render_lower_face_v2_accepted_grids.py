from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render 4x4 accepted lower-face V2 QA grids.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2"),
    )
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--columns", type=int, default=4)
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def identity_spread(rows: list[dict], count: int) -> list[dict]:
    by_identity: dict[str, list[dict]] = {}
    for row in rows:
        by_identity.setdefault(str(row["identity"]), []).append(row)
    identities = sorted(by_identity)
    if len(identities) < count:
        raise ValueError(f"Only {len(identities)} identities for {count} samples")
    positions = np.linspace(0, len(identities) - 1, count).round().astype(int)
    selected = []
    for position in positions:
        candidates = sorted(by_identity[identities[int(position)]], key=lambda row: row["clip_id"])
        selected.append(candidates[len(candidates) // 2])
    return selected


def representative_qa(row: dict) -> tuple[np.ndarray, str]:
    root = Path(row["root"])
    qa_paths = sorted(root.glob("qa_f*.jpg"))
    if not qa_paths:
        raise FileNotFoundError(f"No QA frames under {root}")
    path = qa_paths[len(qa_paths) // 2]
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape[1] < 1280:
        raise RuntimeError(f"Invalid four-panel QA image: {path}")
    return image, path.stem.removeprefix("qa_")


def make_cell(row: dict, cell_width: int = 640) -> np.ndarray:
    qa, frame = representative_qa(row)
    panel_width = qa.shape[1] // 4
    original = qa[:, :panel_width]
    overlay = qa[:, panel_width * 2 : panel_width * 3]
    comparison = np.concatenate([original, overlay], axis=1)
    comparison = cv2.resize(
        comparison,
        (cell_width, int(round(comparison.shape[0] * cell_width / comparison.shape[1]))),
        interpolation=cv2.INTER_AREA,
    )
    header = 38
    cell = cv2.copyMakeBorder(
        comparison,
        header,
        2,
        2,
        2,
        cv2.BORDER_CONSTANT,
        value=(18, 18, 18),
    )
    label = f"{row['clip_id']}  |  {frame}  |  original / edit-mask overlay"
    cv2.putText(
        cell,
        label,
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return cell


def render_domain(dataset_root: Path, domain: str, samples: int, columns: int) -> Path:
    rows = read_manifest(dataset_root / f"manifest_{domain}.jsonl")
    selected = identity_spread(rows, samples)
    cells = [make_cell(row) for row in selected]
    rows_of_cells = [
        np.concatenate(cells[index : index + columns], axis=1)
        for index in range(0, len(cells), columns)
    ]
    grid = np.concatenate(rows_of_cells, axis=0)
    output = dataset_root / f"qa_accepted_{domain}_4x4_grid.jpg"
    if not cv2.imwrite(str(output), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 96]):
        raise RuntimeError(f"Could not write {output}")
    print(
        json.dumps(
            {
                "domain": domain,
                "accepted_manifest_rows": len(rows),
                "sample_count": len(selected),
                "identities": [row["identity"] for row in selected],
                "shape": list(grid.shape),
                "output": str(output.resolve()),
            },
            indent=2,
        )
    )
    return output


def main() -> None:
    args = parse_args()
    if args.samples != 16 or args.columns != 4:
        raise ValueError("This audit artifact is intentionally fixed to a 4x4 layout")
    render_domain(args.dataset_root, "hdtf", args.samples, args.columns)
    render_domain(args.dataset_root, "voxceleb2", args.samples, args.columns)


if __name__ == "__main__":
    main()
