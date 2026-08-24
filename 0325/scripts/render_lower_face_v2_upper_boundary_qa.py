from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import Mixed50RendererDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare legacy and pose-curved lower-face masks.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upper-overlap-px", type=int, default=14)
    parser.add_argument(
        "--index",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json",
    )
    return parser.parse_args()


def bgr(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(value.float().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + 0.5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 26), (10, 10, 10), -1)
    cv2.putText(result, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def overlay(image: np.ndarray, mask: torch.Tensor, boundary: torch.Tensor) -> np.ndarray:
    result = image.astype(np.float32)
    support = mask.squeeze(0).numpy() > 0.5
    curve = boundary.squeeze(0).numpy() > 0.5
    tint = np.zeros_like(result)
    tint[..., 1] = 210
    result[support] = 0.63 * result[support] + 0.37 * tint[support]
    result[curve] = (20, 40, 255)
    return np.uint8(np.clip(result, 0, 255))


def main() -> None:
    args = parse_args()
    legacy = Mixed50RendererDataset(
        args.index, args.split, "val", 5, 326, "legacy_horizontal"
    )
    curved = Mixed50RendererDataset(
        args.index,
        args.split,
        "val",
        5,
        326,
        "pose_curved_v1",
        args.upper_overlap_px,
    )
    rows = []
    for domain in ("hdtf", "voxceleb2"):
        clips = [
            index
            for index, base_clip in enumerate(curved.local_clips)
            if curved.base.clips[base_clip].row["domain"] == domain
        ]
        for clip_index in clips[:2]:
            frame_count = int(curved.frame_counts[clip_index])
            for frame in (frame_count // 3, 2 * frame_count // 3):
                index = curved.global_index(clip_index, frame)
                old = legacy[index]
                new = curved[index]
                source = bgr(new["source_rgb"])
                old_overlay = overlay(source, old["edit_mask"], old["upper_boundary_mask"])
                new_overlay = overlay(source, new["edit_mask"], new["upper_boundary_mask"])
                mask = np.repeat(np.uint8(new["edit_mask"].numpy().transpose(1, 2, 0) * 255), 3, axis=2)
                boundary = np.repeat(
                    np.uint8(new["upper_boundary_mask"].numpy().transpose(1, 2, 0) * 255),
                    3,
                    axis=2,
                )
                overlap = overlay(
                    source,
                    new["upper_overlap_mask"],
                    new["upper_boundary_mask"],
                )
                alpha_target = np.repeat(
                    np.uint8(
                        new["upper_alpha_target_mask"].numpy().transpose(1, 2, 0) * 255
                    ),
                    3,
                    axis=2,
                )
                rows.append(np.concatenate([
                    label(source, f"{domain} source"),
                    label(old_overlay, "legacy horizontal"),
                    label(new_overlay, "pose-curved v1"),
                    label(mask, "curved edit support"),
                    label(boundary, "curved upper edge"),
                    label(overlap, f"upper overlap {args.upper_overlap_px}px"),
                    label(alpha_target, "distance alpha target"),
                ], axis=1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), np.concatenate(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    print(f"rows={len(rows)} output={args.output}")


if __name__ == "__main__":
    main()
