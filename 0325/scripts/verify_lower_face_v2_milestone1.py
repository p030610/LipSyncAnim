from __future__ import annotations

import argparse
import hashlib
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

from lower_face_generator.geometry import FLESH_INDICES, JAW_INDICES, LIP_INDICES, LOWER_FACE_INDICES  # noqa: E402
from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceCompletionDatasetV2,
    LowerFaceRasterizerV2,
    LowerFaceSequenceIndexV2,
    project_geometry_to_crop,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Lower-Face Generator V2 Milestone 1.")
    parser.add_argument(
        "--index",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "0325" / "runs" / "lower_face_generator_v2_milestone1",
    )
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--samples-per-domain", type=int, default=4)
    parser.add_argument("--audit-frames-per-domain", type=int, default=64)
    return parser.parse_args()


def _rgb(tensor: torch.Tensor) -> np.ndarray:
    value = tensor.detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(value * 255.0 + 0.5), cv2.COLOR_RGB2BGR)


def _label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 25), (18, 18, 18), -1)
    cv2.putText(result, text, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def _geometry_panel(sample: dict) -> np.ndarray:
    result = _rgb(sample["target_rgb"])
    lookup = {landmark: index for index, landmark in enumerate(LOWER_FACE_INDICES)}
    points = sample["target_points_px"].numpy()
    for indices, color in ((FLESH_INDICES, (255, 110, 40)), (JAW_INDICES, (60, 220, 90)), (LIP_INDICES, (60, 60, 245))):
        for landmark in indices:
            x, y = np.rint(points[lookup[landmark]]).astype(int)
            cv2.circle(result, (x, y), 2, color, -1, cv2.LINE_AA)
    edit = sample["edit_mask"][0].numpy() > 0.5
    boundary = cv2.morphologyEx(np.uint8(edit), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    result[boundary] = (20, 230, 230)
    return result


def _reference_panel(sample: dict) -> np.ndarray:
    panel = np.full((256, 320, 3), 24, dtype=np.uint8)
    references = sample["references_rgb"]
    for index in range(len(references)):
        thumb = cv2.resize(_rgb(references[index]), (104, 83), interpolation=cv2.INTER_AREA)
        row, column = divmod(index, 3)
        x = column * 106 + 1
        y = row * 112 + 27
        panel[y : y + 83, x : x + 104] = thumb
        cv2.putText(panel, f"R{index + 1}", (x + 3, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def _global_dataset_index(dataset: LowerFaceCompletionDatasetV2, local_clip: int, frame: int) -> int:
    return (0 if local_clip == 0 else int(dataset.ends[local_clip - 1])) + frame


def _domain_clip_positions(dataset: LowerFaceCompletionDatasetV2, domain: str) -> list[int]:
    positions = []
    identities = set()
    for index, clip in enumerate(dataset.clips):
        if clip.row["domain"] == domain and clip.row["identity"] not in identities:
            positions.append(index)
            identities.add(clip.row["identity"])
    return positions


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = LowerFaceCompletionDatasetV2(args.index, split=args.split, metadata_cache_size=8)
    rasterizer = LowerFaceRasterizerV2((256, 320), sigma=2.5)
    report: dict[str, object] = {
        "stage": "lower_face_generator_v2_milestone1",
        "index": str(args.index.resolve()),
        "index_sha256": hashlib.sha256(args.index.read_bytes()).hexdigest(),
        "split": args.split,
        "domains": {},
    }

    for domain in ("hdtf", "voxceleb2"):
        positions = _domain_clip_positions(dataset, domain)
        if not positions:
            continue
        qa_positions = np.asarray(positions)[
            np.unique(np.linspace(0, len(positions) - 1, min(args.samples_per_domain, len(positions))).round().astype(int))
        ]
        rows = []
        for local_clip in qa_positions:
            clip = dataset.clips[int(local_clip)]
            frame = int(clip.row["frame_count"]) // 2
            sample = dataset[_global_dataset_index(dataset, int(local_clip), frame)]
            rows.append(
                np.concatenate(
                    [
                        _label(_rgb(sample["target_rgb"]), f"GT | {sample['clip_id']} f{frame}"),
                        _label(_rgb(sample["source_masked"]), "masked lower face"),
                        _label(_geometry_panel(sample), "edit boundary + geometry93"),
                        _label(_reference_panel(sample), "five identity references"),
                    ],
                    axis=1,
                )
            )
        sheet_path = args.output_dir / f"{domain}_milestone1_qa_sheet.jpg"
        cv2.imwrite(str(sheet_path), np.concatenate(rows, axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        audit_clip_positions = np.asarray(positions)[
            np.linspace(0, len(positions) - 1, min(args.audit_frames_per_domain, len(positions))).round().astype(int)
        ]
        replay_values = []
        exterior_failures = 0
        nose_overlap_max = 0.0
        reference_leaks = 0
        raster_shapes = set()
        for local_clip in audit_clip_positions:
            clip = dataset.clips[int(local_clip)]
            frame = int(clip.row["frame_count"]) // 2
            sample = dataset[_global_dataset_index(dataset, int(local_clip), frame)]
            replay = project_geometry_to_crop(
                sample["target_geometry_xyz"][None],
                sample["projection19"][None],
                sample["face_to_crop_affine"][None],
            )[0]
            replay_values.append(float(torch.sqrt(torch.mean((replay - sample["target_points_px"]) ** 2))))
            outside = (sample["edit_mask"] == 0).expand_as(sample["target_rgb"])
            exterior_failures += int(not torch.equal(sample["source_masked"][outside], sample["target_rgb"][outside]))
            nose_overlap_max = max(
                nose_overlap_max,
                float((sample["nose_exclusion_mask"] * sample["edit_mask"]).max()),
            )
            exclusion = int(dataset.index.arrays["temporal_exclusion"].item())
            same_clip = sample["reference_clip_indices"] == clip.global_index
            near_target = (sample["reference_frame_indices"] - frame).abs() <= exclusion
            reference_leaks += int(torch.sum(same_clip & near_target))
            raster = rasterizer(
                sample["source_points_px"][None], sample["target_points_px"][None], sample["edit_mask"][None]
            )
            raster_shapes.add(tuple(raster["condition"].shape))
        report["domains"][domain] = {
            "audited_frames": len(replay_values),
            "reprojection_rmse_mean_px": float(np.mean(replay_values)),
            "reprojection_rmse_max_px": float(np.max(replay_values)),
            "exterior_exact_failures": exterior_failures,
            "nose_overlap_max": nose_overlap_max,
            "reference_temporal_leaks": reference_leaks,
            "raster_shapes": [list(value) for value in sorted(raster_shapes)],
            "qa_sheet": str(sheet_path.resolve()),
        }

    sequences = LowerFaceSequenceIndexV2(args.index, split=args.split)
    report["sequence_index"] = {
        "count": len(sequences),
        "first": sequences[0],
        "last": sequences[-1],
    }
    report["gate"] = {
        "reprojection_below_0_5px": all(
            value["reprojection_rmse_max_px"] < 0.5 for value in report["domains"].values()
        ),
        "exact_exterior": all(value["exterior_exact_failures"] == 0 for value in report["domains"].values()),
        "zero_nose_overlap": all(value["nose_overlap_max"] == 0 for value in report["domains"].values()),
        "zero_reference_leakage": all(
            value["reference_temporal_leaks"] == 0 for value in report["domains"].values()
        ),
    }
    report["passed"] = all(report["gate"].values())
    report_path = args.output_dir / "milestone1_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
