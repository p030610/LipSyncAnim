from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import CachedTextureDatasetV4, project_geometry_to_crop  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit V4 image/mask/geometry frame-space bindings.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_coordinate_contract_r0")
    parser.add_argument("--samples-per-domain", type=int, default=4)
    return parser.parse_args()


def bgr(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(value.float().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + .5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 25), (12, 12, 12), -1)
    cv2.putText(result, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .43, (245,245,245), 1, cv2.LINE_AA)
    return result


def points_overlay(image: np.ndarray, direct: np.ndarray, replay: np.ndarray | None = None) -> np.ndarray:
    result = image.copy()
    for x, y in direct:
        cv2.circle(result, (int(round(x)), int(round(y))), 1, (70, 235, 70), -1, cv2.LINE_AA)
    if replay is not None:
        for x, y in replay:
            cv2.circle(result, (int(round(x)), int(round(y))), 1, (230, 70, 230), 1, cv2.LINE_AA)
    return result


def main() -> None:
    args = parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = CachedTextureDatasetV4(args.index, args.split, "val", args.cache, seed=420)
    metrics = defaultdict(lambda: defaultdict(list))
    panels = defaultdict(list)
    for index in range(len(dataset)):
        sample = dataset[index]
        domain = str(sample["domain"])
        frame = int(sample["frame_index"])
        binding_indices = [
            int(sample[name]) for name in (
                "context_frame_index", "mask_frame_index", "geometry_frame_index", "projection_frame_index"
            )
        ]
        if len(set(binding_indices)) != 1:
            raise RuntimeError(f"Unsafe binding survived validation: {binding_indices}")
        source_target = (sample["source_points_px"] - sample["target_points_px"]).norm(dim=-1)
        replay = project_geometry_to_crop(
            sample["target_geometry_xyz"][None], sample["projection19"][None],
            sample["face_to_crop_affine"][None],
        )[0]
        replay_error = (replay - sample["target_points_px"]).norm(dim=-1)
        clip_index, _, _ = dataset.records[index]
        legacy_frame = dataset._source_frame(clip_index, frame)
        points, _ = dataset._geometry_arrays(clip_index)
        legacy_error = torch.from_numpy(
            np.asarray(points[legacy_frame], dtype=np.float32).copy()
        ).sub(sample["target_points_px"]).norm(dim=-1)
        row = metrics[domain]
        row["safe_source_target_mean_px"].append(float(source_target.mean()))
        row["safe_source_target_max_px"].append(float(source_target.max()))
        row["native_reprojection_mean_px"].append(float(replay_error.mean()))
        row["native_reprojection_max_px"].append(float(replay_error.max()))
        row["legacy_frame_gap"].append(abs(legacy_frame - frame))
        row["legacy_source_target_mean_px"].append(float(legacy_error.mean()))
        row["legacy_source_target_p95_px"].append(float(torch.quantile(legacy_error, .95)))
        if len(panels[domain]) < args.samples_per_domain:
            original = bgr(sample["target_rgb"])
            edit = sample["edit_mask"][0].numpy()
            overlay = original.copy(); active = edit > .01
            overlay[active] = np.uint8(.45 * overlay[active] + .55 * np.asarray([35, 45, 235]))
            direct = sample["target_points_px"].numpy(); projected = replay.numpy()
            panels[domain].append(np.concatenate([
                label(points_overlay(original, direct), f"{domain} {sample['clip_id']} f{frame} native"),
                label(overlay, "same-frame edit mask"),
                label(bgr(sample["source_masked"]), "same-frame erased context"),
                label(points_overlay(original, direct, projected), f"direct green / replay magenta RMSE {float(replay_error.mean()):.4f}px"),
            ], axis=1))
    domains = {
        domain: {name: float(np.mean(values)) for name, values in rows.items()}
        for domain, rows in metrics.items()
    }
    gate = {
        "same_frame_exact": all(row["safe_source_target_max_px"] == 0.0 for row in domains.values()),
        "native_reprojection_below_0_5px": all(row["native_reprojection_mean_px"] < .5 for row in domains.values()),
        "legacy_mismatch_reproduced": all(row["legacy_source_target_mean_px"] > 5.0 for row in domains.values()),
    }
    summary = {
        "stage": "lower_face_coordinate_contract_r0_r1", "samples": len(dataset),
        "domains": domains, "gate": {**gate, "passed": all(gate.values())},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    rows = [panel for domain in sorted(panels) for panel in panels[domain]]
    cv2.imwrite(str(args.output_dir / "same_frame_contract_qa_4x4.jpg"), np.concatenate(rows), [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
