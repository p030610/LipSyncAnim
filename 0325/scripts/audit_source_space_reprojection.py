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

from lower_face_generator_v2 import (  # noqa: E402
    CachedTextureDatasetV4, FrameSpaceBinding, build_source_space_union_masks,
    reproject_driving_geometry_to_source, validate_frame_space_binding,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R2/R3 source-space reprojection and union-mask audit.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_source_space_r2_r3")
    parser.add_argument("--samples-per-domain", type=int, default=4)
    return parser.parse_args()


def bgr(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(value.float().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + .5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label(value: np.ndarray, text: str) -> np.ndarray:
    result = value.copy(); cv2.rectangle(result, (0,0), (result.shape[1],25), (12,12,12), -1)
    cv2.putText(result, text, (6,18), cv2.FONT_HERSHEY_SIMPLEX, .42, (245,245,245), 1, cv2.LINE_AA)
    return result


def draw_points(image: np.ndarray, points: np.ndarray, color: tuple[int,int,int]) -> np.ndarray:
    result = image.copy()
    for x, y in points:
        cv2.circle(result, (int(round(x)), int(round(y))), 1, color, -1, cv2.LINE_AA)
    return result


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int,int,int]) -> np.ndarray:
    result = image.copy(); active = mask > .01
    result[active] = np.uint8(.45 * result[active] + .55 * np.asarray(color))
    return result


def main() -> None:
    args = parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = CachedTextureDatasetV4(args.index, args.split, "val", args.cache, seed=420)
    rows = defaultdict(lambda: defaultdict(list)); panels = defaultdict(list)
    for index in range(len(dataset)):
        sample = dataset[index]
        domain = str(sample["domain"]); source_frame = int(sample["frame_index"])
        clip_index, _, _ = dataset.records[index]
        driver_frame = dataset._source_frame(clip_index, source_frame)
        points, _ = dataset._geometry_arrays(clip_index)
        placement = dataset._placement_metadata(clip_index)
        driven = reproject_driving_geometry_to_source(
            torch.from_numpy(np.asarray(placement["geometry_xyz"][driver_frame], np.float32).copy())[None],
            sample["projection19"][None], sample["face_to_crop_affine"][None],
        )[0]
        binding = FrameSpaceBinding(
            clip_id=str(sample["clip_id"]), crop_contract_id=str(sample["crop_contract_id"]),
            context_frame_index=source_frame, mask_frame_index=source_frame,
            geometry_frame_index=driver_frame, projection_frame_index=source_frame,
            mode="source_space_cross_drive",
        )
        validate_frame_space_binding(binding)
        masks = build_source_space_union_masks(
            sample["edit_mask"][0].numpy(), sample["nose_exclusion_mask"][0].numpy(),
            sample["source_points_px"].numpy(), driven.numpy(),
        )
        native = sample["source_points_px"]
        replay = reproject_driving_geometry_to_source(
            sample["source_geometry_xyz"][None], sample["projection19"][None],
            sample["face_to_crop_affine"][None],
        )[0]
        raw_driver = torch.from_numpy(np.asarray(points[driver_frame], np.float32).copy())
        metrics = rows[domain]
        metrics["native_replay_rmse_px"].append(float((replay - native).norm(dim=-1).mean()))
        metrics["raw_driver_vs_source_projected_mean_px"].append(float((raw_driver - driven).norm(dim=-1).mean()))
        metrics["frame_gap"].append(abs(driver_frame - source_frame))
        metrics["source_edit_fraction"].append(float(masks["source_native_edit"].mean()))
        metrics["union_edit_fraction"].append(float(masks["edit"].mean()))
        metrics["added_union_fraction"].append(float(np.maximum(masks["edit"] - masks["source_native_edit"], 0).mean()))
        clipped = np.rint(driven.numpy()).astype(np.int32)
        valid = (clipped[:,0]>=0)&(clipped[:,0]<masks["edit"].shape[1])&(clipped[:,1]>=0)&(clipped[:,1]<masks["edit"].shape[0])
        covered = np.zeros(len(clipped), dtype=bool)
        covered[valid] = masks["edit"][clipped[valid,1], clipped[valid,0]] > 0
        expected = np.asarray(masks["support_point_valid"], dtype=bool)
        metrics["driven_point_union_coverage"].append(
            float(covered[expected].mean()) if expected.any() else 1.0
        )
        if len(panels[domain]) < args.samples_per_domain:
            source = bgr(sample["source_rgb"])
            wrong = draw_points(source, raw_driver.numpy(), (20,40,245))
            projected = draw_points(source, driven.numpy(), (50,235,50))
            union = overlay_mask(source, masks["edit"], (30,50,235))
            union = draw_points(union, driven.numpy(), (50,235,50))
            erased = source.copy(); erased[masks["edit"] > 0] = 0
            panels[domain].append(np.concatenate([
                label(draw_points(source, native.numpy(), (60,220,60)), f"source f{source_frame} native"),
                label(wrong, f"WRONG driver f{driver_frame} raw ROI points"),
                label(projected, "driving geometry -> source projection"),
                label(union, "source-space native/driven union"),
                label(erased, "source-space erased context"),
            ], axis=1))
    domains = {domain:{name:float(np.mean(values)) for name,values in row.items()} for domain,row in rows.items()}
    gate = {
        "native_replay_below_0_5px": all(v["native_replay_rmse_px"] < .5 for v in domains.values()),
        "raw_driver_mismatch_detected": all(v["raw_driver_vs_source_projected_mean_px"] > 5 for v in domains.values()),
        "driven_geometry_covered": all(v["driven_point_union_coverage"] >= .95 for v in domains.values()),
        "union_not_smaller_than_native": all(v["union_edit_fraction"] >= v["source_edit_fraction"] for v in domains.values()),
    }
    summary = {"stage":"lower_face_source_space_r2_r3", "samples":len(dataset), "domains":domains, "gate":{**gate,"passed":all(gate.values())}}
    (args.output_dir/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    cv2.imwrite(str(args.output_dir/"source_space_reprojection_union_qa.jpg"), np.concatenate([p for d in sorted(panels) for p in panels[d]]), [cv2.IMWRITE_JPEG_QUALITY,96])
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
