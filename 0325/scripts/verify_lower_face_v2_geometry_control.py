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

from lower_face_generator.geometry import LIP_INDICES, LOWER_FACE_INDICES  # noqa: E402
from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceCompletionDatasetV2,
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
    project_geometry_to_crop,
)


MODEL_KEYS = (
    "source_rgb", "source_masked", "references_rgb", "source_points_px", "target_points_px",
    "source_geometry_xyz", "target_geometry_xyz", "reference_geometry_xyz", "geometry81",
    "reference_geometry81", "projection19", "pose6", "edit_mask", "inpaint_core_mask",
    "motion_mask", "ring_mask", "nose_exclusion_mask",
)


def _bgr(value: torch.Tensor) -> np.ndarray:
    image = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(image * 255 + 0.5), cv2.COLOR_RGB2BGR)


def _label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 25), (15, 15, 15), -1)
    cv2.putText(result, text, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Counterfactual GT-geometry control audit for Lower-Face V2.")
    parser.add_argument(
        "--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz")
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=PROJECT_ROOT / "0325" / "runs" / "lower_face_generator_v2_overfit" / "checkpoint_best.pth",
    )
    parser.add_argument("--source-frame", type=int, default=202)
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "0325" / "runs" / "lower_face_generator_v2_overfit",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = LowerFaceGeneratorV2(LowerFaceGeneratorV2Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    dataset = LowerFaceCompletionDatasetV2(args.index, split="train", metadata_cache_size=8)
    matches = [index for index, clip in enumerate(dataset.clips) if clip.row["clip_id"] == checkpoint["clip_id"]]
    if len(matches) != 1:
        raise ValueError(f"Could not resolve {checkpoint['clip_id']}")
    local_clip = matches[0]
    start = 0 if local_clip == 0 else int(dataset.ends[local_clip - 1])
    source = dataset[start + args.source_frame]
    donors = [dataset[start + int(frame)] for frame in checkpoint["frames"]]
    lookup = {landmark: index for index, landmark in enumerate(LOWER_FACE_INDICES)}
    lip_positions = [lookup[index] for index in LIP_INDICES]
    outputs = []
    geometry_vectors = []
    rows = []
    for donor_frame, donor in zip(checkpoint["frames"], donors):
        batch = {key: source[key][None].to(device) for key in MODEL_KEYS}
        batch["target_geometry_xyz"] = donor["target_geometry_xyz"][None].to(device)
        batch["geometry81"] = donor["geometry81"][None].to(device)
        with torch.no_grad():
            target_points = project_geometry_to_crop(
                batch["target_geometry_xyz"], batch["projection19"], source["face_to_crop_affine"][None].to(device)
            )
            batch["target_points_px"] = target_points
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                prediction = model(**batch)
        output = prediction["output"][0].float().cpu()
        outputs.append(output)
        geometry_vectors.append(target_points[0, lip_positions].float().cpu().flatten())
        overlay = _bgr(source["source_rgb"])
        for x, y in target_points[0, lip_positions].float().cpu().numpy():
            cv2.circle(overlay, tuple(np.rint([x, y]).astype(int)), 2, (30, 40, 245), -1, cv2.LINE_AA)
        rows.append(
            np.concatenate(
                [
                    _label(_bgr(source["source_rgb"]), f"fixed source f{args.source_frame}"),
                    _label(_bgr(donor["target_rgb"]), f"GT donor f{int(donor_frame)}"),
                    _label(overlay, "donor geometry on source pose"),
                    _label(_bgr(output), "counterfactual output"),
                ],
                axis=1,
            )
        )
    output_tensor = torch.stack(outputs)
    geometry_tensor = torch.stack(geometry_vectors)
    mask = source["edit_mask"].expand_as(source["source_rgb"])
    pixel_distances = []
    geometry_distances = []
    for left in range(len(outputs)):
        for right in range(left + 1, len(outputs)):
            pixel_distances.append(float(((output_tensor[left] - output_tensor[right]).abs() * mask).sum() / mask.sum()))
            geometry_distances.append(float(torch.sqrt(torch.mean((geometry_tensor[left] - geometry_tensor[right]) ** 2))))
    correlation = float(np.corrcoef(geometry_distances, pixel_distances)[0, 1])
    sheet = args.output_dir / "counterfactual_geometry_control_sheet.jpg"
    cv2.imwrite(str(sheet), np.concatenate(rows, axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    report = {
        "stage": "lower_face_generator_v2_counterfactual_geometry_control",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_step": int(checkpoint["step"]),
        "source_frame": args.source_frame,
        "donor_frames": [int(value) for value in checkpoint["frames"]],
        "mean_pairwise_output_l1_in_edit": float(np.mean(pixel_distances)),
        "max_pairwise_output_l1_in_edit": float(np.max(pixel_distances)),
        "geometry_output_distance_correlation": correlation,
        "nonzero_geometry_effect": float(np.mean(pixel_distances)) > 0.01,
        "sheet": str(sheet.resolve()),
    }
    (args.output_dir / "counterfactual_geometry_control_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
