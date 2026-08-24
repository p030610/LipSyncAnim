from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from types import MethodType

import cv2
import numpy as np
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
for path in (SRC_ROOT, Path(__file__).parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lower_face_generator_v2 import StableSyncSequenceDatasetV4J  # noqa: E402
from lower_face_generator_v2.causal_controls import coarse_lip_geometry  # noqa: E402
from render_lower_face_v4_r5_alignment import load_detail_model, load_model  # noqa: E402
from train_lower_face_sync_authority_v4j import eligible_indices, move  # noqa: E402
from train_lower_face_temporal_authority_v4k import flatten, refine  # noqa: E402
from train_lower_face_temporal_authority_v4k import frozen_r7c_sequence  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expose the R7C/R7E mouth-ghosting path.")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_temporal_authority_v4k_hdtf_repair/checkpoint_best.pth",
    )
    parser.add_argument(
        "--texture-checkpoint", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth",
    )
    parser.add_argument(
        "--index", type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
    )
    parser.add_argument(
        "--split", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json",
    )
    parser.add_argument(
        "--cache", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_r7e_sequence_cache",
    )
    parser.add_argument(
        "--calibration", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_r7e_calibration/val.json",
    )
    parser.add_argument(
        "--mel-cache", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_r7d_mel_cache",
    )
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_r7e_ghosting_audit/ghosting_path_sheet.jpg",
    )
    return parser.parse_args()


def bgr(value: torch.Tensor) -> np.ndarray:
    value = value.detach().float().cpu().clamp(0, 1)
    if value.shape[0] == 1:
        value = value.expand(3, -1, -1)
    rgb = np.uint8(value.numpy().transpose(1, 2, 0) * 255 + 0.5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 26), (8, 8, 8), -1)
    cv2.putText(result, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 245, 245), 1, cv2.LINE_AA)
    return result


@torch.no_grad()
def detailed_r7c(model, batch: dict, chunk: int = 4) -> dict[str, torch.Tensor]:
    geometry, points = coarse_lip_geometry(flatten(batch["geometry81"]), flatten(batch["target_points_px"]))
    inputs = {
        "source_rgb": flatten(batch["source_rgb"]),
        "source_masked": flatten(batch["source_masked"]),
        "references_rgb": flatten(batch["references_rgb"]),
        "target_points_px": points,
        "reference_points_px": flatten(batch["reference_points_px"]),
        "geometry81": geometry,
        "audio_window": flatten(batch["audio_window"]),
    }
    wanted = ("output", "completion", "aligned_reference_rgb", "alpha", "audio_residual", "audio_gate", "audio_code")
    collected: dict[str, list[torch.Tensor]] = defaultdict(list)
    total = inputs["source_rgb"].shape[0]
    for start in range(0, total, chunk):
        current = {key: value[start:start + chunk] for key, value in inputs.items()}
        image_inputs = {key: value for key, value in current.items() if key != "audio_window"}
        authority_model = model.base_model
        detail_model = authority_model.base_model
        texture_model = detail_model.texture
        texture_prediction = texture_model(**image_inputs)
        detail_prediction = detail_model(**image_inputs)
        authority_prediction = authority_model(**image_inputs)
        prediction = model(**current)
        for key, value in (
            ("texture_completion", texture_prediction["completion"]),
            ("direct_completion", texture_prediction["direct_completion"]),
            ("reference_skip", texture_prediction["reference_skip"]),
            ("detail_completion", detail_prediction["completion"]),
            ("authority_completion", authority_prediction["completion"]),
        ):
            collected[key].append(value.detach())
        for key in wanted:
            collected[key].append(prediction[key].detach())
    batch_size, frames = batch["source_rgb"].shape[:2]
    return {
        key: torch.cat(values).reshape(batch_size, frames, *values[0].shape[1:])
        for key, values in collected.items()
    }


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texture = load_model(args.texture_checkpoint, device)
    model = load_detail_model(args.checkpoint, texture, device)
    dataset = StableSyncSequenceDatasetV4J(
        args.index, args.split, "val", args.cache, seed=816,
        sequence_stride=16, shift_frames=8, mel_cache_dir=args.mel_cache,
    )
    allowed = eligible_indices(dataset, args.calibration) or set()
    selected = []
    for domain in ("hdtf", "voxceleb2"):
        selected.extend([index for index in dataset.domain_to_indices[domain] if index in allowed][:1])

    rows = []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for index in selected:
            sample = dataset[index]
            batch = move({key: value[None] if torch.is_tensor(value) else [value] for key, value in sample.items()}, device)
            baseline = detailed_r7c(model.base_model, batch)
            temporal = refine(model, baseline, batch)
            texture_model = model.base_model.base_model.base_model.texture
            original_forward = texture_model.forward

            def guarded_forward(self, **inputs):
                prediction = original_forward(**inputs)
                lip = F.max_pool2d(prediction["structure"]["lip_oral"], 15, stride=1, padding=7)
                reference_skip = prediction["reference_skip"] * (1.0 - lip)
                completion = (
                    prediction["aligned_reference_rgb"] * reference_skip
                    + prediction["direct_completion"] * (1.0 - reference_skip)
                ).clamp(0, 1)
                alpha = prediction["alpha"]
                output = inputs["source_rgb"] * (1.0 - alpha) + completion * alpha
                return {
                    **prediction, "reference_skip": reference_skip,
                    "completion": completion, "output": output.clamp(0, 1),
                }

            texture_model.forward = MethodType(guarded_forward, texture_model)
            guarded = frozen_r7c_sequence(model.base_model, batch, "audio_window", 4)
            texture_model.forward = original_forward
            for frame in (3, 8, 13):
                title = f"{sample['domain'][0]} {sample['clip_id'][0]} f{int(sample['frame_index'][frame]):06d}"
                rows.append(np.hstack([
                    label(bgr(batch["target_rgb"][0, frame]), f"TARGET/SOURCE | {title}"),
                    label(bgr(batch["source_masked"][0, frame]), "SOURCE MASKED"),
                    label(bgr(baseline["aligned_reference_rgb"][0, frame]), "ALIGNED REFERENCE"),
                    label(bgr(baseline["direct_completion"][0, frame]), "DIRECT RGB"),
                    label(bgr(baseline["reference_skip"][0, frame]), "REFERENCE SKIP"),
                    label(bgr(baseline["texture_completion"][0, frame]), "V4B TEXTURE"),
                    label(bgr(baseline["detail_completion"][0, frame]), "V4F DETAIL"),
                    label(bgr(baseline["authority_completion"][0, frame]), "V4H AUTHORITY"),
                    label(bgr(baseline["completion"][0, frame]), "V4I AUDIO"),
                    label(bgr(baseline["alpha"][0, frame]), "ALPHA"),
                    label(bgr(baseline["output"][0, frame]), "R7C OUTPUT"),
                    label(bgr(guarded["output"][0, frame]), "HARD LIP OWNERSHIP"),
                    label(bgr(temporal["output"][0, frame]), "R7E OUTPUT"),
                ]))
    if not rows:
        raise RuntimeError("No calibrated validation sequences were available")
    cv2.imwrite(str(args.output), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(args.output)


if __name__ == "__main__":
    main()
