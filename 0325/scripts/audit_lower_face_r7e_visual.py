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
for path in (SRC_ROOT, Path(__file__).parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lower_face_generator_v2 import StableSyncSequenceDatasetV4J  # noqa: E402
from render_lower_face_v4_r5_alignment import load_detail_model, load_model  # noqa: E402
from train_lower_face_sync_authority_v4j import eligible_indices, move  # noqa: E402
from train_lower_face_temporal_authority_v4k import frozen_r7c_sequence, refine  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render R7E visual acceptance sheet.")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_temporal_authority_v4k_hdtf_repair/checkpoint_best.pth")
    parser.add_argument("--texture-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7e_sequence_cache")
    parser.add_argument("--calibration", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7e_calibration/val.json")
    parser.add_argument("--mel-cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7d_mel_cache")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7e_visual_audit")
    return parser.parse_args()


def bgr(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + 0.5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label(image: np.ndarray, text: str) -> np.ndarray:
    value = image.copy()
    cv2.rectangle(value, (0, 0), (value.shape[1], 27), (8, 8, 8), -1)
    cv2.putText(value, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 245), 1, cv2.LINE_AA)
    return value


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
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
        values = [index for index in dataset.domain_to_indices[domain] if index in allowed]
        selected.extend(values[:2])
    rows, metrics = [], []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for index in selected:
            sample = dataset[index]
            batch = move({key: value[None] if torch.is_tensor(value) else [value] for key, value in sample.items()}, device)
            baseline = frozen_r7c_sequence(model.base_model, batch, "audio_window", 4)
            result = refine(model, baseline, batch)
            for frame in (3, 8, 13):
                residual = result["temporal_residual"][0, frame]
                residual_view = (residual * 6.0 + 0.5).clamp(0, 1)
                title = f"{sample['domain'][0]} {sample['clip_id'][0]} f{int(sample['frame_index'][frame]):06d}"
                rows.append(np.hstack([
                    label(bgr(batch["target_rgb"][0, frame]), f"TARGET | {title}"),
                    label(bgr(baseline["output"][0, frame]), "FROZEN R7C"),
                    label(bgr(result["output"][0, frame]), "R7E TEMPORAL"),
                    label(bgr(residual_view), "TEMPORAL RESIDUAL x6"),
                ]))
            base_delta = (baseline["output"][:, 1:] - baseline["output"][:, :-1]).abs().mean()
            result_delta = (result["output"][:, 1:] - result["output"][:, :-1]).abs().mean()
            residual = result["temporal_residual"].abs().mean()
            metrics.append({
                "domain": sample["domain"][0], "clip_id": sample["clip_id"][0],
                "start_frame": int(sample["sequence_start"]),
                "base_frame_delta": float(base_delta), "r7e_frame_delta": float(result_delta),
                "mean_absolute_temporal_residual": float(residual),
            })
    sheet = np.vstack(rows)
    output = args.output_dir / "r7e_target_vs_r7c_vs_temporal_sheet.jpg"
    cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    report = {"checkpoint": str(args.checkpoint), "samples": metrics, "sheet": str(output)}
    (args.output_dir / "visual_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
