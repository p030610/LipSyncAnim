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

from lower_face_generator_v2 import AudioCachedTextureDatasetV4I  # noqa: E402
from render_lower_face_v4_r5_alignment import load_detail_model, load_model  # noqa: E402
from train_lower_face_audio_authority_v4i import (  # noqa: E402
    coarse_inputs, model_inputs, sample_error, validation_indices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R7C matched/shuffled audio visual audit.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--texture-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_audio_authority_v4i_coarse_pilot/checkpoint_best.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7c_audio_audit")
    parser.add_argument("--rows-per-domain", type=int, default=4)
    parser.add_argument("--seed", type=int, default=753)
    return parser.parse_args()


def bgr(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + 0.5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label(value: np.ndarray, text: str) -> np.ndarray:
    result = value.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 26), (8, 8, 8), -1)
    cv2.putText(result, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texture = load_model(args.texture_checkpoint, device)
    model = load_detail_model(args.checkpoint, texture, device).requires_grad_(False)
    dataset = AudioCachedTextureDatasetV4I(
        args.index, args.split, "val", args.cache, seed=args.seed, audio_window_size=17
    )
    indices = validation_indices(dataset, args.rows_per_domain)
    rows, report = [], []
    for position, index in enumerate(indices):
        sample = dataset[index]
        batch = {
            key: value[None].to(device) if torch.is_tensor(value) else [value]
            for key, value in sample.items()
        }
        wrong_index = indices[(position + len(indices) // 2) % len(indices)]
        wrong_sample = dataset[wrong_index]
        wrong_audio = wrong_sample["audio_window"][None].to(device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            coarse_base = model(**{**coarse_inputs(batch), "audio_window": None})
            matched = model(**coarse_inputs(batch))
            shuffled = model(**coarse_inputs(batch, wrong_audio))
        mask = batch["edit_mask"]
        matched_error = float(sample_error(matched["output"], batch["target_rgb"], mask))
        shuffled_error = float(sample_error(shuffled["output"], batch["target_rgb"], mask))
        difference = (matched["output"][0] - shuffled["output"][0]).abs()
        difference = (difference * 8.0).clamp(0, 1)
        rows.append(np.concatenate([
            label(bgr(batch["source_rgb"][0]), "source"),
            label(bgr(batch["target_rgb"][0]), "target"),
            label(bgr(coarse_base["output"][0]), "coarse geometry only"),
            label(bgr(matched["output"][0]), f"matched {matched_error:.4f}"),
            label(bgr(shuffled["output"][0]), f"shuffled {shuffled_error:.4f}"),
            label(bgr(difference), "difference x8"),
        ], axis=1))
        report.append({
            "domain": sample["domain"], "clip_id": sample["clip_id"],
            "frame_index": int(sample["frame_index"]),
            "shuffled_clip_id": wrong_sample["clip_id"],
            "matched_error": matched_error, "shuffled_error": shuffled_error,
            "audio_advantage": shuffled_error - matched_error,
        })
    sheet = args.output_dir / "r7c_matched_vs_shuffled_sheet.jpg"
    cv2.imwrite(str(sheet), np.concatenate(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    payload = {
        "stage": "r7c_matched_shuffled_visual_audit",
        "checkpoint": str(args.checkpoint.resolve()), "samples": report,
        "aggregate_audio_advantage": float(np.mean([row["audio_advantage"] for row in report])),
        "sheet": str(sheet.resolve()),
    }
    report_path = args.output_dir / "r7c_audio_audit.json"
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
