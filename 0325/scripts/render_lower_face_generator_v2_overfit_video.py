from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceCompletionDatasetV2,
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
)


MODEL_KEYS = (
    "source_rgb", "source_masked", "references_rgb", "source_points_px", "target_points_px",
    "source_geometry_xyz", "target_geometry_xyz", "reference_geometry_xyz", "geometry81",
    "reference_geometry81", "projection19", "pose6", "edit_mask", "inpaint_core_mask",
    "motion_mask", "ring_mask", "nose_exclusion_mask",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the Lower-Face V2 one-identity gate video.")
    parser.add_argument(
        "--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz")
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "0325" / "runs" / "lower_face_generator_v2_overfit" / "checkpoint_best.pth",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "0325" / "runs" / "lower_face_generator_v2_overfit" / "gt_masked_output_alpha_h264.mp4",
    )
    parser.add_argument("--hold-frames", type=int, default=12)
    parser.add_argument("--fps", type=int, default=24)
    return parser.parse_args()


def _bgr(value: torch.Tensor) -> np.ndarray:
    image = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(image * 255 + 0.5), cv2.COLOR_RGB2BGR)


def _label(value: np.ndarray, text: str) -> np.ndarray:
    result = value.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 27), (15, 15, 15), -1)
    cv2.putText(result, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = LowerFaceGeneratorV2Config(**checkpoint["config"])
    model = LowerFaceGeneratorV2(config)
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    dataset = LowerFaceCompletionDatasetV2(args.index, split="train", metadata_cache_size=8)
    matches = [index for index, clip in enumerate(dataset.clips) if clip.row["clip_id"] == checkpoint["clip_id"]]
    if len(matches) != 1:
        raise ValueError(f"Could not resolve checkpoint clip {checkpoint['clip_id']}")
    local_clip = matches[0]
    start = 0 if local_clip == 0 else int(dataset.ends[local_clip - 1])
    args.output.parent.mkdir(parents=True, exist_ok=True)

    metrics = []
    with tempfile.TemporaryDirectory(prefix="lower_face_v2_video_") as temporary:
        frame_dir = Path(temporary)
        output_index = 0
        for frame in checkpoint["frames"]:
            sample = dataset[start + int(frame)]
            batch = {
                key: sample[key][None].to(device)
                for key in MODEL_KEYS
            }
            with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                prediction = model(**batch)
            alpha = cv2.cvtColor(
                np.uint8(prediction["alpha"][0, 0].float().cpu().numpy() * 255 + 0.5),
                cv2.COLOR_GRAY2BGR,
            )
            panel = np.concatenate(
                [
                    _label(_bgr(sample["target_rgb"]), f"GT | f{int(frame):06d}"),
                    _label(_bgr(sample["source_masked"]), "masked lower face"),
                    _label(_bgr(prediction["output"][0]), "V2 output"),
                    _label(alpha, "constrained alpha"),
                ],
                axis=1,
            )
            edit = sample["edit_mask"][None].to(device)
            mse = float((((prediction["output"] - batch["source_rgb"]) ** 2 * edit).sum() / (edit.sum() * 3)).float())
            metrics.append({"frame": int(frame), "edit_psnr": float(-10 * np.log10(max(mse, 1e-12)))})
            for _ in range(max(1, args.hold_frames)):
                cv2.imwrite(str(frame_dir / f"frame_{output_index:06d}.png"), panel)
                output_index += 1
        command = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", str(args.fps), "-i", str(frame_dir / "frame_%06d.png"),
            "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(args.output),
        ]
        subprocess.run(command, check=True)
    report = {
        "stage": "lower_face_generator_v2_one_identity_overfit",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_step": int(checkpoint["step"]),
        "clip_id": checkpoint["clip_id"],
        "frames": metrics,
        "mean_edit_psnr": float(np.mean([value["edit_psnr"] for value in metrics])),
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
