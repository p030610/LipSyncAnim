from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
    Mixed50RendererDataset,
)
from train_lower_face_generator_v2_mixed50 import MODEL_KEYS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render generated-only lower-face footage.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--domain", choices=("hdtf", "voxceleb2"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--clip-offset", type=int, default=0)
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
    rgb = np.uint8(
        value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + 0.5
    )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main() -> None:
    args = parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = LowerFaceGeneratorV2Config(**state["config"])
    state_args = state.get("args", {})
    dataset = Mixed50RendererDataset(
        args.index,
        args.split,
        "val",
        config.reference_count,
        seed=326,
        upper_boundary_mode=str(state_args.get("upper_boundary_mode", "legacy_horizontal")),
        upper_overlap_px=int(state_args.get("upper_overlap_px", 0)),
    )
    candidates = [
        value
        for value, base_clip in enumerate(dataset.local_clips)
        if dataset.base.clips[base_clip].row["domain"] == args.domain
    ]
    if not candidates:
        raise ValueError(f"No held-out clip for domain {args.domain}")
    selected_clip = candidates[args.clip_offset % len(candidates)]
    clip = dataset.base.clips[dataset.local_clips[selected_clip]]
    count = min(args.frames, int(dataset.frame_counts[selected_clip]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LowerFaceGeneratorV2(config).to(device).eval()
    model.load_state_dict(state["model"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".temporary.mp4")
    writer = cv2.VideoWriter(
        str(temporary),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (config.image_width, config.image_height),
    )
    with torch.no_grad():
        for frame in range(count):
            sample = dataset[dataset.global_index(selected_clip, frame)]
            batch = {key: sample[key][None].to(device) for key in MODEL_KEYS}
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                prediction = model(**batch)
            writer.write(bgr(prediction["output"][0]))
    writer.release()
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(temporary),
            "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output),
        ],
        check=True,
    )
    temporary.unlink(missing_ok=True)
    print(f"clip={clip.row['clip_id']} frames={count} output={args.output}")


if __name__ == "__main__":
    main()
