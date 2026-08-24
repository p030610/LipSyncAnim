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
    LowerFaceCompletionDatasetV2,
    LowerFaceGeneratorV2,
    LowerFaceGeneratorV2Config,
)
from train_lower_face_generator_v2_mixed50 import MODEL_KEYS  # noqa: E402


REFERENCE_KEYS = (
    "references_rgb",
    "reference_geometry_xyz",
    "reference_geometry81",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a sequential generated-only AV sync check.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=0, help="Zero renders the complete clip.")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument(
        "--index",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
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
    dataset = LowerFaceCompletionDatasetV2(
        args.index,
        split="val",
        reference_count=config.reference_count,
        metadata_cache_size=24,
        upper_boundary_mode=str(state_args.get("upper_boundary_mode", "legacy_horizontal")),
        upper_overlap_px=int(state_args.get("upper_overlap_px", 0)),
    )
    local_clip = next(
        (index for index, clip in enumerate(dataset.clips) if clip.row["clip_id"] == args.clip_id),
        None,
    )
    if local_clip is None:
        raise ValueError(f"Validation clip not found: {args.clip_id}")
    clip = dataset.clips[local_clip]
    start = 0 if local_clip == 0 else int(dataset.ends[local_clip - 1])
    available = int(clip.row["frame_count"])
    count = available if args.frames <= 0 else min(int(args.frames), available)

    # Select the five diverse references once and hold them fixed throughout
    # the sequence. This isolates generated motion from reference-bank changes.
    reference_sample = dataset[start + count // 2]
    fixed_references = {key: reference_sample[key].clone() for key in REFERENCE_KEYS}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LowerFaceGeneratorV2(config).to(device).eval()
    model.load_state_dict(state["model"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".video_only.mp4")
    writer = cv2.VideoWriter(
        str(temporary),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (config.image_width, config.image_height),
    )
    with torch.no_grad():
        for frame in range(count):
            sample = dataset[start + frame]
            for key, value in fixed_references.items():
                sample[key] = value
            batch = {key: sample[key][None].to(device) for key in MODEL_KEYS}
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                prediction = model(**batch)
            writer.write(bgr(prediction["output"][0]))
    writer.release()

    duration = count / float(args.fps)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(temporary), "-i", str(args.audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-t", f"{duration:.6f}",
            "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(args.output),
        ],
        check=True,
    )
    temporary.unlink(missing_ok=True)
    print(
        f"clip={args.clip_id} frames={count} duration={duration:.3f}s "
        f"fixed_references={config.reference_count} output={args.output}"
    )


if __name__ == "__main__":
    main()
