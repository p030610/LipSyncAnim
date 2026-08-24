from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator.geometry import project_lower_face_to_image  # noqa: E402
from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceTextureV5,
    LowerFaceTextureV5Config,
    build_mask_contract_v5,
    load_mask_chunk_v5,
)


MODEL_KEYS = (
    "source_rgb", "source_masked", "references_skin_rgb", "target_points_px",
    "reference_points_px", "geometry81", "source_lip_support_mask",
    "target_lip_support_mask", "direct_rgb_ownership_mask",
    "safe_reference_skin_mask", "mouth_skin_transition_mask", "edit_union_mask",
    "alpha_target_mask", "nose_exclusion_mask",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render an oracle-geometry V5 viseme review.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clip-id", default="DianeBlack1_0")
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=250)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument(
        "--manifest", type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V5_Train\manifest_v5.jsonl"),
    )
    parser.add_argument("--batch-size", type=int, default=6)
    return parser.parse_args()


def read_row(manifest: Path, clip_id: str) -> dict:
    rows = [
        json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("clip_id") == clip_id
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one manifest row for {clip_id!r}, found {len(rows)}")
    return rows[0]


def rgb(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image.transpose(2, 0, 1).copy()).float().div_(255.0)


def bgr(value: torch.Tensor) -> np.ndarray:
    image = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(image * 255.0 + 0.5), cv2.COLOR_RGB2BGR)


def label(image: np.ndarray, text: str) -> np.ndarray:
    output = image.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 27), (5, 5, 5), -1)
    cv2.putText(output, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, .46, (245, 245, 245), 1, cv2.LINE_AA)
    return output


class MaskReader:
    def __init__(self, row: dict, capacity: int = 8) -> None:
        self.row = row
        self.capacity = capacity
        self.cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()

    def frame(self, frame: int) -> dict[str, np.ndarray]:
        chunk_frames = int(self.row["mask_cache_chunk_frames_v5"])
        chunk_index = int(frame) // chunk_frames
        local = int(frame) % chunk_frames
        path = Path(self.row["mask_cache_v5"]) / f"chunk_{chunk_index:06d}.npz"
        chunk = self.cache.get(path)
        if chunk is None:
            chunk = load_mask_chunk_v5(path)
            self.cache[path] = chunk
            while len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(path)
        return {
            key: np.asarray(value[local], dtype=np.float32).copy()
            for key, value in chunk.items()
            if key not in ("source_frame_indices", "target_points_px", "target_frame_start")
        }


def face_to_crop(contract: Path) -> np.ndarray:
    crop = json.loads(contract.read_text(encoding="utf-8"))["crop"]
    sx = float(crop["output_width"]) / float(crop["width"])
    sy = float(crop["output_height"]) / float(crop["height"])
    return np.asarray(
        [[sx, 0.0, -float(crop["x"]) * sx], [0.0, sy, -float(crop["y"]) * sy]],
        dtype=np.float32,
    )


def mux(video: Path, media: Path, output: Path, duration: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(media),
            "-map", "0:v:0", "-map", "1:a:0", "-t", f"{duration:.6f}",
            "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output),
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    row = read_row(args.manifest, args.clip_id)
    if row.get("source_pairing_v5") != "same_frame_reconstruction":
        raise ValueError("The native-mask manifest must use same-frame reconstruction")
    count = min(int(row["frame_count"]), int(args.frames))
    points = np.load(row["lower_face_points"], mmap_mode="r")
    geometry = np.load(row["lower_face_geometry"], mmap_mode="r")
    geometry81 = np.load(row["geometry81"], mmap_mode="r")
    projection = np.load(row["projection19"], mmap_mode="r")
    affine = face_to_crop(Path(row["contract"]))
    reader = MaskReader(row)

    candidates = np.linspace(0, count - 1, min(40, count)).round().astype(int)
    source_frame = min(
        candidates, key=lambda frame: float(reader.frame(int(frame))["target_lip_support"].sum())
    )
    source_masks = reader.frame(int(source_frame))
    source_points = np.asarray(points[source_frame], dtype=np.float32)
    source_rgb = rgb(Path(row["root"]) / "crops" / f"{args.clip_id}_f{source_frame:06d}.jpg")

    reference_frames = np.linspace(0, count - 1, 5).round().astype(int)
    references, reference_points = [], []
    for frame in reference_frames:
        image = rgb(Path(row["root"]) / "crops" / f"{args.clip_id}_f{frame:06d}.jpg")
        mouth = torch.from_numpy(reader.frame(int(frame))["target_lip_support"])[None]
        references.append(image * (1.0 - mouth))
        reference_points.append(torch.from_numpy(np.asarray(points[frame], dtype=np.float32).copy()))
    references_tensor = torch.stack(references)
    reference_points_tensor = torch.stack(reference_points)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = LowerFaceTextureV5Config(**state["config"])
    model = LowerFaceTextureV5(config)
    if state.get("architecture") != model.architecture_version:
        raise ValueError("Checkpoint architecture does not match V5 renderer")
    model.load_state_dict(state["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated_temp = args.output_dir / "generated_video_only.mp4"
    review_temp = args.output_dir / "review_video_only.mp4"
    generated_writer = cv2.VideoWriter(
        str(generated_temp), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
        (config.image_width, config.image_height),
    )
    review_writer = cv2.VideoWriter(
        str(review_temp), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
        (config.image_width * 4, config.image_height),
    )
    if not generated_writer.isOpened() or not review_writer.isOpened():
        raise RuntimeError("Could not open V5 review video writers")

    records = []
    for target_frame in tqdm(range(count), desc="V5 oracle-viseme inputs"):
        face_points = project_lower_face_to_image(
            np.asarray(geometry[target_frame], dtype=np.float32),
            np.asarray(projection[source_frame], dtype=np.float32),
        )
        target_points = face_points @ affine[:, :2].T + affine[:, 2]
        masks = build_mask_contract_v5(
            source_masks["edit_union"], source_masks["nose_exclusion"],
            source_points, target_points,
        )
        edit = torch.from_numpy(masks["edit_union"])[None]
        records.append(
            {
                "source_rgb": source_rgb,
                "source_masked": source_rgb * (1.0 - edit),
                "references_skin_rgb": references_tensor,
                "target_points_px": torch.from_numpy(target_points.astype(np.float32)),
                "reference_points_px": reference_points_tensor,
                "geometry81": torch.from_numpy(np.asarray(geometry81[target_frame], dtype=np.float32).copy()),
                **{f"{name}_mask": torch.from_numpy(value.astype(np.float32))[None] for name, value in masks.items()},
                "driver_rgb": rgb(Path(row["root"]) / "crops" / f"{args.clip_id}_f{target_frame:06d}.jpg"),
            }
        )

        if len(records) == args.batch_size or target_frame == count - 1:
            batch = {
                key: torch.stack([record[key] for record in records]).to(device)
                for key in MODEL_KEYS
            }
            with torch.inference_mode(), torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                output = model(**batch)["final_output"]
            for index, record in enumerate(records):
                generated = bgr(output[index])
                driver = bgr(record["driver_rgb"])
                source = bgr(record["source_rgb"])
                geometry_panel = generated.copy()
                lip = np.rint(record["target_points_px"][:40].numpy()).astype(np.int32)
                for point in lip:
                    cv2.circle(geometry_panel, tuple(point), 1, (70, 255, 70), -1, cv2.LINE_AA)
                generated_writer.write(generated)
                review_writer.write(
                    np.hstack(
                        (
                            label(driver, "AUDIO-SYNCED DRIVER GT"),
                            label(source, f"FIXED SOURCE f{source_frame}"),
                            label(generated, "V5 GENERATED"),
                            label(geometry_panel, "GENERATED + TARGET LIP GEOMETRY"),
                        )
                    )
                )
            records.clear()

    generated_writer.release()
    review_writer.release()
    duration = count / args.fps
    generated_output = args.output_dir / f"{args.clip_id}_v5_epoch{state['epoch']}_generated_with_audio_h264.mp4"
    review_output = args.output_dir / f"{args.clip_id}_v5_epoch{state['epoch']}_viseme_review_with_audio_h264.mp4"
    mux(generated_temp, args.media, generated_output, duration)
    mux(review_temp, args.media, review_output, duration)
    generated_temp.unlink(missing_ok=True)
    review_temp.unlink(missing_ok=True)
    report = {
        "stage": "lower_face_texture_v5_oracle_geometry_viseme_review",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(state["epoch"]),
        "clip_id": args.clip_id,
        "split": row["split"],
        "frames": count,
        "duration_seconds": duration,
        "source_frame": int(source_frame),
        "driver_geometry": "held-out GT geometry synchronized to supplied audio",
        "audio_is_model_input": False,
        "interpretation": "tests geometry-to-RGB viseme rendering, not audio-to-viseme prediction",
        "generated_output": str(generated_output),
        "review_output": str(review_output),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
