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
    parser = argparse.ArgumentParser(
        description="Render a V5 cross-identity test with source-relative driver articulation."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-clip", required=True)
    parser.add_argument("--driver-clip", required=True)
    parser.add_argument("--driver-media", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V5_Train\manifest_v5.jsonl"),
    )
    parser.add_argument("--frames", type=int, default=250)
    parser.add_argument("--source-start", type=int, default=0)
    parser.add_argument("--driver-start", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def read_row(manifest: Path, clip_id: str) -> dict:
    matches = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("clip_id") == clip_id:
            matches.append(row)
    if len(matches) != 1:
        raise ValueError(f"Expected one manifest row for {clip_id!r}, found {len(matches)}")
    return matches[0]


def rgb(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image.transpose(2, 0, 1).copy()).float().div_(255.0)


def crop_path(row: dict, frame: int) -> Path:
    return Path(row["root"]) / "crops" / f"{row['clip_id']}_f{frame:06d}.jpg"


def bgr(value: torch.Tensor) -> np.ndarray:
    array = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(array * 255.0 + 0.5), cv2.COLOR_RGB2BGR)


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 28), (7, 7, 7), -1)
    cv2.putText(
        result, text, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
        (245, 245, 245), 1, cv2.LINE_AA,
    )
    return result


def geometry_overlay(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    result = image.copy()
    for x, y in np.asarray(points[:40], dtype=np.float32):
        cv2.circle(
            result, (int(round(x)), int(round(y))), 1,
            (60, 255, 80), -1, cv2.LINE_AA,
        )
    return result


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


def neutral_geometry(
    geometry: np.ndarray, geometry81: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(geometry81)
    teeth = np.asarray(geometry81[:, 80], dtype=np.float32)
    candidate_count = max(5, min(count, int(round(count * 0.10))))
    indices = np.argsort(teeth)[:candidate_count]
    return (
        np.median(np.asarray(geometry[indices], dtype=np.float32), axis=0),
        np.median(np.asarray(geometry81[indices], dtype=np.float32), axis=0),
        indices,
    )


def mux(video: Path, media: Path, output: Path, start_seconds: float, duration: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
            "-ss", f"{start_seconds:.6f}", "-i", str(media),
            "-map", "0:v:0", "-map", "1:a:0", "-t", f"{duration:.6f}",
            "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(output),
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    if args.source_clip == args.driver_clip:
        raise ValueError("Cross-identity review requires different source and driver clips")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    source_row = read_row(args.manifest, args.source_clip)
    driver_row = read_row(args.manifest, args.driver_clip)
    if source_row["split"] != "val" or driver_row["split"] != "val":
        raise ValueError("This audit requires held-out validation clips")
    source_available = int(source_row["frame_count"]) - args.source_start
    driver_available = int(driver_row["frame_count"]) - args.driver_start
    count = min(int(args.frames), source_available, driver_available)
    if count < 1:
        raise ValueError("No overlapping source/driver frames")
    fps = float(driver_row["fps"])

    source_points = np.load(source_row["lower_face_points"], mmap_mode="r")
    source_geometry = np.load(source_row["lower_face_geometry"], mmap_mode="r")
    source_geometry81 = np.load(source_row["geometry81"], mmap_mode="r")
    source_projection = np.load(source_row["projection19"], mmap_mode="r")
    driver_geometry = np.load(driver_row["lower_face_geometry"], mmap_mode="r")
    driver_geometry81 = np.load(driver_row["geometry81"], mmap_mode="r")
    source_affine = face_to_crop(Path(source_row["contract"]))
    source_reader = MaskReader(source_row)

    source_neutral, source_neutral81, source_neutral_indices = neutral_geometry(
        source_geometry, source_geometry81
    )
    driver_neutral, driver_neutral81, driver_neutral_indices = neutral_geometry(
        driver_geometry, driver_geometry81
    )

    reference_frames = np.linspace(0, int(source_row["frame_count"]) - 1, 5).round().astype(int)
    references, reference_points = [], []
    for frame in reference_frames:
        image = rgb(crop_path(source_row, int(frame)))
        mouth = torch.from_numpy(source_reader.frame(int(frame))["target_lip_support"])[None]
        references.append(image * (1.0 - mouth))
        reference_points.append(
            torch.from_numpy(np.asarray(source_points[frame], dtype=np.float32).copy())
        )
    references_tensor = torch.stack(references)
    reference_points_tensor = torch.stack(reference_points)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = LowerFaceTextureV5Config(**state["config"])
    model = LowerFaceTextureV5(config)
    if state.get("architecture") != model.architecture_version:
        raise ValueError("Checkpoint architecture does not match V5")
    model.load_state_dict(state["model"])
    device = torch.device(args.device)
    model.to(device).eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.source_clip}_by_{args.driver_clip}_v5_epoch{int(state['epoch'])}"
    generated_temp = args.output_dir / f"{stem}_generated_mp4v.mp4"
    review_temp = args.output_dir / f"{stem}_review_mp4v.mp4"
    generated_writer = cv2.VideoWriter(
        str(generated_temp), cv2.VideoWriter_fourcc(*"mp4v"), fps,
        (config.image_width, config.image_height),
    )
    review_writer = cv2.VideoWriter(
        str(review_temp), cv2.VideoWriter_fourcc(*"mp4v"), fps,
        (config.image_width * 4, config.image_height),
    )
    if not generated_writer.isOpened() or not review_writer.isOpened():
        raise RuntimeError("Could not open video writers")

    records = []
    mask_coverages = []
    for local in tqdm(range(count), desc="V5 cross-identity inputs"):
        source_frame = args.source_start + local
        driver_frame = args.driver_start + local
        source_rgb = rgb(crop_path(source_row, source_frame))
        driver_rgb = rgb(crop_path(driver_row, driver_frame))
        native_masks = source_reader.frame(source_frame)
        native_points = np.asarray(source_points[source_frame], dtype=np.float32)

        driver_delta = np.asarray(driver_geometry[driver_frame], dtype=np.float32) - driver_neutral
        target_geometry = source_neutral + driver_delta
        projected_face = project_lower_face_to_image(
            target_geometry, np.asarray(source_projection[source_frame], dtype=np.float32)
        )
        target_points = projected_face @ source_affine[:, :2].T + source_affine[:, 2]
        masks = build_mask_contract_v5(
            native_masks["edit_union"], native_masks["nose_exclusion"],
            native_points, target_points,
        )
        edit = torch.from_numpy(masks["edit_union"])[None]

        target_geometry81 = source_neutral81.copy()
        target_geometry81[:80] += (
            np.asarray(driver_geometry81[driver_frame, :80], dtype=np.float32)
            - driver_neutral81[:80]
        )
        target_geometry81[80] = float(driver_geometry81[driver_frame, 80])
        records.append({
            "source_rgb": source_rgb,
            "source_masked": source_rgb * (1.0 - edit),
            "references_skin_rgb": references_tensor,
            "target_points_px": torch.from_numpy(target_points.astype(np.float32)),
            "reference_points_px": reference_points_tensor,
            "geometry81": torch.from_numpy(target_geometry81.astype(np.float32)),
            **{
                f"{name}_mask": torch.from_numpy(value.astype(np.float32))[None]
                for name, value in masks.items()
            },
            "driver_rgb": driver_rgb,
            "source_frame": source_frame,
            "driver_frame": driver_frame,
        })
        mask_coverages.append(float(masks["edit_union"].mean()))

        if len(records) == args.batch_size or local == count - 1:
            batch = {
                key: torch.stack([record[key] for record in records]).to(device)
                for key in MODEL_KEYS
            }
            with torch.inference_mode(), torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                outputs = model(**batch)["final_output"].float().cpu()
            for item, record in enumerate(records):
                generated = bgr(outputs[item])
                source_bgr = bgr(record["source_rgb"])
                driver_bgr = bgr(record["driver_rgb"])
                geometry_bgr = geometry_overlay(
                    generated, record["target_points_px"].numpy()
                )
                generated_writer.write(generated)
                review_writer.write(np.hstack((
                    label(driver_bgr, f"DRIVER GT f{record['driver_frame']}"),
                    label(source_bgr, f"SOURCE IDENTITY f{record['source_frame']}"),
                    label(generated, "V5 CROSS-DRIVEN RESULT"),
                    label(geometry_bgr, "RESULT + TARGET LIP GEOMETRY"),
                )))
            records.clear()

    generated_writer.release()
    review_writer.release()
    duration = count / fps
    audio_start = args.driver_start / fps
    generated_output = args.output_dir / f"{stem}_generated_with_driver_audio_h264.mp4"
    review_output = args.output_dir / f"{stem}_review_with_driver_audio_h264.mp4"
    mux(generated_temp, args.driver_media, generated_output, audio_start, duration)
    mux(review_temp, args.driver_media, review_output, audio_start, duration)
    generated_temp.unlink(missing_ok=True)
    review_temp.unlink(missing_ok=True)

    report = {
        "stage": "lower_face_texture_v5_cross_identity_oracle_geometry",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": int(state["epoch"]),
        "source_clip": args.source_clip,
        "source_identity": source_row["identity"],
        "driver_clip": args.driver_clip,
        "driver_identity": driver_row["identity"],
        "split": "val",
        "frames": count,
        "fps": fps,
        "duration_seconds": duration,
        "source_start": args.source_start,
        "driver_start": args.driver_start,
        "reference_frames": reference_frames.tolist(),
        "source_neutral_candidate_frames": source_neutral_indices.tolist(),
        "driver_neutral_candidate_frames": driver_neutral_indices.tolist(),
        "geometry_transfer": "source_neutral + (driver_frame - driver_neutral)",
        "driver_geometry": "held-out GT lower-face geometry reprojected through source pose",
        "audio_is_model_input": False,
        "audio_role": "synchronized driver audio muxed for visual inspection",
        "mean_edit_mask_fraction": float(np.mean(mask_coverages)),
        "generated_output": str(generated_output.resolve()),
        "review_output": str(review_output.resolve()),
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
