from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


FRAME_RE = re.compile(r"crop_f(?P<frame>\d+)_p\d+_mask\.(?:jpg|jpeg|png)$", re.IGNORECASE)

OUTER_EDGES = [
    (0, 4), (0, 22), (3, 12), (3, 30), (4, 5), (5, 6), (6, 20), (7, 20),
    (7, 17), (12, 19), (15, 17), (15, 19), (22, 23), (23, 24), (24, 38),
    (25, 35), (25, 38), (30, 37), (33, 37), (33, 35),
]
INNER_EDGES = [
    (1, 11), (1, 29), (2, 13), (2, 31), (8, 21), (8, 16), (9, 10),
    (9, 21), (10, 11), (13, 18), (14, 16), (14, 18), (26, 34),
    (26, 39), (27, 39), (27, 28), (28, 29), (31, 36), (32, 36), (32, 34),
]
CROSS_EDGES = [(7, 8), (25, 26)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a synchronized 3x3 inference-stage diagnostic grid.")
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--masked-dir", type=Path, required=True)
    parser.add_argument("--raw-roi-npy", type=Path, required=True)
    parser.add_argument("--geometry-npy", type=Path, default=None)
    parser.add_argument("--pose-npy", type=Path, default=None)
    parser.add_argument("--face-ai-video", type=Path, required=True)
    parser.add_argument("--gfpgan-dir", type=Path, required=True)
    parser.add_argument("--cleanplate-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--final-video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--tile-size", type=int, default=320)
    parser.add_argument("--header-height", type=int, default=30)
    parser.add_argument("--layout", choices=("3x3", "4x2"), default="3x3")
    parser.add_argument("--crf", type=int, default=14)
    return parser.parse_args()


def sorted_face_paths(directory: Path) -> list[Path]:
    indexed: list[tuple[int, Path]] = []
    for path in directory.iterdir():
        match = FRAME_RE.fullmatch(path.name)
        if match:
            indexed.append((int(match.group("frame")), path))
    return [path for _, path in sorted(indexed)]


def sorted_numbered_paths(directory: Path, suffix: str = ".png") -> list[Path]:
    return sorted(path for path in directory.glob(f"*{suffix}") if path.stem.isdigit())


def read_image(path: Path, size: int, grayscale: bool = False) -> np.ndarray:
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(path)
    interpolation = cv2.INTER_NEAREST if grayscale else cv2.INTER_AREA
    return cv2.resize(image, (size, size), interpolation=interpolation)


def read_video(path: Path, expected: int, size: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while len(frames) < expected:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA))
    capture.release()
    if len(frames) != expected:
        raise ValueError(f"Expected {expected} frames from {path}, got {len(frames)}")
    return frames


def tile(image: np.ndarray, label: str, frame: int, size: int, header: int) -> np.ndarray:
    canvas = np.zeros((size + header, size, 3), dtype=np.uint8)
    canvas[header:] = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    cv2.putText(canvas, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    if label == "GT REFERENCE":
        number = f"FRAME {frame:04d}"
        width = cv2.getTextSize(number, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0]
        cv2.putText(canvas, number, (size - width - 10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 220, 255), 1, cv2.LINE_AA)
    return canvas


def raw_roi_tile(raw_rgb: np.ndarray, size: int) -> np.ndarray:
    raw = np.uint8(np.clip(raw_rgb, 0.0, 1.0) * 255.0)[:, :, ::-1]
    canvas = np.full((size, size, 3), 18, dtype=np.uint8)
    target_width = int(size * 0.82)
    target_height = int(size * 0.82)
    roi = cv2.resize(raw, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
    x = (size - target_width) // 2
    y = (size - target_height) // 2
    canvas[y : y + target_height, x : x + target_width] = roi
    return canvas


def geometry_scale(sequence: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    points = sequence[:, :80].reshape(-1, 2)
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = (minimum + maximum) * 0.5
    span = np.maximum(maximum - minimum, 1e-6)
    scale = min(size * 0.72 / float(span[0]), size * 0.55 / float(span[1]))
    return center.astype(np.float32), float(scale)


def geometry_tile(
    geometry: np.ndarray,
    pose: np.ndarray,
    center: np.ndarray,
    scale: float,
    size: int,
) -> np.ndarray:
    canvas = np.full((size, size, 3), (24, 20, 18), dtype=np.uint8)
    points = geometry[:80].reshape(40, 2).astype(np.float32)
    points = (points - center) * scale
    points[:, 0] += size * 0.5
    points[:, 1] += size * 0.43
    points = np.rint(points).astype(np.int32)

    for edges, color, thickness in (
        (OUTER_EDGES, (235, 155, 70), 3),
        (INNER_EDGES, (115, 225, 130), 3),
        (CROSS_EDGES, (80, 155, 245), 2),
    ):
        for start, end in edges:
            cv2.line(canvas, tuple(points[start]), tuple(points[end]), color, thickness, cv2.LINE_AA)
    for index, point in enumerate(points):
        color = (245, 245, 245) if index not in {7, 8, 25, 26} else (80, 220, 255)
        cv2.circle(canvas, tuple(point), max(2, size // 120), color, -1, cv2.LINE_AA)

    teeth = float(np.clip(geometry[80], 0.0, 1.0))
    bar_x0, bar_x1 = int(size * 0.12), int(size * 0.88)
    bar_y0, bar_y1 = int(size * 0.78), int(size * 0.825)
    cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y1), (52, 47, 43), -1)
    cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x0 + int((bar_x1 - bar_x0) * teeth), bar_y1), (65, 205, 255), -1)
    cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y1), (125, 115, 105), 1)
    cv2.putText(canvas, f"TEETH SCALAR  {teeth:.3f}", (bar_x0, bar_y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    yaw = np.degrees(np.arctan2(float(pose[0]), float(pose[1])))
    pitch = np.degrees(np.arctan2(float(pose[2]), float(pose[3])))
    roll = np.degrees(np.arctan2(float(pose[4]), float(pose[5])))
    cv2.putText(canvas, "CANONICAL 40-POINT MOUTH", (bar_x0, int(size * 0.90)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 185, 185), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"POSE  Y {yaw:+.1f}  P {pitch:+.1f}  R {roll:+.1f} deg", (bar_x0, int(size * 0.955)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (155, 185, 230), 1, cv2.LINE_AA)
    return canvas


def mask_overlay(gt: np.ndarray, core_path: Path, feather_path: Path, size: int) -> np.ndarray:
    base = cv2.resize(gt, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    core = read_image(core_path, size, grayscale=True) > 127
    feather = read_image(feather_path, size, grayscale=True).astype(np.float32) / 255.0
    ring = np.clip(feather - core.astype(np.float32), 0.0, 1.0)
    output = base.copy()
    yellow = np.asarray((0, 220, 255), dtype=np.float32)
    blue = np.asarray((255, 150, 30), dtype=np.float32)
    output = output * (1.0 - 0.55 * ring[..., None]) + blue * (0.55 * ring[..., None])
    output[core] = output[core] * 0.25 + yellow * 0.75
    return np.uint8(np.clip(output, 0, 255))


def split_compare(gt: np.ndarray, final: np.ndarray, size: int) -> np.ndarray:
    gt = cv2.resize(gt, (size, size), interpolation=cv2.INTER_AREA)
    final = cv2.resize(final, (size, size), interpolation=cv2.INTER_AREA)
    split = size // 2
    output = np.empty_like(gt)
    output[:, :split] = gt[:, :split]
    output[:, split:] = final[:, split:]
    cv2.line(output, (split, 0), (split, size - 1), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(output, "GT", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(output, "FINAL", (split + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def run(command: list[str]) -> None:
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def main() -> None:
    args = parse_args()
    gt_paths = sorted_numbered_paths(args.gt_dir)
    masked_paths = sorted_face_paths(args.masked_dir)
    gfpgan_paths = sorted_numbered_paths(args.gfpgan_dir)
    cleanplate_paths = sorted_numbered_paths(args.cleanplate_dir)
    core_paths = sorted(args.mask_dir.glob("*_core.png"))
    feather_paths = sorted(args.mask_dir.glob("*_feather.png"))
    raw_rois = np.load(args.raw_roi_npy)
    geometries = np.load(args.geometry_npy).astype(np.float32) if args.geometry_npy is not None else None
    poses = np.load(args.pose_npy).astype(np.float32) if args.pose_npy is not None else None
    count = len(gt_paths)
    lengths = {
        "gt": count,
        "masked": len(masked_paths),
        "raw_roi": len(raw_rois),
        "gfpgan": len(gfpgan_paths),
        "cleanplate": len(cleanplate_paths),
        "core": len(core_paths),
        "feather": len(feather_paths),
    }
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Stage frame-count mismatch: {lengths}")
    if (geometries is None) != (poses is None):
        raise ValueError("--geometry-npy and --pose-npy must be provided together")
    if geometries is not None and (geometries.shape != (count, 81) or poses.shape != (count, 6)):
        raise ValueError(f"Expected geometry/pose {(count, 81)}/{(count, 6)}, got {geometries.shape}/{poses.shape}")
    geometry_center, geometry_draw_scale = geometry_scale(geometries, args.tile_size) if geometries is not None else (None, None)

    face_ai_frames = read_video(args.face_ai_video, count, args.tile_size)
    final_frames = read_video(args.final_video, count, args.tile_size)
    columns, rows = (3, 3) if args.layout == "3x3" else (4, 2)
    output_width = args.tile_size * columns
    output_height = (args.tile_size + args.header_height) * rows
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="inference_grid_", dir=args.output.parent) as temp_text:
        temp = Path(temp_text)
        silent = temp / "grid_silent.mp4"
        writer = cv2.VideoWriter(
            str(silent),
            cv2.VideoWriter_fourcc(*"mp4v"),
            args.fps,
            (output_width, output_height),
        )
        if not writer.isOpened():
            raise RuntimeError("Could not open temporary grid video writer")

        for index in tqdm(range(count), desc="Render inference grid"):
            gt = read_image(gt_paths[index], args.tile_size)
            masked = read_image(masked_paths[index], args.tile_size)
            gfpgan = read_image(gfpgan_paths[index], args.tile_size)
            cleanplate = read_image(cleanplate_paths[index], args.tile_size)
            final = final_frames[index]
            stages = [
                tile(gt, "GT REFERENCE", index, args.tile_size, args.header_height),
                tile(
                    geometry_tile(geometries[index], poses[index], geometry_center, geometry_draw_scale, args.tile_size),
                    "GEOMETRY81 + POSE6",
                    index,
                    args.tile_size,
                    args.header_height,
                ) if geometries is not None else tile(masked, "MASKED INPUT", index, args.tile_size, args.header_height),
                tile(raw_roi_tile(raw_rois[index], args.tile_size), "RAW ROI DRAFT", index, args.tile_size, args.header_height),
                tile(face_ai_frames[index], "FACE AI BLENDER", index, args.tile_size, args.header_height),
                tile(gfpgan, "GFPGAN MOUTH", index, args.tile_size, args.header_height),
                tile(cleanplate, "CLEAN PLATE", index, args.tile_size, args.header_height),
                tile(mask_overlay(gt, core_paths[index], feather_paths[index], args.tile_size), "CORE + FEATHER", index, args.tile_size, args.header_height),
                tile(final, "FINAL GENERATED", index, args.tile_size, args.header_height),
            ]
            if args.layout == "3x3":
                stages.append(tile(split_compare(gt, final, args.tile_size), "GT | FINAL", index, args.tile_size, args.header_height))
            grid_rows = [np.hstack(stages[row * columns : row * columns + columns]) for row in range(rows)]
            writer.write(np.vstack(grid_rows))
        writer.release()

        command = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(silent),
        ]
        if args.audio is not None:
            command += ["-i", str(args.audio), "-map", "0:v:0", "-map", "1:a:0"]
        command += [
            "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf),
            "-pix_fmt", "yuv420p",
        ]
        if args.audio is not None:
            command += ["-c:a", "aac", "-b:a", "192k"]
        command += ["-movflags", "+faststart", str(args.output)]
        run(command)

    print(f"frames={count}")
    print(f"resolution={output_width}x{output_height}")
    print(f"output={args.output.resolve()}")


if __name__ == "__main__":
    main()
