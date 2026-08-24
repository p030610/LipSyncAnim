from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hdtf_pipeline.frontal2d import (  # noqa: E402
    CanonicalFacePoseEstimator,
    interpolate_rotations,
)
from hdtf_pipeline.metadata import load_manifest  # noqa: E402
from hdtf_pipeline.prepare import (  # noqa: E402
    FaceMeshDetector,
    _face_affine,
    _interpolate_landmarks,
    _stable_face_square,
    _transform_points,
    _warp_face,
)
from lower_face_generator.geometry import LOWER_FACE_INDICES  # noqa: E402
from lower_face_generator.preprocess import (  # noqa: E402
    build_crop_masks,
    fit_stable_lower_face_crop,
    frame_geometry_contract,
    transform_points,
    warp_lower_face,
    write_contract_json,
)


DEFAULT_CLIPS = (
    "AnnMarieBuerkle_0",
    "DanKildee1_0",
    "JohnKasich3_0",
    "MarkWarner_0",
    "MittRomney_0",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the HDTF lower-face v1 pilot contract and QA outputs.")
    parser.add_argument("--manifest", type=Path, default=Path(r"D:\LipSyncAnim_HDTF\metadata\official_clips.jsonl"))
    parser.add_argument("--video-root", type=Path, default=Path(r"D:\LipSyncAnim_HDTF\clips_cfr25"))
    parser.add_argument("--output-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\lower_face_v1"))
    parser.add_argument("--face-landmarker-model", type=Path, default=PROJECT_ROOT / "0325" / "checkpoints" / "mediapipe" / "face_landmarker.task")
    parser.add_argument("--clip-ids", default=",".join(DEFAULT_CLIPS))
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--qa-stride", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summary-out", type=Path, default=PROJECT_ROOT / "0325" / "runs" / "lower_face_v1_pilot" / "summary.json")
    return parser.parse_args()


class H264Writer:
    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.process = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                "-r", f"{fps:.8f}", "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path}")


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 28), (12, 12, 12), -1)
    cv2.putText(result, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def overlay_points(image: np.ndarray, points: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    result = image.copy()
    for x, y in np.rint(points).astype(np.int32):
        if 0 <= x < result.shape[1] and 0 <= y < result.shape[0]:
            cv2.circle(result, (int(x), int(y)), 1, color, -1, cv2.LINE_AA)
    return result


def mask_panel(masks: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([masks["ring"], masks["motion"], masks["core"]], axis=2)


def process_clip(args: argparse.Namespace, clip) -> dict[str, object]:
    video_path = args.video_root / f"{clip.clip_id}.mp4"
    output = args.output_root / clip.clip_id
    marker = output / "_COMPLETE.json"
    if marker.exists() and not args.overwrite:
        return json.loads(marker.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    crop_dir = output / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(video_path)
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    detected: list[np.ndarray | None] = []
    rotations_raw: list[np.ndarray | None] = []
    pose_estimator = CanonicalFacePoseEstimator(args.face_landmarker_model)
    with FaceMeshDetector(args.face_landmarker_model) as detector:
        while args.max_frames <= 0 or len(detected) < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            points = detector.detect(frame)
            detected.append(points)
            rotations_raw.append(None if points is None else pose_estimator.estimate(points))
    capture.release()
    if not detected:
        raise RuntimeError(f"No decoded frames for {clip.clip_id}")

    landmarks, valid, max_missing = _interpolate_landmarks(detected)
    rotations, rotation_valid, max_rotation_missing = interpolate_rotations(rotations_raw)
    face_box = _stable_face_square(landmarks, valid, clip.crop_ratio)
    face_affine = _face_affine(face_box, 512)
    face_landmarks = np.stack([_transform_points(points, face_affine) for points in landmarks])
    crop = fit_stable_lower_face_crop(face_landmarks, valid)
    write_contract_json(output / "contract.json", crop)

    capture = cv2.VideoCapture(str(video_path))
    canonical_values: list[np.ndarray] = []
    projection_values: list[np.ndarray] = []
    direct_face_values: list[np.ndarray] = []
    direct_crop_values: list[np.ndarray] = []
    reprojection_errors: list[float] = []
    coverage_values: list[float] = []
    qa_writer = H264Writer(output / "lower_face_qa_h264.mp4", 640, 512, max(fps / max(args.qa_stride, 1), 1.0))
    qa_frames: list[np.ndarray] = []
    try:
        for index in tqdm(
            range(len(landmarks)), desc=clip.clip_id, disable=args.workers > 1
        ):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Decode stopped at frame {index}")
            face, _ = _warp_face(frame, face_box, 512)
            lower_crop = warp_lower_face(face, crop)
            contract = frame_geometry_contract(landmarks[index], rotations[index], face_affine)
            direct_face = face_landmarks[index, np.asarray(LOWER_FACE_INDICES), :2]
            direct_crop = transform_points(direct_face, crop.face_to_crop)
            projected_face = np.asarray(contract["projected_face_xy"], dtype=np.float32)
            error = float(np.sqrt(np.mean((projected_face - direct_face) ** 2)))
            inside = (
                (direct_crop[:, 0] >= 0) & (direct_crop[:, 0] < crop.output_width)
                & (direct_crop[:, 1] >= 0) & (direct_crop[:, 1] < crop.output_height)
            )
            masks = build_crop_masks(face_landmarks[index, :, :2], crop)
            cv2.imwrite(str(crop_dir / f"{clip.clip_id}_f{index:06d}.jpg"), lower_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            canonical_values.append(np.asarray(contract["canonical_xyz"], dtype=np.float32))
            projection_values.append(np.asarray(contract["projection19"], dtype=np.float32))
            direct_face_values.append(direct_face.astype(np.float32))
            direct_crop_values.append(direct_crop.astype(np.float32))
            reprojection_errors.append(error)
            coverage_values.append(float(inside.mean()))

            if index % max(args.qa_stride, 1) == 0:
                face_view = overlay_points(face, direct_face, (60, 220, 60))
                replay_view = overlay_points(face, projected_face, (40, 80, 255))
                crop_view = overlay_points(lower_crop, direct_crop, (60, 220, 60))
                masks_view = mask_panel(masks)
                top = np.concatenate([cv2.resize(label(face_view, "ALIGNED FACE / DIRECT"), (320, 256)), cv2.resize(label(replay_view, f"PROJECTION19 REPLAY / {error:.4f}px"), (320, 256))], axis=1)
                bottom = np.concatenate([label(crop_view, "STABLE 320x256 LOWER-FACE CROP"), label(masks_view, "MASKS: RING | MOTION | CORE")], axis=1)
                qa = np.concatenate([top, bottom], axis=0)
                qa_writer.write(qa)
                qa_frames.append(qa)
    finally:
        capture.release()
        qa_writer.close()

    np.save(output / "lower_face_geometry_xyz.npy", np.stack(canonical_values))
    np.save(output / "lower_face_projection19.npy", np.stack(projection_values))
    np.save(output / "lower_face_landmarks_face.npy", np.stack(direct_face_values))
    np.save(output / "lower_face_landmarks_crop.npy", np.stack(direct_crop_values))
    np.save(output / "face_landmarks_xy.npy", face_landmarks[:, :, :2].astype(np.float32))
    np.save(output / "face_rotations.npy", rotations.astype(np.float32))
    np.save(output / "face_to_crop_affine.npy", crop.face_to_crop)
    np.save(output / "crop_to_face_affine.npy", crop.crop_to_face)
    if qa_frames:
        indices = np.linspace(0, len(qa_frames) - 1, min(6, len(qa_frames))).round().astype(int)
        sheet = np.concatenate([qa_frames[i] for i in indices], axis=0)
        cv2.imwrite(str(output / "lower_face_qa_sheet.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    report = {
        "stage": "hdtf_lower_face_contract_v1",
        "clip_id": clip.clip_id,
        "frame_count": len(landmarks),
        "fps": fps,
        "landmark_detection_ratio": float(valid.mean()),
        "rotation_detection_ratio": float(rotation_valid.mean()),
        "max_landmark_missing_run": int(max_missing),
        "max_rotation_missing_run": int(max_rotation_missing),
        "reprojection_rmse_mean_px": float(np.mean(reprojection_errors)),
        "reprojection_rmse_p95_px": float(np.quantile(reprojection_errors, 0.95)),
        "reprojection_rmse_max_px": float(np.max(reprojection_errors)),
        "landmark_crop_coverage_mean": float(np.mean(coverage_values)),
        "landmark_crop_coverage_min": float(np.min(coverage_values)),
        "crop": crop.as_dict(),
        "output_dir": str(output),
    }
    marker.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    args = parse_args()
    clips_by_id = {clip.clip_id: clip for clip in load_manifest(args.manifest)}
    requested = [value.strip() for value in args.clip_ids.split(",") if value.strip()]
    unknown = [clip_id for clip_id in requested if clip_id not in clips_by_id]
    if unknown:
        raise KeyError(f"Unknown clips: {unknown}")
    selected = [clips_by_id[clip_id] for clip_id in requested]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            reports = list(executor.map(process_clip, [args] * len(selected), selected))
    else:
        reports = [process_clip(args, clip) for clip in selected]
    summary = {
        "stage": "hdtf_lower_face_contract_v1_pilot",
        "clips": reports,
        "clip_count": len(reports),
        "frame_count": int(sum(int(report["frame_count"]) for report in reports)),
        "gate": {
            "mean_reprojection_below_0_5px": all(float(report["reprojection_rmse_mean_px"]) < 0.5 for report in reports),
            "full_landmark_crop_coverage": all(float(report["landmark_crop_coverage_min"]) >= 1.0 for report in reports),
        },
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
