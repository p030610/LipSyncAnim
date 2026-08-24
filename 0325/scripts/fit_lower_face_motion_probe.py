from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator.geometry import (  # noqa: E402
    LOWER_FACE_INDICES,
    project_lower_face_to_image,
)
from lower_face_generator.motion_representation import (  # noqa: E402
    FLESH_REGIONAL_LOCAL_INDICES,
    JAW_REGIONAL_LOCAL_INDICES,
    REGIONAL_LOCAL_INDICES,
    explicit_motion_state,
    fit_geometry_ridge,
    fit_regional_pca,
    inject_regional_delta,
    neutral_lower_face,
    regional_delta,
)
from lower_face_generator.preprocess import transform_points  # noqa: E402


DEFAULT_TRAIN = (
    "AdamKinzinger0_0",
    "AdamSchiff_0",
    "AlexandriaOcasioCortez_0",
    "AndyKim_0",
    "BarackObama_0",
)
DEFAULT_VAL = (
    "AnnMarieBuerkle_0",
    "DanKildee1_0",
    "JohnKasich3_0",
    "MarkWarner_0",
    "MittRomney_0",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit and evaluate the lower-face regional motion representation.")
    parser.add_argument("--data-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\lower_face_v1"))
    parser.add_argument("--frontal-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\roi_metadata_frontal2d_v2"))
    parser.add_argument("--train-clips", default=",".join(DEFAULT_TRAIN))
    parser.add_argument("--val-clips", default=",".join(DEFAULT_VAL))
    parser.add_argument("--components", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1e-2)
    parser.add_argument("--qa-stride", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "0325" / "runs" / "lower_face_motion_probe_v1")
    return parser.parse_args()


def geometry81_path(root: Path, clip: str) -> Path:
    identity = clip.rsplit("_", 1)[0]
    return root / f"{identity}_roi" / clip / "geometry81.npy"


def load_clip(args: argparse.Namespace, clip: str) -> dict[str, np.ndarray | Path]:
    root = args.data_root / clip
    geometry = np.load(root / "lower_face_geometry_xyz.npy").astype(np.float32)
    projection = np.load(root / "lower_face_projection19.npy").astype(np.float32)
    direct_crop = np.load(root / "lower_face_landmarks_crop.npy").astype(np.float32)
    face_to_crop = np.load(root / "face_to_crop_affine.npy").astype(np.float32)
    geometry81 = np.load(geometry81_path(args.frontal_root, clip), mmap_mode="r")[: len(geometry)].astype(np.float32)
    neutral, neutral_frames = neutral_lower_face(geometry, geometry81)
    return {
        "root": root,
        "geometry": geometry,
        "projection": projection,
        "direct_crop": direct_crop,
        "face_to_crop": face_to_crop,
        "geometry81": geometry81,
        "neutral": neutral,
        "neutral_frames": neutral_frames,
        "delta": regional_delta(geometry, neutral),
    }


def project_sequence(points: np.ndarray, projections: np.ndarray, affine: np.ndarray) -> np.ndarray:
    frames = []
    for frame_points, projection in zip(points, projections):
        face = project_lower_face_to_image(frame_points, projection)
        frames.append(transform_points(face, affine))
    return np.stack(frames).astype(np.float32)


def region_rmse(
    predicted: np.ndarray,
    target: np.ndarray,
    indices: np.ndarray = REGIONAL_LOCAL_INDICES,
) -> np.ndarray:
    error = predicted[:, indices] - target[:, indices]
    return np.sqrt(np.mean(error ** 2, axis=(1, 2)))


def draw_points(image: np.ndarray, points: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    result = image.copy()
    for x, y in np.rint(points[REGIONAL_LOCAL_INDICES]).astype(np.int32):
        if 0 <= x < result.shape[1] and 0 <= y < result.shape[0]:
            cv2.circle(result, (int(x), int(y)), 2, color, -1, cv2.LINE_AA)
    return result


def label(image: np.ndarray, text: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 28), (12, 12, 12), -1)
    cv2.putText(result, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 245), 1, cv2.LINE_AA)
    return result


class Writer:
    def __init__(self, path: Path, fps: float = 5.0) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "640x512", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("QA ffmpeg failed")


def metrics(values: np.ndarray) -> dict[str, float]:
    return {
        "mean_px": float(np.mean(values)),
        "p50_px": float(np.quantile(values, 0.50)),
        "p95_px": float(np.quantile(values, 0.95)),
        "max_px": float(np.max(values)),
    }


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_ids = [value.strip() for value in args.train_clips.split(",") if value.strip()]
    val_ids = [value.strip() for value in args.val_clips.split(",") if value.strip()]
    train = {clip: load_clip(args, clip) for clip in train_ids}
    val = {clip: load_clip(args, clip) for clip in val_ids}
    train_delta = np.concatenate([value["delta"] for value in train.values()])
    train_geometry81 = np.concatenate([value["geometry81"] for value in train.values()])
    pca = fit_regional_pca(train_delta, args.components)
    ridge = fit_geometry_ridge(train_geometry81, train_delta, args.ridge)
    np.savez(
        args.out_dir / "lower_face_motion_probe_v1.npz",
        pca_mean=pca.mean,
        pca_components=pca.components,
        pca_explained_variance_ratio=pca.explained_variance_ratio,
        ridge_input_mean=ridge.input_mean,
        ridge_input_scale=ridge.input_scale,
        ridge_weights=ridge.weights,
        regional_local_indices=REGIONAL_LOCAL_INDICES,
        regional_landmark_ids=np.asarray([LOWER_FACE_INDICES[index] for index in REGIONAL_LOCAL_INDICES], dtype=np.int32),
    )

    def save_state(data: dict[str, np.ndarray | Path]) -> None:
        coefficients = pca.encode(data["delta"])
        state = explicit_motion_state(
            data["geometry"], data["geometry81"], data["neutral"]
        )
        np.savez(
            data["root"] / "lower_face_motion_state_v1.npz",
            neutral_xyz=data["neutral"],
            neutral_frames=data["neutral_frames"],
            regional_pca_coefficients=coefficients,
            **state,
        )

    for data in train.values():
        save_state(data)

    reports = []
    for clip, data in val.items():
        delta = data["delta"]
        coefficients = pca.encode(delta)
        pca_delta = pca.decode(coefficients)
        ridge_delta = ridge.predict(data["geometry81"])
        zero_delta = np.zeros_like(delta)
        variants = {
            "pca": pca_delta,
            "geometry81_only": ridge_delta,
            "zero_motion": zero_delta,
        }
        projected = {}
        errors = {}
        for name, prediction in variants.items():
            points = inject_regional_delta(data["neutral"], prediction)
            projected[name] = project_sequence(points, data["projection"], data["face_to_crop"])
            errors[name] = region_rmse(projected[name], data["direct_crop"])
        save_state(data)
        writer = Writer(args.out_dir / f"{clip}_motion_probe_qa_h264.mp4")
        qa_frames = []
        try:
            for index in range(0, len(data["geometry"]), max(args.qa_stride, 1)):
                crop = cv2.imread(str(data["root"] / "crops" / f"{clip}_f{index:06d}.jpg"), cv2.IMREAD_COLOR)
                panels = [
                    label(draw_points(crop, data["direct_crop"][index], (60, 220, 60)), "GT REGIONAL MOTION"),
                    label(draw_points(crop, projected["pca"][index], (40, 140, 255)), f"PCA-{args.components} / {errors['pca'][index]:.2f}px"),
                    label(draw_points(crop, projected["geometry81_only"][index], (220, 80, 220)), f"GEOMETRY81 ONLY / {errors['geometry81_only'][index]:.2f}px"),
                    label(draw_points(crop, projected["zero_motion"][index], (255, 150, 40)), f"ZERO MOTION / {errors['zero_motion'][index]:.2f}px"),
                ]
                grid = np.concatenate([np.concatenate(panels[:2], axis=1), np.concatenate(panels[2:], axis=1)], axis=0)
                writer.write(grid)
                qa_frames.append(grid)
        finally:
            writer.close()
        if qa_frames:
            picks = np.linspace(0, len(qa_frames) - 1, min(4, len(qa_frames))).round().astype(int)
            cv2.imwrite(str(args.out_dir / f"{clip}_motion_probe_qa_sheet.jpg"), np.concatenate([qa_frames[index] for index in picks], axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        reports.append({
            "clip_id": clip,
            "frames": len(data["geometry"]),
            "pca": metrics(errors["pca"]),
            "geometry81_only": metrics(errors["geometry81_only"]),
            "zero_motion": metrics(errors["zero_motion"]),
            "regional_breakdown": {
                name: {
                    "jaw": metrics(region_rmse(projected[name], data["direct_crop"], JAW_REGIONAL_LOCAL_INDICES)),
                    "flesh": metrics(region_rmse(projected[name], data["direct_crop"], FLESH_REGIONAL_LOCAL_INDICES)),
                }
                for name in variants
            },
        })

    summary = {
        "stage": "lower_face_motion_representation_probe_v1",
        "train_clips": train_ids,
        "validation_clips": val_ids,
        "train_frames": int(sum(len(value["geometry"]) for value in train.values())),
        "validation_frames": int(sum(len(value["geometry"]) for value in val.values())),
        "regional_points": int(len(REGIONAL_LOCAL_INDICES)),
        "pca_components": int(len(pca.components)),
        "pca_explained_variance": float(pca.explained_variance_ratio.sum()),
        "clips": reports,
        "gate": {
            "pca_beats_zero_all_clips": all(report["pca"]["mean_px"] < report["zero_motion"]["mean_px"] for report in reports),
            "pca_beats_geometry81_all_clips": all(report["pca"]["mean_px"] < report["geometry81_only"]["mean_px"] for report in reports),
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
