from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "0325" / "scripts"
for module_root in (SRC_ROOT, SCRIPTS_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from hdtf_pipeline.frontal2d import (  # noqa: E402
    project_frontal2d_to_roi_numpy,
)
from pose_aware_roi_generator.rasterizer import (  # noqa: E402
    INNER_LIP_ORDER,
    OUTER_LIP_ORDER,
)
from run_hdtf_cross_audio_full_pipeline import RawVideoWriter  # noqa: E402
from run_static_portrait_cross_audio_v8 import (  # noqa: E402
    contain_panel,
)


GT_COLOR = (75, 205, 95)
PRED_COLOR = (70, 135, 255)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render GT/predicted frontalized and static-projected geometry "
            "beside an existing static-portrait cross-audio result."
        )
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "static_portrait_real_human_long",
    )
    parser.add_argument(
        "--driver-geometry81",
        type=Path,
        default=Path(
            r"C:\LipSyncAnim_HDTF_ProbeData\processed"
            r"\roi_metadata_frontal2d_v2\DebbieDingell0_roi"
            r"\DebbieDingell0_0\geometry81.npy"
        ),
    )
    parser.add_argument(
        "--driver-video",
        type=Path,
        default=Path(
            r"D:\LipSyncAnim_HDTF\clips_cfr25\DebbieDingell0_0.mp4"
        ),
    )
    parser.add_argument("--driver-frame-start", type=int, default=3900)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--panel-size", type=int, default=320)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def draw_contour(
    panel: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    points_i = np.rint(points).astype(np.int32)
    cv2.polylines(
        panel,
        [points_i[np.asarray(OUTER_LIP_ORDER)]],
        True,
        color,
        thickness,
        cv2.LINE_AA,
    )
    cv2.polylines(
        panel,
        [points_i[np.asarray(INNER_LIP_ORDER)]],
        True,
        color,
        thickness,
        cv2.LINE_AA,
    )


def label(panel: np.ndarray, text: str) -> np.ndarray:
    output = panel.copy()
    cv2.rectangle(
        output,
        (0, 0),
        (output.shape[1], 34),
        (12, 12, 12),
        -1,
    )
    cv2.putText(
        output,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return output


def frontalized_panel(
    geometry81: np.ndarray,
    size: int,
    title: str,
    color: tuple[int, int, int],
) -> np.ndarray:
    panel = np.full((size, size, 3), 18, dtype=np.uint8)
    cv2.line(
        panel,
        (size // 2, 36),
        (size // 2, size - 1),
        (52, 52, 52),
        1,
    )
    cv2.line(
        panel,
        (0, size // 2),
        (size - 1, size // 2),
        (52, 52, 52),
        1,
    )
    canonical = geometry81[:80].reshape(40, 2)
    display = (
        0.5 * (size - 1)
        + canonical * (0.6667 * float(size - 1))
    )
    draw_contour(panel, display, color, 2)
    cv2.putText(
        panel,
        f"teeth={float(geometry81[80]):.3f}",
        (10, size - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        color,
        1,
        cv2.LINE_AA,
    )
    return label(panel, title)


def frontalized_overlay_panel(
    target: np.ndarray,
    prediction: np.ndarray,
    size: int,
) -> np.ndarray:
    panel = np.full((size, size, 3), 18, dtype=np.uint8)
    scale = 0.6667 * float(size - 1)
    center = 0.5 * (size - 1)
    target_points = center + target[:80].reshape(40, 2) * scale
    predicted_points = center + prediction[:80].reshape(40, 2) * scale
    draw_contour(panel, target_points, GT_COLOR, 3)
    draw_contour(panel, predicted_points, PRED_COLOR, 2)
    cv2.putText(
        panel,
        "green: GT   orange: predicted",
        (10, size - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    return label(panel, "FRONTALIZED GT / PRED OVERLAY")


def projected_panel(
    source_roi: np.ndarray,
    geometry81: np.ndarray,
    projection63: np.ndarray,
    size: int,
    title: str,
    color: tuple[int, int, int],
) -> np.ndarray:
    panel = cv2.resize(
        source_roi,
        (size, size),
        interpolation=cv2.INTER_LANCZOS4,
    )
    projected = project_frontal2d_to_roi_numpy(
        geometry81[:80].reshape(40, 2),
        projection63,
    )
    projected *= size / float(source_roi.shape[1])
    draw_contour(panel, projected, color, 2)
    return label(panel, title)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    predicted_path = (
        run_dir / "inputs" / "audio_predicted_geometry81.npy"
    )
    projection_path = run_dir / "inputs" / "static_projection63.npy"
    source_path = run_dir / "inputs" / "source_portrait.jpg"
    source_roi_path = run_dir / "inputs" / "source_mouth_roi.jpg"
    audio_path = run_dir / "inputs" / "real_human_driver_audio.wav"
    final_path = (
        run_dir / "outputs" / "static_portrait_final_h264_aac.mp4"
    )
    required = [
        predicted_path,
        projection_path,
        source_path,
        source_roi_path,
        audio_path,
        final_path,
        args.driver_geometry81,
        args.driver_video,
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    predicted = np.load(predicted_path).astype(np.float32)
    projection = np.load(projection_path).astype(np.float32)
    driver_all = np.load(
        args.driver_geometry81,
        mmap_mode="r",
    )
    frame_count = min(len(predicted), len(projection))
    driver_stop = args.driver_frame_start + frame_count
    if driver_stop > len(driver_all):
        raise ValueError(
            f"GT window ends at {driver_stop}, but GT has "
            f"{len(driver_all)} frames"
        )
    target = np.asarray(
        driver_all[args.driver_frame_start : driver_stop],
        dtype=np.float32,
    )

    source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    source_roi = cv2.imread(str(source_roi_path), cv2.IMREAD_COLOR)
    if source is None or source_roi is None:
        raise RuntimeError("Could not decode static source images")

    final_capture = cv2.VideoCapture(str(final_path))
    driver_capture = cv2.VideoCapture(str(args.driver_video))
    if not final_capture.isOpened() or not driver_capture.isOpened():
        raise RuntimeError("Could not open final or driver video")
    driver_capture.set(
        cv2.CAP_PROP_POS_FRAMES,
        args.driver_frame_start,
    )

    output = (
        args.output.resolve()
        if args.output is not None
        else run_dir
        / "outputs"
        / "static_full_gt_pred_geometry_4x2_h264_aac.mp4"
    )
    size = args.panel_size
    writer = RawVideoWriter(
        output,
        size * 4,
        size * 2,
        args.fps,
        args.crf,
        audio_path,
    )
    try:
        for index in tqdm(range(frame_count), desc="render_gt_pred_review"):
            final_ok, final_frame = final_capture.read()
            driver_ok, driver_frame = driver_capture.read()
            if not final_ok or not driver_ok:
                raise RuntimeError(
                    f"Video decode stopped at output frame {index}"
                )
            static_view = contain_panel(
                source,
                size,
                size,
                "STATIC ANIMATION SOURCE",
            )
            final_view = contain_panel(
                final_frame,
                size,
                size,
                "GENERATED FINAL",
            )
            driver_view = contain_panel(
                driver_frame,
                size,
                size,
                "REAL-HUMAN AUDIO / GT",
            )
            overlay_view = frontalized_overlay_panel(
                target[index],
                predicted[index],
                size,
            )
            gt_frontal = frontalized_panel(
                target[index],
                size,
                "GT FRONTALIZED GEOMETRY81",
                GT_COLOR,
            )
            pred_frontal = frontalized_panel(
                predicted[index],
                size,
                "PRED FRONTALIZED GEOMETRY81",
                PRED_COLOR,
            )
            gt_projected = projected_panel(
                source_roi,
                target[index],
                projection[index],
                size,
                "GT -> STATIC PROJECTION63",
                GT_COLOR,
            )
            pred_projected = projected_panel(
                source_roi,
                predicted[index],
                projection[index],
                size,
                "PRED -> STATIC PROJECTION63",
                PRED_COLOR,
            )
            sheet = np.concatenate(
                [
                    np.concatenate(
                        [
                            static_view,
                            final_view,
                            driver_view,
                            overlay_view,
                        ],
                        axis=1,
                    ),
                    np.concatenate(
                        [
                            gt_frontal,
                            pred_frontal,
                            gt_projected,
                            pred_projected,
                        ],
                        axis=1,
                    ),
                ],
                axis=0,
            )
            writer.write(sheet)
    finally:
        final_capture.release()
        driver_capture.release()
        writer.close()
    print(output)


if __name__ == "__main__":
    main()
