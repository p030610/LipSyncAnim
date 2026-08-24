from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = PROJECT_ROOT / "0325" / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from run_hdtf_cross_audio_full_pipeline import (  # noqa: E402
    RawVideoWriter,
    add_label,
    boundary_match_roi,
    face_frame_path,
    legacy_metadata_dir,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Composite V8 decoder synthesis once onto a ProPainter mouth-erased "
            "HDTF clean plate, without GFPGAN."
        )
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cleanplate-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\LipSyncAnim_HDTF"))
    parser.add_argument(
        "--probe-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--crf", type=int, default=14)
    return parser.parse_args()


def overlay_mask(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = frame.copy()
    selected = mask > 0
    tint = np.zeros_like(result)
    tint[:] = (0, 165, 255)
    result[selected] = cv2.addWeighted(
        result[selected], 0.45, tint[selected], 0.55, 0.0
    )
    contours, _ = cv2.findContours(
        selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(result, contours, -1, (0, 165, 255), 1, cv2.LINE_AA)
    return result


def roi_panel(roi: np.ndarray, size: int = 512) -> np.ndarray:
    canvas = cv2.resize(roi, (size, size), interpolation=cv2.INTER_NEAREST)
    return add_label(canvas, "V8 SYNTHESIS_RGB / ALPHA BEFORE COMPOSITE")


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    summary = json.loads(
        (run_dir / "cross_audio_full_pipeline_summary.json").read_text(
            encoding="utf-8"
        )
    )
    source_clip = str(summary["source_clip"])
    source_start = int(summary["source_frame_start"])
    frame_count = int(summary["frames"])
    synthesis = np.load(run_dir / "roi_render" / "synthesis_rgb.npy", mmap_mode="r")
    replace_alpha = np.load(
        run_dir / "roi_render" / "replace_alpha.npy", mmap_mode="r"
    )
    if len(synthesis) != frame_count or len(replace_alpha) != frame_count:
        raise ValueError("ROI diagnostics do not match the run frame count")

    cleanplate_paths = sorted(args.cleanplate_dir.resolve().glob("*.png"))
    mask_paths = sorted(args.mask_dir.resolve().glob("*.png"))
    if len(cleanplate_paths) != frame_count or len(mask_paths) != frame_count:
        raise ValueError(
            f"Expected {frame_count} clean plates and masks, got "
            f"{len(cleanplate_paths)} and {len(mask_paths)}"
        )
    lip_rois = np.load(
        legacy_metadata_dir(args.probe_root, source_clip) / "lip_rois.npy",
        mmap_mode="r",
    )
    audio = run_dir / "inputs" / "driver_audio_segment.wav"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    final_path = output_dir / "cross_audio_propainter_cleanplate_final_h264.mp4"
    review_path = output_dir / "cross_audio_propainter_process_2x2_h264.mp4"
    final_writer = RawVideoWriter(final_path, 512, 512, args.fps, args.crf, audio)
    review_writer = RawVideoWriter(
        review_path, 1024, 1024, args.fps, args.crf, audio
    )
    color_delta: np.ndarray | None = None
    previews = {0, frame_count // 2, frame_count - 1}
    try:
        for index in tqdm(range(frame_count), desc="ProPainter cleanplate composite"):
            source_index = source_start + index
            original = cv2.imread(
                str(face_frame_path(args.data_root, source_clip, source_index)),
                cv2.IMREAD_COLOR,
            )
            cleanplate = cv2.imread(str(cleanplate_paths[index]), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_paths[index]), cv2.IMREAD_GRAYSCALE)
            if original is None or cleanplate is None or mask is None:
                raise FileNotFoundError("Could not read a source, cleanplate, or mask frame")
            original = cv2.resize(original, (512, 512), interpolation=cv2.INTER_LANCZOS4)
            cleanplate = cv2.resize(
                cleanplate, (512, 512), interpolation=cv2.INTER_LANCZOS4
            )
            mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)

            x, y, width, height = (int(value) for value in lip_rois[source_index])
            x = int(np.clip(x, 0, 511))
            y = int(np.clip(y, 0, 511))
            width = int(np.clip(width, 1, 512 - x))
            height = int(np.clip(height, 1, 512 - y))
            generated_roi = cv2.cvtColor(
                np.uint8(np.clip(synthesis[index], 0.0, 1.0) * 255.0 + 0.5),
                cv2.COLOR_RGB2BGR,
            )
            alpha_roi = np.asarray(replace_alpha[index, ..., 0], dtype=np.float32)
            cleanplate_roi = cv2.resize(
                cleanplate[y : y + height, x : x + width],
                generated_roi.shape[1::-1],
                interpolation=cv2.INTER_LANCZOS4,
            )
            generated_roi, color_delta = boundary_match_roi(
                generated_roi, cleanplate_roi, alpha_roi, color_delta
            )
            generated_fit = cv2.resize(
                generated_roi, (width, height), interpolation=cv2.INTER_LANCZOS4
            )
            alpha_fit = cv2.resize(
                alpha_roi, (width, height), interpolation=cv2.INTER_LINEAR
            )
            alpha_fit = np.clip(alpha_fit, 0.0, 1.0)[..., None]
            final = cleanplate.copy()
            background = final[y : y + height, x : x + width].astype(np.float32)
            composite = generated_fit.astype(np.float32) * alpha_fit + background * (
                1.0 - alpha_fit
            )
            final[y : y + height, x : x + width] = np.uint8(
                np.clip(composite, 0, 255) + 0.5
            )

            final_writer.write(final)
            review = np.concatenate(
                [
                    np.concatenate(
                        [
                            add_label(original, "SOURCE FACE"),
                            add_label(overlay_mask(original, mask), "REQUESTED UNION MASK"),
                        ],
                        axis=1,
                    ),
                    np.concatenate(
                        [
                            add_label(cleanplate, "PROPAINTER CLEAN PLATE"),
                            add_label(final, "SYNTHESIS + ONE-PASS ALPHA + LAB"),
                        ],
                        axis=1,
                    ),
                ],
                axis=0,
            )
            review_writer.write(review)
            if index in previews:
                cv2.imwrite(
                    str(output_dir / f"preview_f{index:04d}.jpg"),
                    review,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
    finally:
        final_writer.close()
        review_writer.close()

    result = {
        "source_run": str(run_dir),
        "source_clip": source_clip,
        "source_frame_start": source_start,
        "frames": frame_count,
        "cleanplate": "ProPainter requested-union mouth erasure",
        "generated_source": "V8 synthesis_rgb before internal alpha composite",
        "composite": "boundary Lab matching + one-pass replace_alpha",
        "gfpgan_enabled": False,
        "final": str(final_path),
        "review": str(review_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
