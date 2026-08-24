from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .blending import blend_with_mask
from .color import TemporalBoundaryColorMatcher
from .inpainting import inpaint_original_mouth
from .masks import (
    bbox_gate,
    build_feather_alpha,
    build_roi_core_from_masked_frame,
    dilate_binary_mask,
    inner_boundary_ring,
    resample_paths,
    soften_binary_mask,
    sorted_masked_paths,
)
from .parsing import DEFAULT_FACEXFORMER_ROOT, build_face_parser, parse_lip_masks
from .restoration import PROJECT_ROOT, build_gfpgan, restore_frame_gfpgan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply GFPGAN restoration prior inside a LipSyncAnim ROI mask and blend it back to the original face crop."
    )
    parser.add_argument("--input", required=True, help="Input video, usually face_ai_blender raw face output.")
    parser.add_argument("--output", required=True, help="Output restored video path.")
    parser.add_argument(
        "--background",
        default="",
        help="Optional original/background face-crop video. When omitted, the input video itself is used as the background.",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help="Directory containing GFPGANv1.3.pth. Defaults to 0325/checkpoints/postprocess or repo checkpoints.",
    )
    parser.add_argument("--face-root", required=True, help="LipSyncAnim masked_landmark_out root.")
    parser.add_argument("--video-id", required=True, help="Video id under --face-root.")
    parser.add_argument(
        "--mask-base",
        choices=["roi", "hole", "union", "intersection"],
        default="roi",
        help="ROI mask source. roi uses the full tight rectangle; hole uses the dark masked region.",
    )
    parser.add_argument("--roi-bbox-expand", type=float, default=1.0, help="Expansion for the LipSyncAnim mouth-hole ROI bbox.")
    parser.add_argument("--roi-mask-top-trim", type=float, default=0.0, help="Fraction of the ROI bbox to trim from the top.")
    parser.add_argument("--strength", type=float, default=1.0, help="Blend strength inside the selected mask.")
    parser.add_argument("--mask-dilate", type=int, default=0, help="Legacy core dilation kernel size. 0 disables dilation.")
    parser.add_argument("--mask-blur", type=int, default=13, help="Legacy blur size; also provides the default feather radius.")
    parser.add_argument("--feather-radius", type=int, default=-1, help="Outer-only final feather radius. -1 uses mask-blur // 2.")
    parser.add_argument("--laplacian-levels", type=int, default=5, help="Pyramid levels for masked blending.")
    parser.add_argument(
        "--restore-mask",
        choices=["lip", "core"],
        default="lip",
        help="Use generated lip parsing or the full replacement core to select GFPGAN detail.",
    )
    parser.add_argument("--parser-backend", choices=("facexformer", "parsenet"), default="facexformer")
    parser.add_argument("--parsing-checkpoint", type=Path, default=None, help="Face parser checkpoint override.")
    parser.add_argument("--facexformer-root", type=Path, default=DEFAULT_FACEXFORMER_ROOT)
    parser.add_argument("--lip-clip-expand", type=float, default=1.25, help="Restrict parsed lips to this expansion of the base ROI bbox.")
    parser.add_argument("--lip-mask-dilate", type=int, default=2, help="Generated-lip restoration mask dilation radius.")
    parser.add_argument("--lip-mask-blur", type=int, default=3, help="Generated-lip restoration mask blur radius.")
    parser.add_argument("--lip-core-dilate", type=int, default=2, help="Dilation radius before adding parsed lips to the opaque core.")
    parser.add_argument("--color-match", choices=["none", "lab"], default="lab", help="Boundary color matching mode.")
    parser.add_argument("--color-match-strength", type=float, default=0.85, help="Lab correction strength on perioral skin.")
    parser.add_argument("--mouth-color-match-strength", type=float, default=0.15, help="Fraction of Lab correction retained on lips/mouth.")
    parser.add_argument("--color-match-ring", type=int, default=5, help="Inner core boundary width used to estimate color.")
    parser.add_argument("--color-match-ema", type=float, default=0.90, help="Temporal EMA for Lab gain and offset.")
    parser.add_argument(
        "--final-composite",
        choices=["cleanplate", "rectangle"],
        default="cleanplate",
        help="Insert only generated lips onto an inpainted original mouth, or retain the legacy rectangular source.",
    )
    parser.add_argument("--inpaint-method", choices=["telea", "ns"], default="telea", help="Original-mouth clean-plate method.")
    parser.add_argument("--inpaint-radius", type=float, default=7.0, help="OpenCV clean-plate inpainting radius.")
    parser.add_argument("--erase-mask-dilate", type=int, default=5, help="Original-lip erase-mask dilation radius.")
    parser.add_argument("--insert-mask-dilate", type=int, default=2, help="Generated-lip final insertion dilation radius.")
    parser.add_argument("--insert-mask-blur", type=int, default=2, help="Generated-lip final insertion blur radius.")
    parser.add_argument(
        "--blend-method",
        choices=["alpha", "laplacian", "poisson", "laplacian_poisson"],
        default="laplacian",
        help="How to blend restored mouth content into raw/background frames.",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit for smoke tests.")
    parser.add_argument("--crf", type=int, default=18, help="x264 CRF for the final output.")
    parser.add_argument("--preset", default="medium", help="x264 preset for the final output.")
    parser.add_argument("--audio-bitrate", default="192k", help="AAC bitrate when input audio exists.")
    parser.add_argument("--keep-frames", action="store_true", help="Keep PNG frames next to the output for debugging.")
    parser.add_argument("--debug-mask-dir", type=Path, default=None, help="Optional directory for restore/core/feather debug masks.")
    return parser.parse_args()


def run_ffmpeg(command: list[str]) -> None:
    proc = subprocess.run(command, cwd=str(PROJECT_ROOT), text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "ffmpeg failed\n"
            f"command: {' '.join(command)}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )


def encode_video(frames_dir: Path, input_video: Path, output_video: Path, fps: float, crf: int, preset: str, audio_bitrate: str) -> None:
    silent_video = output_video.with_name(output_video.stem + "_silent_tmp.mp4")
    run_ffmpeg(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            f"{fps:.8f}",
            "-i",
            str(frames_dir / "%08d.png"),
            "-c:v",
            "libx264",
            "-crf",
            str(int(crf)),
            "-preset",
            preset,
            "-pix_fmt",
            "yuv420p",
            str(silent_video),
        ]
    )
    run_ffmpeg(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(silent_video),
            "-i",
            str(input_video),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            audio_bitrate,
            "-shortest",
            str(output_video),
        ]
    )
    silent_video.unlink(missing_ok=True)


def read_background_frame(background_capture: cv2.VideoCapture | None, fallback: np.ndarray, last_background: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    if background_capture is None:
        return fallback, last_background

    ok, frame = background_capture.read()
    if ok:
        last_background = frame
        return frame, last_background
    if last_background is not None:
        return last_background, last_background
    return fallback, last_background


def main() -> None:
    args = parse_args()
    input_video = Path(args.input).resolve()
    background_video = Path(args.background).resolve() if args.background else None
    output_video = Path(args.output).resolve()
    face_root = Path(args.face_root).resolve()

    if not input_video.exists():
        raise FileNotFoundError(input_video)
    if background_video is not None and not background_video.exists():
        raise FileNotFoundError(background_video)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    gfpgan = build_gfpgan(args.checkpoint_root)
    lip_parser = None
    if args.restore_mask == "lip" or args.final_composite == "cleanplate":
        lip_parser = build_face_parser(
            args.parser_backend,
            args.parsing_checkpoint,
            facexformer_root=args.facexformer_root,
        )
    color_matcher = TemporalBoundaryColorMatcher(
        strength=args.color_match_strength,
        mouth_strength=args.mouth_color_match_strength,
        ema=args.color_match_ema,
    )
    feather_radius = int(args.feather_radius)
    if feather_radius < 0:
        feather_radius = max(0, int(args.mask_blur) // 2)
    debug_mask_dir = args.debug_mask_dir.resolve() if args.debug_mask_dir is not None else None
    if debug_mask_dir is not None:
        debug_mask_dir.mkdir(parents=True, exist_ok=True)
        debug_background_dir = debug_mask_dir / "background"
        debug_original_lip_dir = debug_mask_dir / "original_lip"
        debug_erase_dir = debug_mask_dir / "erase_mask"
        debug_cleanplate_dir = debug_mask_dir / "cleanplate"
        debug_generated_source_dir = debug_mask_dir / "generated_source"
        for directory in (
            debug_background_dir,
            debug_original_lip_dir,
            debug_erase_dir,
            debug_cleanplate_dir,
            debug_generated_source_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {input_video}")
    background_capture = None
    if background_video is not None:
        background_capture = cv2.VideoCapture(str(background_video))
        if not background_capture.isOpened():
            raise RuntimeError(f"Failed to open background video: {background_video}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total = frame_count
    if args.max_frames and args.max_frames > 0:
        total = min(total if total > 0 else args.max_frames, args.max_frames)

    masked_paths = sorted_masked_paths(face_root, args.video_id)
    if frame_count > 0:
        masked_paths = resample_paths(masked_paths, frame_count)

    if args.keep_frames:
        frames_dir = output_video.with_suffix("")
        frames_dir.mkdir(parents=True, exist_ok=True)
        temp_context = None
    else:
        temp_context = tempfile.TemporaryDirectory(prefix="lipsync_roi_restoration_")
        frames_dir = Path(temp_context.name)

    print(f"[Info] input={input_video}")
    if background_video is not None:
        print(f"[Info] background={background_video}")
    print(f"[Info] output={output_video}")
    print(f"[Info] face_root={face_root} video_id={args.video_id} mask_base={args.mask_base}")
    print(
        f"[Info] restore_mask={args.restore_mask} feather_radius={feather_radius} "
        f"final_composite={args.final_composite} color_match={args.color_match} "
        f"laplacian_levels={args.laplacian_levels}"
    )
    print(f"[Info] frames={frame_count} roi_mask_frames={len(masked_paths)} fps={fps:.6f}")

    index = 0
    last_background: np.ndarray | None = None
    try:
        with tqdm(total=total if total > 0 else None, desc="gfpgan_roi_restore") as progress:
            while True:
                ok, raw_frame = capture.read()
                if not ok:
                    break
                if args.max_frames and args.max_frames > 0 and index >= args.max_frames:
                    break

                background, last_background = read_background_frame(background_capture, raw_frame, last_background)
                if background.shape[:2] != raw_frame.shape[:2]:
                    background = cv2.resize(background, raw_frame.shape[1::-1], interpolation=cv2.INTER_LINEAR)

                masked_path = masked_paths[min(index, len(masked_paths) - 1)]
                masked_frame = cv2.imread(str(masked_path), cv2.IMREAD_COLOR)
                if masked_frame is None:
                    raise FileNotFoundError(masked_path)

                restored = restore_frame_gfpgan(raw_frame, gfpgan)
                base_core, roi_bbox = build_roi_core_from_masked_frame(
                    masked_frame,
                    raw_frame.shape[:2],
                    bbox_expand=args.roi_bbox_expand,
                    top_trim=args.roi_mask_top_trim,
                    mask_base=args.mask_base,
                )
                if int(args.mask_dilate) > 1:
                    base_core = dilate_binary_mask(base_core, max(1, int(args.mask_dilate) // 2))

                lip_gate, _ = bbox_gate(roi_bbox, raw_frame.shape[:2], expand=args.lip_clip_expand)
                generated_lip = np.zeros_like(base_core)
                original_lip = np.zeros_like(base_core)
                if lip_parser is not None:
                    generated_lip, original_lip = parse_lip_masks(
                        [raw_frame, background],
                        lip_parser,
                        clip_gate=lip_gate,
                    )

                if args.restore_mask == "lip" and float(generated_lip.max()) > 0.5:
                    restore_binary = generated_lip
                else:
                    restore_binary = base_core
                restore_mask = soften_binary_mask(
                    restore_binary,
                    dilate_radius=args.lip_mask_dilate,
                    blur_radius=args.lip_mask_blur,
                )

                generated_source = blend_with_mask(
                    restored,
                    raw_frame,
                    restore_mask,
                    strength=args.strength,
                    laplacian_levels=args.laplacian_levels,
                    method=args.blend_method,
                )

                parsed_union = np.maximum(generated_lip, original_lip)
                parsed_core = dilate_binary_mask(parsed_union, args.lip_core_dilate)
                replacement_core = np.maximum(base_core, parsed_core * lip_gate)
                final_alpha = build_feather_alpha(replacement_core, feather_radius)
                color_sample_mask = np.zeros_like(base_core)
                erase_mask = np.zeros_like(base_core)
                insert_mask = np.zeros_like(base_core)
                clean_plate = background

                if args.final_composite == "cleanplate" and float(generated_lip.max()) > 0.5:
                    if float(original_lip.max()) > 0.5:
                        erase_mask = dilate_binary_mask(original_lip, args.erase_mask_dilate) * lip_gate
                    else:
                        erase_mask = base_core.copy()
                    clean_plate = inpaint_original_mouth(
                        background,
                        erase_mask,
                        radius=args.inpaint_radius,
                        method=args.inpaint_method,
                    )
                    insert_mask = soften_binary_mask(
                        generated_lip,
                        dilate_radius=args.insert_mask_dilate,
                        blur_radius=args.insert_mask_blur,
                    )
                    insert_mask[generated_lip > 0.5] = 1.0
                    blended = blend_with_mask(
                        generated_source,
                        clean_plate,
                        insert_mask,
                        strength=args.strength,
                        laplacian_levels=args.laplacian_levels,
                        method="alpha",
                    )
                else:
                    mouth_exclusion = soften_binary_mask(parsed_union, dilate_radius=2, blur_radius=2)
                    color_sample_mask = inner_boundary_ring(replacement_core, args.color_match_ring)
                    color_sample_mask *= (mouth_exclusion < 0.10).astype(np.float32)
                    if args.color_match == "lab":
                        color_matched_source, _ = color_matcher.apply(
                            generated_source,
                            background,
                            color_sample_mask,
                            mouth_exclusion,
                        )
                    else:
                        color_matched_source = generated_source

                    blended = blend_with_mask(
                        color_matched_source,
                        background,
                        final_alpha,
                        strength=args.strength,
                        laplacian_levels=args.laplacian_levels,
                        method=args.blend_method,
                    )

                if debug_mask_dir is not None:
                    cv2.imwrite(str(debug_mask_dir / f"{index:08d}_restore.png"), np.uint8(restore_mask * 255.0))
                    cv2.imwrite(str(debug_mask_dir / f"{index:08d}_core.png"), np.uint8(replacement_core * 255.0))
                    cv2.imwrite(str(debug_mask_dir / f"{index:08d}_feather.png"), np.uint8(final_alpha * 255.0))
                    cv2.imwrite(str(debug_mask_dir / f"{index:08d}_color_ring.png"), np.uint8(color_sample_mask * 255.0))
                    cv2.imwrite(str(debug_mask_dir / f"{index:08d}_erase.png"), np.uint8(erase_mask * 255.0))
                    cv2.imwrite(str(debug_mask_dir / f"{index:08d}_insert.png"), np.uint8(insert_mask * 255.0))
                    cv2.imwrite(str(debug_background_dir / f"{index:08d}.png"), background)
                    cv2.imwrite(
                        str(debug_original_lip_dir / f"{index:08d}.png"),
                        np.uint8(original_lip * 255.0),
                    )
                    cv2.imwrite(
                        str(debug_erase_dir / f"{index:08d}.png"),
                        np.uint8(erase_mask * 255.0),
                    )
                    cv2.imwrite(str(debug_cleanplate_dir / f"{index:08d}.png"), clean_plate)
                    cv2.imwrite(
                        str(debug_generated_source_dir / f"{index:08d}.png"),
                        generated_source,
                    )

                frame_path = frames_dir / f"{index:08d}.png"
                if not cv2.imwrite(str(frame_path), blended, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise RuntimeError(f"Failed to write frame: {frame_path}")
                index += 1
                progress.update(1)
    finally:
        capture.release()
        if background_capture is not None:
            background_capture.release()

    if index == 0:
        raise RuntimeError("No frames were processed.")

    encode_video(frames_dir, input_video, output_video, fps, args.crf, args.preset, args.audio_bitrate)
    if temp_context is not None:
        temp_context.cleanup()

    print(f"[Done] frames={index} output={output_video}")


if __name__ == "__main__":
    main()
