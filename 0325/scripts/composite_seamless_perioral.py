from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from lipsync_postprocess.blending import blend_with_mask
from lipsync_postprocess.mouth_removal_diagnostic import detect_mediapipe_lip_hulls
from lipsync_postprocess.parsing import build_face_parser, parse_lip_masks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Composite an opaque generated mouth core with a matched perioral ring.")
    parser.add_argument("--original-dir", type=Path, required=True)
    parser.add_argument("--cleanplate-dir", type=Path, required=True)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--baseline-label", default="Previous intersection")
    parser.add_argument("--extracted-mask-dir", type=Path, required=True)
    parser.add_argument(
        "--original-mouth-mask-dir",
        type=Path,
        default=None,
        help="Optional original-mouth erase masks; original high frequency is never sampled inside them.",
    )
    parser.add_argument("--roi-mask-dir", type=Path, required=True)
    parser.add_argument("--roi-mask-pattern", default="*_core.png")
    parser.add_argument("--nose-mask-dir", type=Path, required=True)
    parser.add_argument("--precomputed-core-dir", type=Path, default=None)
    parser.add_argument("--precomputed-support-dir", type=Path, default=None)
    parser.add_argument("--precomputed-alpha-dir", type=Path, default=None)
    parser.add_argument("--face-landmarker", type=Path, required=True)
    parser.add_argument("--parsing-checkpoint", type=Path, required=True)
    parser.add_argument("--facexformer-root", type=Path, default=Path("0325/vendor/facexformer"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--video-id", default="P1_1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--core-erode", type=int, default=1)
    parser.add_argument(
        "--lip-protect-dilate",
        type=int,
        default=0,
        help="Protect this many pixels outside the generated lip mask from ring matching.",
    )
    parser.add_argument("--support-x", type=int, default=12)
    parser.add_argument("--support-y", type=int, default=8)
    parser.add_argument("--feather-width", type=int, default=8)
    parser.add_argument("--low-frequency-sigma", type=float, default=8.0)
    parser.add_argument("--low-frequency-strength", type=float, default=1.0)
    parser.add_argument(
        "--ring-harmonization",
        choices=(
            "masked_low_frequency",
            "screened_poisson_high_frequency",
            "screened_poisson_rgb",
        ),
        default="masked_low_frequency",
    )
    parser.add_argument("--poisson-screen-weight", type=float, default=0.35)
    parser.add_argument("--poisson-iterations", type=int, default=80)
    parser.add_argument("--high-frequency-sigma", type=float, default=2.0)
    parser.add_argument("--original-high-frequency-strength", type=float, default=0.75)
    parser.add_argument("--laplacian-levels", type=int, default=5)
    parser.add_argument("--blend-method", choices=("alpha", "laplacian"), default="alpha")
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--crf", type=int, default=14)
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def sorted_pngs(directory: Path, pattern: str = "*.png") -> list[Path]:
    paths = sorted(directory.resolve().glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern} under {directory}")
    return paths


def read_resized(path: Path, size: tuple[int, int], grayscale: bool = False) -> np.ndarray:
    mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(path)
    interpolation = cv2.INTER_NEAREST if grayscale else cv2.INTER_AREA
    return cv2.resize(image, size, interpolation=interpolation)


def largest_component(mask: np.ndarray) -> np.ndarray:
    binary = np.uint8(mask > 0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(binary)
    selected = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.uint8(labels == selected)


def filled_mouth_mask(parsed_lip: np.ndarray, landmark_hull: np.ndarray, roi: np.ndarray) -> np.ndarray:
    lip = np.maximum(np.uint8(parsed_lip > 0.5), np.uint8(landmark_hull > 0.5)) * roi
    lip = cv2.morphologyEx(lip, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3)))
    lip = largest_component(lip)
    points = cv2.findNonZero(lip)
    if points is None:
        return np.zeros_like(lip)
    hull = cv2.convexHull(points)
    filled = np.zeros_like(lip)
    cv2.fillConvexPoly(filled, hull, 1)
    return filled * roi


def build_masks(
    lip: np.ndarray,
    extracted: np.ndarray,
    roi: np.ndarray,
    nose: np.ndarray,
    core_erode: int,
    lip_protect_dilate: int,
    support_x: int,
    support_y: int,
    feather_width: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    core = lip.copy()
    if core_erode > 0:
        radius = int(core_erode)
        core = cv2.erode(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)))
    if lip_protect_dilate > 0:
        radius = int(lip_protect_dilate)
        core = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)))
    support_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (max(1, int(support_x) * 2 + 1), max(1, int(support_y) * 2 + 1)),
    )
    support = cv2.dilate(lip, support_kernel)
    gate = extracted * roi * (1 - nose)
    support *= gate
    core *= support
    ring = np.uint8((support > 0) & (core == 0))

    distance = cv2.distanceTransform(support, cv2.DIST_L2, 5)
    alpha = np.clip(distance / max(1.0, float(feather_width)), 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    alpha[core > 0] = 1.0
    alpha[support == 0] = 0.0
    return core, support, ring, alpha.astype(np.float32)


def match_low_frequency(
    generated: np.ndarray,
    cleanplate: np.ndarray,
    ring: np.ndarray,
    alpha: np.ndarray,
    sigma: float,
    strength: float,
) -> np.ndarray:
    sigma = max(0.1, float(sigma))
    generated_f = generated.astype(np.float32)
    cleanplate_f = cleanplate.astype(np.float32)
    # Estimate both low-frequency fields exclusively from outer skin pixels.
    # A normalized masked blur prevents dark oral-cavity and saturated lip
    # colors from bleeding into the perioral color correction.
    skin_weight = ring.astype(np.float32)
    denominator = cv2.GaussianBlur(skin_weight, (0, 0), sigmaX=sigma, sigmaY=sigma)
    denominator = np.maximum(denominator, 1e-4)[..., None]
    generated_low = cv2.GaussianBlur(
        generated_f * skin_weight[..., None], (0, 0), sigmaX=sigma, sigmaY=sigma
    ) / denominator
    cleanplate_low = cv2.GaussianBlur(
        cleanplate_f * skin_weight[..., None], (0, 0), sigmaX=sigma, sigmaY=sigma
    ) / denominator
    # Keep the opaque mouth colors intact. The low-frequency correction ramps
    # up only while the generated contribution fades toward the outer edge.
    correction_weight = np.clip(1.0 - alpha, 0.0, 1.0)[..., None]
    correction = (cleanplate_low - generated_low) * float(strength) * correction_weight
    matched = generated_f.copy()
    selected = ring > 0
    matched[selected] += correction[selected]
    return np.uint8(np.clip(matched, 0, 255))


def _neighbor_sum(image: np.ndarray) -> np.ndarray:
    kernel = np.asarray([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT_101)


def _masked_low_frequency(image: np.ndarray, skin_mask: np.ndarray, sigma: float) -> np.ndarray:
    weight = skin_mask.astype(np.float32)
    denominator = cv2.GaussianBlur(weight, (0, 0), sigmaX=sigma, sigmaY=sigma)
    denominator = np.maximum(denominator, 1e-4)[..., None]
    return cv2.GaussianBlur(
        image.astype(np.float32) * weight[..., None], (0, 0), sigmaX=sigma, sigmaY=sigma
    ) / denominator


def harmonize_screened_poisson_high_frequency(
    generated: np.ndarray,
    cleanplate: np.ndarray,
    original: np.ndarray,
    core: np.ndarray,
    ring: np.ndarray,
    alpha: np.ndarray,
    original_mouth_mask: np.ndarray,
    low_frequency_sigma: float,
    screen_weight: float,
    iterations: int,
    high_frequency_sigma: float,
    original_high_frequency_strength: float,
) -> np.ndarray:
    generated_f = generated.astype(np.float32)
    cleanplate_f = cleanplate.astype(np.float32)
    original_f = original.astype(np.float32)
    low_sigma = max(0.1, float(low_frequency_sigma))
    high_sigma = max(0.1, float(high_frequency_sigma))
    screen_weight = max(0.0, float(screen_weight))

    generated_low = _masked_low_frequency(generated_f, ring, low_sigma)
    cleanplate_low = cv2.GaussianBlur(cleanplate_f, (0, 0), sigmaX=low_sigma, sigmaY=low_sigma)
    guidance_laplacian = 4.0 * generated_low - _neighbor_sum(generated_low)

    alpha_3 = alpha[..., None]
    screen_target = alpha_3 * generated_low + (1.0 - alpha_3) * cleanplate_low
    fixed_low = cleanplate_low.copy()
    fixed_low[core > 0] = generated_low[core > 0]
    solved_low = fixed_low.copy()
    solved_low[ring > 0] = screen_target[ring > 0]
    for _ in range(max(1, int(iterations))):
        candidate = (
            _neighbor_sum(solved_low) + guidance_laplacian + screen_weight * screen_target
        ) / (4.0 + screen_weight)
        solved_low[ring > 0] = candidate[ring > 0]
        solved_low[ring == 0] = fixed_low[ring == 0]

    generated_high = generated_f - cv2.GaussianBlur(
        generated_f, (0, 0), sigmaX=high_sigma, sigmaY=high_sigma
    )
    cleanplate_high = cleanplate_f - cv2.GaussianBlur(
        cleanplate_f, (0, 0), sigmaX=high_sigma, sigmaY=high_sigma
    )
    original_high = original_f - cv2.GaussianBlur(
        original_f, (0, 0), sigmaX=high_sigma, sigmaY=high_sigma
    )
    mixed_high = alpha_3 * generated_high + (1.0 - alpha_3) * cleanplate_high
    original_allowed = np.float32(original_mouth_mask == 0)[..., None]
    original_weight = (
        np.clip(1.0 - alpha_3, 0.0, 1.0)
        * original_allowed
        * np.clip(float(original_high_frequency_strength), 0.0, 1.0)
    )
    mixed_high = (1.0 - original_weight) * mixed_high + original_weight * original_high

    harmonized = generated_f.copy()
    ring_rgb = solved_low + mixed_high
    harmonized[ring > 0] = ring_rgb[ring > 0]
    return np.uint8(np.clip(harmonized, 0, 255))


def harmonize_screened_poisson_rgb(
    generated: np.ndarray,
    cleanplate: np.ndarray,
    core: np.ndarray,
    ring: np.ndarray,
    alpha: np.ndarray,
    screen_weight: float,
    iterations: int,
) -> np.ndarray:
    """Solve generated RGB gradients between fixed mouth and skin boundaries.

    The generated mouth core is a fixed inner Dirichlet boundary and the clean
    plate is the fixed outer boundary. Only ring pixels are optimized, so this
    is a real gradient-domain composite without regenerating mouth detail.
    """
    selected = np.uint8(ring > 0)
    points = cv2.findNonZero(selected)
    if points is None:
        return generated.copy()

    x, y, width, height = cv2.boundingRect(points)
    pad = 2
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(generated.shape[1], x + width + pad)
    y1 = min(generated.shape[0], y + height + pad)

    source = generated[y0:y1, x0:x1].astype(np.float32)
    target = cleanplate[y0:y1, x0:x1].astype(np.float32)
    core_crop = core[y0:y1, x0:x1] > 0
    ring_crop = ring[y0:y1, x0:x1] > 0
    alpha_crop = alpha[y0:y1, x0:x1, None]

    # Positive discrete Laplacian: 4 * source - sum(source neighbours).
    guidance = 4.0 * source - _neighbor_sum(source)
    screened_target = alpha_crop * source + (1.0 - alpha_crop) * target
    weight = max(0.0, float(screen_weight))

    solved = screened_target.copy()
    solved[core_crop] = source[core_crop]
    solved[~(ring_crop | core_crop)] = target[~(ring_crop | core_crop)]
    for _ in range(max(1, int(iterations))):
        candidate = (_neighbor_sum(solved) + guidance + weight * screened_target) / (4.0 + weight)
        solved[ring_crop] = candidate[ring_crop]
        solved[core_crop] = source[core_crop]
        solved[~(ring_crop | core_crop)] = target[~(ring_crop | core_crop)]

    result = generated.copy()
    solved_u8 = np.uint8(np.clip(solved, 0, 255))
    result_crop = result[y0:y1, x0:x1]
    result_crop[ring_crop] = solved_u8[ring_crop]
    return result


def overlay(frame: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    result = frame.copy()
    selected = mask > 0
    if not np.any(selected):
        return result
    tint = np.zeros_like(frame)
    tint[:] = color
    result[selected] = cv2.addWeighted(result[selected], 0.42, tint[selected], 0.58, 0.0)
    contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, color, 1, cv2.LINE_AA)
    return result


def overlay_core_ring(frame: np.ndarray, core: np.ndarray, ring: np.ndarray) -> np.ndarray:
    result = overlay(frame, ring, (255, 128, 0))
    return overlay(result, core, (0, 255, 255))


def add_header(panels: list[np.ndarray], labels: list[str], frame_index: int) -> np.ndarray:
    body = np.hstack(panels)
    width = panels[0].shape[1]
    header = np.full((50, body.shape[1], 3), 14, dtype=np.uint8)
    frame_label = f"FRAME {frame_index:04d}"
    (frame_width, _), _ = cv2.getTextSize(frame_label, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
    cv2.putText(
        header,
        frame_label,
        (body.shape[1] - frame_width - 7, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    for index, label in enumerate(labels):
        cv2.putText(
            header,
            label,
            (index * width + 7, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return np.vstack([header, body])


def encode(frames: Path, output: Path, fps: float, crf: int) -> None:
    result = subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-framerate", f"{fps:.8f}",
            "-i", str(frames / "%06d.png"), "-c:v", "libx264", "-preset", "slow",
            "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ],
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def boundary_ring(support: np.ndarray, width: int = 2) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width * 2 + 1, width * 2 + 1))
    return np.uint8((support > 0) & (cv2.erode(support, kernel) == 0))


def repair_empty_masks(masks: list[np.ndarray]) -> tuple[list[np.ndarray], list[int]]:
    repaired = [mask.copy() for mask in masks]
    valid = [index for index, mask in enumerate(masks) if np.any(mask)]
    if not valid:
        raise RuntimeError("Every extracted face mask is empty")
    failed = [index for index, mask in enumerate(masks) if not np.any(mask)]
    for index in failed:
        previous = max((candidate for candidate in valid if candidate < index), default=None)
        following = min((candidate for candidate in valid if candidate > index), default=None)
        if previous is not None and following is not None:
            repaired[index] = np.maximum(masks[previous], masks[following])
        elif previous is not None:
            repaired[index] = masks[previous].copy()
        else:
            repaired[index] = masks[following].copy()
    return repaired, failed


def main() -> None:
    args = parse_args()
    originals = sorted_pngs(args.original_dir)
    cleanplates = sorted_pngs(args.cleanplate_dir)
    generated_paths = sorted_pngs(args.generated_dir)
    baselines = sorted_pngs(args.baseline_dir)
    extracted_paths = sorted_pngs(args.extracted_mask_dir)
    original_mouth_paths = (
        sorted_pngs(args.original_mouth_mask_dir) if args.original_mouth_mask_dir is not None else None
    )
    roi_paths = sorted_pngs(args.roi_mask_dir, args.roi_mask_pattern)
    nose_paths = sorted_pngs(args.nose_mask_dir)
    precomputed_dirs = (
        args.precomputed_core_dir,
        args.precomputed_support_dir,
        args.precomputed_alpha_dir,
    )
    if any(path is not None for path in precomputed_dirs) and not all(
        path is not None for path in precomputed_dirs
    ):
        raise ValueError("precomputed core, support, and alpha directories must be provided together")
    precomputed_core_paths = sorted_pngs(args.precomputed_core_dir) if args.precomputed_core_dir else None
    precomputed_support_paths = sorted_pngs(args.precomputed_support_dir) if args.precomputed_support_dir else None
    precomputed_alpha_paths = sorted_pngs(args.precomputed_alpha_dir) if args.precomputed_alpha_dir else None
    if args.max_frames > 0:
        limit = int(args.max_frames)
        originals = originals[:limit]
        cleanplates = cleanplates[:limit]
        generated_paths = generated_paths[:limit]
        baselines = baselines[:limit]
        extracted_paths = extracted_paths[:limit]
        roi_paths = roi_paths[:limit]
        nose_paths = nose_paths[:limit]
        if original_mouth_paths is not None:
            original_mouth_paths = original_mouth_paths[:limit]
        if precomputed_core_paths is not None:
            precomputed_core_paths = precomputed_core_paths[:limit]
            precomputed_support_paths = precomputed_support_paths[:limit]
            precomputed_alpha_paths = precomputed_alpha_paths[:limit]
    count_inputs = [originals, cleanplates, generated_paths, baselines, extracted_paths, roi_paths, nose_paths]
    if original_mouth_paths is not None:
        count_inputs.append(original_mouth_paths)
    if precomputed_core_paths is not None:
        count_inputs.extend([precomputed_core_paths, precomputed_support_paths, precomputed_alpha_paths])
    counts = {len(x) for x in count_inputs}
    if len(counts) != 1:
        raise ValueError(f"Input count mismatch: {sorted(counts)}")

    probe = cv2.imread(str(generated_paths[0]), cv2.IMREAD_COLOR)
    if probe is None:
        raise FileNotFoundError(generated_paths[0])
    size = (probe.shape[1], probe.shape[0])
    generated_frames = [read_resized(path, size) for path in generated_paths]
    extracted_frames, repaired_extracted_frames = repair_empty_masks(
        [np.uint8(read_resized(path, size, grayscale=True) > 0) for path in extracted_paths]
    )

    parsed_lips: list[np.ndarray] = []
    landmark_hulls: list[np.ndarray] = []
    failed_lip_frames: list[int] = []
    if precomputed_core_paths is None:
        parser = build_face_parser(
            "facexformer",
            args.parsing_checkpoint.resolve(),
            device=args.device,
            facexformer_root=args.facexformer_root,
        )
        for start in tqdm(range(0, len(generated_frames), args.batch_size), desc="Generated lip parsing"):
            parsed_lips.extend(parse_lip_masks(generated_frames[start : start + args.batch_size], parser, amp=True))
        landmark_hulls, failed_lip_frames = detect_mediapipe_lip_hulls(generated_frames, args.face_landmarker)

    output_dir = args.output_dir.resolve()
    final_dir = output_dir / "frames_final"
    compare_dir = output_dir / "frames_original_vs_baseline_vs_seamless"
    diagnostic_dir = output_dir / "frames_diagnostic"
    core_dir = output_dir / "masks_generated_mouth_core"
    support_dir = output_dir / "masks_perioral_support"
    ring_dir = output_dir / "masks_perioral_ring"
    alpha_dir = output_dir / "masks_blend_alpha"
    matched_dir = output_dir / "frames_low_frequency_matched_source"
    for directory in (final_dir, compare_dir, diagnostic_dir, core_dir, support_dir, ring_dir, alpha_dir, matched_dir):
        directory.mkdir(parents=True, exist_ok=True)

    selected = {0, 16, 39, 70, 121, 126, 130, len(originals) - 1}
    selected_rows: list[np.ndarray] = []
    core_areas: list[int] = []
    support_areas: list[int] = []
    ring_areas: list[int] = []
    boundary_before: list[float] = []
    boundary_after: list[float] = []
    mouth_path_sequence = original_mouth_paths or [None] * len(originals)
    core_path_sequence = precomputed_core_paths or [None] * len(originals)
    support_path_sequence = precomputed_support_paths or [None] * len(originals)
    alpha_path_sequence = precomputed_alpha_paths or [None] * len(originals)
    for index, paths in enumerate(
        tqdm(
            zip(
                originals,
                cleanplates,
                generated_paths,
                baselines,
                extracted_paths,
                roi_paths,
                nose_paths,
                mouth_path_sequence,
                core_path_sequence,
                support_path_sequence,
                alpha_path_sequence,
            ),
            total=len(originals),
            desc="Seamless perioral composite",
        )
    ):
        (
            original_path,
            cleanplate_path,
            generated_path,
            baseline_path,
            extracted_path,
            roi_path,
            nose_path,
            original_mouth_path,
            precomputed_core_path,
            precomputed_support_path,
            precomputed_alpha_path,
        ) = paths
        original = read_resized(original_path, size)
        cleanplate = read_resized(cleanplate_path, size)
        generated = read_resized(generated_path, size)
        baseline = read_resized(baseline_path, size)
        extracted = extracted_frames[index]
        roi = np.uint8(read_resized(roi_path, size, grayscale=True) > 0)
        nose = np.uint8(read_resized(nose_path, size, grayscale=True) > 0)
        original_mouth = (
            np.uint8(read_resized(original_mouth_path, size, grayscale=True) > 0)
            if original_mouth_path is not None
            else np.zeros_like(nose)
        )

        if precomputed_core_path is not None:
            core = np.uint8(read_resized(precomputed_core_path, size, grayscale=True) > 0)
            support = np.uint8(read_resized(precomputed_support_path, size, grayscale=True) > 0)
            alpha = read_resized(precomputed_alpha_path, size, grayscale=True).astype(np.float32) / 255.0
            ring = np.uint8((support > 0) & (core == 0))
        else:
            lip = filled_mouth_mask(parsed_lips[index], landmark_hulls[index], roi)
            core, support, ring, alpha = build_masks(
                lip,
                extracted,
                roi,
                nose,
                args.core_erode,
                args.lip_protect_dilate,
                args.support_x,
                args.support_y,
                args.feather_width,
            )
        if args.ring_harmonization == "screened_poisson_rgb":
            matched = harmonize_screened_poisson_rgb(
                generated,
                cleanplate,
                core,
                ring,
                alpha,
                args.poisson_screen_weight,
                args.poisson_iterations,
            )
            final = cleanplate.copy()
            final[ring > 0] = matched[ring > 0]
        elif args.ring_harmonization == "screened_poisson_high_frequency":
            matched = harmonize_screened_poisson_high_frequency(
                generated,
                cleanplate,
                original,
                core,
                ring,
                alpha,
                original_mouth,
                args.low_frequency_sigma,
                args.poisson_screen_weight,
                args.poisson_iterations,
                args.high_frequency_sigma,
                args.original_high_frequency_strength,
            )
            final = cleanplate.copy()
            final[ring > 0] = matched[ring > 0]
        else:
            matched = match_low_frequency(
                generated,
                cleanplate,
                ring,
                alpha,
                args.low_frequency_sigma,
                args.low_frequency_strength,
            )
            blend_source = matched.copy()
            blend_source[core > 0] = generated[core > 0]
            final = blend_with_mask(
                blend_source,
                cleanplate,
                alpha,
                strength=1.0,
                laplacian_levels=args.laplacian_levels,
                method=args.blend_method,
            )
        final[core > 0] = generated[core > 0]
        final[support == 0] = cleanplate[support == 0]

        edge = boundary_ring(support)
        if np.any(edge):
            boundary_before.append(float(np.abs(generated.astype(np.float32) - cleanplate.astype(np.float32))[edge > 0].mean()))
            boundary_after.append(float(np.abs(matched.astype(np.float32) - cleanplate.astype(np.float32))[edge > 0].mean()))

        compare = np.hstack([original, baseline, final])
        diagnostic = add_header(
            [
                original,
                cleanplate,
                generated,
                overlay_core_ring(generated, core, ring),
                matched,
                baseline,
                final,
            ],
            [
                "Original",
                "ProPainter clean plate",
                "GFPGAN generated",
                "Opaque core + ring",
                "Harmonized ring",
                args.baseline_label,
                "Seamless final",
            ],
            index,
        )
        core_areas.append(int(core.sum()))
        support_areas.append(int(support.sum()))
        ring_areas.append(int(ring.sum()))
        cv2.imwrite(str(final_dir / f"{index:06d}.png"), final)
        cv2.imwrite(str(compare_dir / f"{index:06d}.png"), compare)
        cv2.imwrite(str(diagnostic_dir / f"{index:06d}.png"), diagnostic)
        cv2.imwrite(str(core_dir / f"{index:06d}.png"), core * 255)
        cv2.imwrite(str(support_dir / f"{index:06d}.png"), support * 255)
        cv2.imwrite(str(ring_dir / f"{index:06d}.png"), ring * 255)
        cv2.imwrite(str(alpha_dir / f"{index:06d}.png"), np.uint8(alpha * 255))
        cv2.imwrite(str(matched_dir / f"{index:06d}.png"), matched)
        if index in selected:
            selected_rows.append(diagnostic)

    final_video = output_dir / f"{args.video_id}_seamless_perioral_cleanplate_gfpgan_h264.mp4"
    compare_video = output_dir / f"{args.video_id}_original_vs_baseline_vs_seamless_h264.mp4"
    diagnostic_video = output_dir / f"{args.video_id}_seamless_perioral_process_diagnostic_h264.mp4"
    figure_path = output_dir / f"{args.video_id}_seamless_perioral_process_figure.jpg"
    encode(final_dir, final_video, args.fps, args.crf)
    encode(compare_dir, compare_video, args.fps, args.crf)
    encode(diagnostic_dir, diagnostic_video, args.fps, args.crf)
    cv2.imwrite(str(figure_path), np.vstack(selected_rows), [cv2.IMWRITE_JPEG_QUALITY, 95])

    summary = {
        "video_id": args.video_id,
        "frames": len(originals),
        "failed_mediapipe_generated_lip_frames": failed_lip_frames,
        "empty_extracted_mask_frames_repaired": repaired_extracted_frames,
        "mask_source": "precomputed" if precomputed_core_paths is not None else "detected",
        "core": (
            str(args.precomputed_core_dir.resolve())
            if args.precomputed_core_dir is not None
            else "eroded union of FaceXFormer generated lips and MediaPipe outer-lip hull"
        ),
        "lip_protect_dilate": args.lip_protect_dilate,
        "support": (
            str(args.precomputed_support_dir.resolve())
            if args.precomputed_support_dir is not None
            else "anisotropic lip dilation clipped by extracted face mask, generated ROI, and inverse nose"
        ),
        "support_radius": {"x": args.support_x, "y": args.support_y},
        "feather_width": args.feather_width,
        "low_frequency_sigma": args.low_frequency_sigma,
        "low_frequency_strength": args.low_frequency_strength,
        "low_frequency_estimation": "normalized Gaussian blur using outer skin ring pixels only",
        "ring_harmonization": args.ring_harmonization,
        "poisson_screen_weight": args.poisson_screen_weight,
        "poisson_iterations": args.poisson_iterations,
        "high_frequency_sigma": args.high_frequency_sigma,
        "original_high_frequency_strength": args.original_high_frequency_strength,
        "laplacian_levels": args.laplacian_levels,
        "blend_method": args.blend_method,
        "mean_core_area": float(np.mean(core_areas)),
        "mean_support_area": float(np.mean(support_areas)),
        "mean_ring_area": float(np.mean(ring_areas)),
        "mean_boundary_mae_before_matching": float(np.mean(boundary_before)),
        "mean_boundary_mae_after_matching": float(np.mean(boundary_after)),
        "output": str(final_video),
        "comparison": str(compare_video),
        "diagnostic": str(diagnostic_video),
        "figure": str(figure_path),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
