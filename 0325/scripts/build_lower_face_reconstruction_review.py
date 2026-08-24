from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "0325/docs/assets/lower_face_reconstruction_evolution.jpg"

ITEMS = (
    (
        "1. M3 - five-reference lower-face reconstruction",
        "First held-out mixed-domain RGB pilot; soft but complete lower-face synthesis.",
        "0325/runs/lower_face_generator_v2_milestone3_final/reference_ablation_sheet.jpg",
    ),
    (
        "2. M4 - boundary continuity",
        "Explicit ring color, gradient and alpha losses reduce the rectangular seam.",
        "0325/runs/lower_face_generator_v2_m4_boundary_comparison/milestone3_vs_milestone4_boundary_sheet.jpg",
    ),
    (
        "3. M6 - upper overlap compositor",
        "A supervised transition band replaces the abrupt upper lower-face boundary.",
        "0325/runs/lower_face_generator_v2_m6_upper_overlap_v2_comparison/milestone5_vs_milestone6_upper_overlap_sheet.jpg",
    ),
    (
        "4. M8 - full-pool frame renderer",
        "Sustained HDTF + VoxCeleb2 training improves PSNR, LPIPS and geometry probes.",
        "0325/runs/lower_face_generator_v2_m8_acceptance/m8_checkpoint_comparison.jpg",
    ),
    (
        "5. M9B - temporal/detail compromise",
        "Temporal residuals reduce flicker, but perceptual detail remains a near-pass.",
        "0325/runs/lower_face_generator_v2_m9b_acceptance/hdtf_review_sheet.jpg",
    ),
    (
        "6. R2/R3 - coordinate and mask repair",
        "Source-pose reprojection and source/target mask unions repair placement errors.",
        "0325/runs/lower_face_source_space_r2_r3/source_space_reprojection_union_qa.jpg",
    ),
    (
        "7. R5 - aligned cross-driving",
        "Fixed source context with time-shifted target articulation validates placement.",
        "0325/runs/lower_face_v4_r5_alignment/r5_alignment_contact_sheet.jpg",
    ),
    (
        "8. R6C - regional adversarial texture",
        "PatchGAN adds local high-frequency pressure after residual detail pilots plateau.",
        "0325/runs/lower_face_adversarial_v4g_crossdrive/hdtf_r6a_vs_r6c_contact.jpg",
    ),
    (
        "9. R7A/R7B - causal geometry authority",
        "Fixed-context sweeps expose jaw and teeth failures, then verify their repair.",
        "0325/runs/lower_face_r7a_causal_audit/hdtf_r7a_causal_sheet.jpg",
    ),
    (
        "10. R7C - explicit audio intervention",
        "Matched versus shuffled wav2vec features test whether audio changes RGB output.",
        "0325/runs/lower_face_r7c_audio_audit/r7c_matched_vs_shuffled_sheet.jpg",
    ),
    (
        "11. R7E - temporal sequence adapter",
        "A 16-frame Conv3D adapter improves timing metrics while preserving controls.",
        "0325/runs/lower_face_r7e_visual_audit/r7e_target_vs_r7c_vs_temporal_sheet.jpg",
    ),
    (
        "12. R7E visual rejection - duplicated lips",
        "Branch audit: aligned reference and direct RGB disagree, then V4B mixes both.",
        "0325/runs/lower_face_r7e_ghosting_audit/ghosting_path_sheet.jpg",
    ),
)


def fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((height, width, 3), 22, dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def tile(title: str, note: str, path: Path, width: int = 780, height: int = 500) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    result = np.full((height, width, 3), 15, dtype=np.uint8)
    result[82:] = fit(image, width, height - 82)
    cv2.putText(result, title, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(result, note, (16, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 205, 215), 1, cv2.LINE_AA)
    return result


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tiles = [tile(title, note, ROOT / relative) for title, note, relative in ITEMS]
    rows = [np.hstack(tiles[index:index + 2]) for index in range(0, len(tiles), 2)]
    header = np.full((105, rows[0].shape[1], 3), 9, dtype=np.uint8)
    cv2.putText(
        header, "LOWER-FACE RECONSTRUCTION: EXPERIMENTAL EVOLUTION",
        (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (250, 250, 250), 2, cv2.LINE_AA,
    )
    cv2.putText(
        header, "M-series: reconstruction/compositing | R-series: coordinate, geometry and audio authority",
        (22, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 205, 225), 1, cv2.LINE_AA,
    )
    sheet = np.vstack([header, *rows])
    cv2.imwrite(str(OUTPUT), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(OUTPUT)


if __name__ == "__main__":
    main()
