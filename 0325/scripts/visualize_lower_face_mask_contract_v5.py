from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "0325/src"
SCRIPTS = ROOT / "0325/scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lower_face_generator.geometry import LIP_INDICES, LOWER_FACE_INDICES  # noqa: E402
from lower_face_generator_v2 import StableSyncSequenceDatasetV4J  # noqa: E402
from lower_face_generator_v2.source_space import (  # noqa: E402
    build_source_space_union_masks,
    reproject_driving_geometry_to_source,
)
from train_lower_face_sync_authority_v4j import eligible_indices  # noqa: E402


OUTPUT = ROOT / "0325/docs/assets/lower_face_mask_contract_v5.jpg"
CROSS_OUTPUT = ROOT / "0325/docs/assets/lower_face_mask_contract_v5_cross_articulation.jpg"
_LOWER_LOOKUP = {landmark: index for index, landmark in enumerate(LOWER_FACE_INDICES)}
_LIP_POSITIONS = np.asarray([_LOWER_LOOKUP[index] for index in LIP_INDICES], dtype=np.int32)
HEIGHT, WIDTH = 256, 320


def rgb(tensor) -> np.ndarray:
    value = tensor.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(value * 255 + 0.5), cv2.COLOR_RGB2BGR)


def mask(tensor) -> np.ndarray:
    value = tensor.detach().float().cpu().numpy()
    if value.ndim == 3:
        value = value[0]
    return np.asarray(value, dtype=np.float32)


def lip_support(points: np.ndarray, dilate_x: int = 9, dilate_y: int = 7) -> np.ndarray:
    result = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    hull = cv2.convexHull(np.rint(points[_LIP_POSITIONS]).astype(np.int32))
    cv2.fillConvexPoly(result, hull, 1, cv2.LINE_AA)
    return cv2.dilate(
        result, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_x, dilate_y))
    )


def swept_support(*point_sets: np.ndarray) -> np.ndarray:
    all_lips = np.concatenate([points[_LIP_POSITIONS] for points in point_sets], axis=0)
    result = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv2.fillConvexPoly(result, cv2.convexHull(np.rint(all_lips).astype(np.int32)), 1, cv2.LINE_AA)
    return cv2.dilate(result, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 9)))


def clean_component(value: np.ndarray) -> np.ndarray:
    binary = np.uint8(value > 0)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 1:
        return binary
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.uint8(labels == largest)


def gray(value: np.ndarray) -> np.ndarray:
    image = np.uint8(np.clip(value, 0, 1) * 255)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def overlay(image: np.ndarray, fields: tuple[tuple[np.ndarray, tuple[int, int, int]], ...]) -> np.ndarray:
    result = image.astype(np.float32)
    for field, color in fields:
        alpha = np.clip(field.astype(np.float32), 0, 1)[..., None] * 0.48
        result = result * (1 - alpha) + np.asarray(color, dtype=np.float32) * alpha
    return np.uint8(np.clip(result, 0, 255))


def label(image: np.ndarray, title: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (WIDTH, 27), (7, 7, 7), -1)
    cv2.putText(result, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def cross_domain_sheet(sample: dict, domain: str) -> np.ndarray:
    target_frame, source_frame, reference_index = 3, 13, 0
    target_rgb = rgb(sample["target_rgb"][target_frame])
    source_rgb = rgb(sample["target_rgb"][source_frame])
    reference_rgb = rgb(sample["references_rgb"][target_frame, reference_index])
    source_points = sample["target_points_px"][source_frame].numpy()
    target_points = reproject_driving_geometry_to_source(
        sample["target_geometry_xyz"][target_frame],
        sample["projection19"][source_frame],
        sample["face_to_crop_affine"][source_frame],
    ).numpy()

    target_lip = lip_support(target_points)
    source_lip = lip_support(source_points)
    # Raw reference coordinates belong to the reference crop and must never be
    # unioned directly in source pixels. The renderer aligns reference texture
    # to the target, so uncertainty is represented around the target support.
    aligned_reference_guard = cv2.dilate(
        target_lip, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 13))
    )
    swept = np.maximum(swept_support(source_points, target_points), aligned_reference_guard)

    source_edit = mask(sample["edit_mask"][source_frame])
    source_nose = mask(sample["nose_exclusion_mask"][source_frame])
    union = build_source_space_union_masks(
        source_edit, source_nose, source_points, target_points,
        support_margin_px=4, core_erode_px=2, feather_px=7,
    )
    edit = clean_component(np.maximum(union["edit"], swept))
    edit = np.float32(edit * (1 - union["nose_exclusion"]))
    distance = cv2.distanceTransform(np.uint8(edit), cv2.DIST_L2, 5)
    alpha_target = np.clip(distance / 7.0, 0, 1) * edit
    inpaint_core = cv2.erode(np.uint8(edit), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ring = np.float32((edit > 0) & (distance <= 7.0))
    motion = edit * (1 - target_lip)

    direct_owner = np.float32(swept > 0) * edit
    expanded_mouth = cv2.dilate(np.uint8(direct_owner), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    reference_skin = edit * (1 - expanded_mouth)
    ownership_transition = edit * (1 - direct_owner) * (1 - reference_skin)
    if np.any(target_lip * (1 - direct_owner)) or np.any(source_lip * (1 - direct_owner)):
        raise AssertionError(f"{domain}: swept direct ownership does not contain both mouths")
    if np.any(direct_owner * reference_skin):
        raise AssertionError(f"{domain}: direct-mouth and reference-skin ownership overlap")
    if np.any(edit * union["nose_exclusion"]):
        raise AssertionError(f"{domain}: editable pixels overlap nose exclusion")
    masked_source = source_rgb.copy()
    masked_source[edit > 0] = 0

    contour_overlay = overlay(source_rgb, ((source_lip, (255, 80, 40)), (target_lip, (40, 40, 255))))
    ownership = np.zeros_like(source_rgb)
    ownership[edit <= 0] = (190, 80, 35)       # blue: exact source
    ownership[reference_skin > 0] = (55, 175, 55)
    ownership[ownership_transition > 0] = (30, 210, 225)
    ownership[direct_owner > 0] = (45, 45, 225)
    ownership[union["nose_exclusion"] > 0] = (200, 50, 180)

    upper_overlap = mask(sample["upper_overlap_mask"][source_frame])
    upper_alpha = mask(sample["upper_alpha_target_mask"][source_frame])
    upper_view = np.zeros_like(source_rgb)
    upper_view[..., 1] = np.uint8(np.clip(upper_overlap, 0, 1) * 255)
    upper_view[..., 2] = np.uint8(np.clip(upper_alpha, 0, 1) * 255)

    target_index = int(sample["frame_index"][target_frame])
    source_index = int(sample["frame_index"][source_frame])
    panels = (
        (target_rgb, f"DRIVING RGB t={target_index} (NOT PIXEL GT)"),
        (source_rgb, f"SOURCE RGB t={source_index}"),
        (reference_rgb, "REFERENCE RGB #1"),
        (contour_overlay, "BLUE/RED: source/target lips"),
        (overlay(source_rgb, ((edit, (30, 40, 230)),)), "PROPOSED FULL EDIT"),

        (gray(target_lip), "REPROJECTED TARGET LIP"),
        (gray(source_lip), "SOURCE LIP SUPPORT"),
        (gray(aligned_reference_guard), "ALIGNED REFERENCE GUARD"),
        (gray(swept), "SWEPT MOUTH UNION"),
        (gray(direct_owner), "DIRECT RGB OWNERSHIP"),

        (gray(union["source_native_edit"]), "SOURCE NATIVE EDIT"),
        (gray(union["driven_support"]), "TARGET-DRIVEN SUPPORT"),
        (gray(edit), "SOURCE/TARGET EDIT UNION"),
        (gray(union["nose_exclusion"]), "NOSE EXCLUSION"),
        (gray(inpaint_core), "OPAQUE INPAINT CORE"),

        (gray(motion), "LOWER-FACE MOTION/SKIN"),
        (gray(ring), "OUTER FEATHER RING"),
        (gray(alpha_target), "DISTANCE ALPHA TARGET"),
        (upper_view, "UPPER OVERLAP / ALPHA"),
        (gray(reference_skin), "SAFE REFERENCE SKIN"),

        (gray(ownership_transition), "MOUTH/SKIN TRANSITION"),
        (masked_source, "NETWORK SOURCE INPUT"),
        (ownership, "FINAL PIXEL OWNERSHIP"),
        (overlay(source_rgb, ((direct_owner, (45, 45, 225)), (reference_skin, (55, 175, 55)), (ownership_transition, (30, 210, 225)))), "OWNERSHIP ON SOURCE"),
        (overlay(target_rgb, ((union["nose_exclusion"], (200, 50, 180)), (edit, (30, 40, 230)))), "EDIT + NOSE SAFETY"),
    )
    rows = [np.hstack([label(image, title) for image, title in panels[index:index + 5]]) for index in range(0, 25, 5)]
    header = np.full((72, WIDTH * 5, 3), 8, dtype=np.uint8)
    cv2.putText(header, f"{domain.upper()} - CROSS-ARTICULATION MASK PLACEMENT (DIFFERENT TIMES BY DESIGN)", (15, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (250, 250, 250), 2, cv2.LINE_AA)
    cv2.putText(header, f"Driving t={target_index} is reprojected into source t={source_index}; this is not a same-frame pixel-GT comparison", (15, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 210, 225), 1, cv2.LINE_AA)
    return np.vstack([header, *rows])


def same_frame_domain_sheet(sample: dict, domain: str, frame: int = 8) -> np.ndarray:
    frame_index = int(sample["frame_index"][frame])
    image = rgb(sample["target_rgb"][frame])
    points = sample["target_points_px"][frame].numpy()
    lip = lip_support(points)
    reference_guard = cv2.dilate(lip, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 13)))
    source_edit = mask(sample["edit_mask"][frame])
    nose = mask(sample["nose_exclusion_mask"][frame])
    union = build_source_space_union_masks(source_edit, nose, points, points)
    edit = np.float32(clean_component(np.maximum(union["edit"], reference_guard)) * (1 - nose))
    direct_owner = reference_guard * edit
    expanded = cv2.dilate(np.uint8(direct_owner), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    reference_skin = edit * (1 - expanded)
    transition = edit * (1 - direct_owner) * (1 - reference_skin)
    distance = cv2.distanceTransform(np.uint8(edit), cv2.DIST_L2, 5)
    alpha = np.clip(distance / 7.0, 0, 1) * edit
    ring = np.float32((edit > 0) & (distance <= 7.0))
    core = cv2.erode(np.uint8(edit), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    motion = edit * (1 - lip)
    upper_overlap = mask(sample["upper_overlap_mask"][frame])
    upper_alpha = mask(sample["upper_alpha_target_mask"][frame])
    upper_view = np.zeros_like(image)
    upper_view[..., 1] = np.uint8(np.clip(upper_overlap, 0, 1) * 255)
    upper_view[..., 2] = np.uint8(np.clip(upper_alpha, 0, 1) * 255)
    masked = image.copy()
    masked[edit > 0] = 0
    ownership = np.zeros_like(image)
    ownership[edit <= 0] = (190, 80, 35)
    ownership[reference_skin > 0] = (55, 175, 55)
    ownership[transition > 0] = (30, 210, 225)
    ownership[direct_owner > 0] = (45, 45, 225)
    ownership[nose > 0] = (200, 50, 180)

    if np.any(lip * (1 - direct_owner)) or np.any(direct_owner * reference_skin):
        raise AssertionError(f"{domain}: invalid same-frame ownership")
    panels = (
        (image, f"GT RGB t={frame_index}"),
        (overlay(image, ((lip, (40, 40, 255)),)), "GT LIP ON SAME GT RGB"),
        (overlay(image, ((edit, (30, 40, 230)),)), "FULL EDIT ON SAME GT RGB"),
        (overlay(image, ((direct_owner, (45, 45, 225)), (reference_skin, (55, 175, 55)), (transition, (30, 210, 225)))), "OWNERSHIP ON SAME GT RGB"),
        (masked, "MASKED INPUT FROM SAME GT"),

        (gray(lip), "GT LIP SUPPORT"),
        (gray(reference_guard), "ALIGNED REFERENCE GUARD"),
        (gray(reference_guard), "SAME-FRAME SWEPT UNION"),
        (gray(direct_owner), "DIRECT RGB OWNERSHIP"),
        (gray(reference_skin), "SAFE REFERENCE SKIN"),

        (gray(union["source_native_edit"]), "NATIVE EDIT"),
        (gray(union["driven_support"]), "SAME-FRAME DRIVEN SUPPORT"),
        (gray(edit), "FINAL EDIT UNION"),
        (gray(nose), "NOSE EXCLUSION"),
        (gray(core), "OPAQUE INPAINT CORE"),

        (gray(motion), "LOWER-FACE MOTION/SKIN"),
        (gray(ring), "OUTER FEATHER RING"),
        (gray(alpha), "DISTANCE ALPHA TARGET"),
        (upper_view, "UPPER OVERLAP / ALPHA"),
        (gray(transition), "MOUTH/SKIN TRANSITION"),

        (ownership, "FINAL PIXEL OWNERSHIP"),
        (overlay(image, ((nose, (200, 50, 180)), (edit, (30, 40, 230)))), "EDIT + NOSE SAFETY"),
        (overlay(image, ((lip, (40, 40, 255)), (reference_guard - lip, (30, 210, 225)))), "LIP + REFERENCE UNCERTAINTY"),
        (image, "GT RGB REPEATED FOR QA"),
        (masked, "NETWORK INPUT REPEATED FOR QA"),
    )
    rows = [np.hstack([label(panel, title) for panel, title in panels[index:index + 5]]) for index in range(0, 25, 5)]
    header = np.full((72, WIDTH * 5, 3), 8, dtype=np.uint8)
    cv2.putText(header, f"{domain.upper()} - STRICT SAME-FRAME GT MASK QA", (15, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (250, 250, 250), 2, cv2.LINE_AA)
    cv2.putText(header, f"Every RGB, landmark and mask in this section uses clip frame t={frame_index}", (15, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 210, 225), 1, cv2.LINE_AA)
    return np.vstack([header, *rows])


def main() -> None:
    dataset = StableSyncSequenceDatasetV4J(
        Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"),
        ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json",
        "val", ROOT / "0325/runs/lower_face_r7e_sequence_cache", seed=816,
        sequence_stride=16, shift_frames=8,
        mel_cache_dir=ROOT / "0325/runs/lower_face_r7d_mel_cache",
    )
    allowed = eligible_indices(dataset, ROOT / "0325/runs/lower_face_r7e_calibration/val.json")
    same_frame_sheets = []
    cross_sheets = []
    for domain in ("hdtf", "voxceleb2"):
        index = next(value for value in dataset.domain_to_indices[domain] if value in allowed)
        sample = dataset[index]
        same_frame_sheets.append(same_frame_domain_sheet(sample, domain))
        cross_sheets.append(cross_domain_sheet(sample, domain))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT), np.vstack(same_frame_sheets), [cv2.IMWRITE_JPEG_QUALITY, 96])
    cv2.imwrite(str(CROSS_OUTPUT), np.vstack(cross_sheets), [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(OUTPUT)
    print(CROSS_OUTPUT)


if __name__ == "__main__":
    main()
