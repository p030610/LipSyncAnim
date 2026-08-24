from __future__ import annotations

import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


ROTATION_SLICE = slice(0, 9)
ORIGIN_SLICE = slice(9, 12)
FRONTAL_ALIGNMENT_SLICE = slice(12, 17)
DEPTH_SLICE = slice(17, 57)
ROI_AFFINE_SLICE = slice(57, 63)
MOUTH_PROJECTION63_DIM = 63


def head_relative_mouth_anchor(
    landmarks_xyz: np.ndarray,
    face_rotation: np.ndarray,
    mouth_left_index: int = 61,
    mouth_right_index: int = 291,
    eye_left_index: int = 33,
    eye_right_index: int = 263,
) -> tuple[np.ndarray, float]:
    """Return mouth position in a rigid, scale-normalized head coordinate.

    Unlike corner-centered geometry81, this retains the translation caused by
    articulation. Eye corners provide a rigid origin and scale, while inverse
    head rotation removes camera pose. The returned anchor is therefore able to
    distinguish a vertically translated /a/ mouth from a higher /i/ mouth.
    """

    points = np.asarray(landmarks_xyz, dtype=np.float32)
    required = max(
        mouth_left_index,
        mouth_right_index,
        eye_left_index,
        eye_right_index,
    )
    if points.ndim != 2 or points.shape[0] <= required or points.shape[1] < 3:
        raise ValueError(f"Expected MediaPipe landmarks [>{required}, 3], got {points.shape}")
    rotation = _orthonormalize_rotation(face_rotation)
    camera = points[:, :3].copy()
    camera[:, 1:] *= -1.0
    mouth = 0.5 * (camera[mouth_left_index] + camera[mouth_right_index])
    eye_left = camera[eye_left_index]
    eye_right = camera[eye_right_index]
    eye_center = 0.5 * (eye_left + eye_right)
    eye_vector_local = (eye_right - eye_left) @ rotation
    face_scale = max(float(np.linalg.norm(eye_vector_local)), 1e-6)
    anchor_local = ((mouth - eye_center) @ rotation) / face_scale
    return anchor_local.astype(np.float32), face_scale


def expression_anchor_deltas(
    absolute_anchors: np.ndarray,
    geometry81: np.ndarray,
    neutral_quantile: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove identity anatomy using a robust closed-mouth neutral anchor."""

    anchors = np.asarray(absolute_anchors, dtype=np.float32).reshape(-1, 3)
    geometry = np.asarray(geometry81, dtype=np.float32).reshape(-1, 81)
    if len(anchors) != len(geometry):
        raise ValueError("Anchor and geometry sequence lengths differ")
    points = geometry[:, :80].reshape(-1, 40, 2)
    # Normalized vertical extent is topology-order independent and does not
    # depend on teeth visibility. It is sufficient for selecting a robust
    # low-opening baseline; it is not used as a lip-sync target.
    width = np.ptp(points[..., 0], axis=1).clip(1e-6)
    opening = np.ptp(points[..., 1], axis=1) / width
    threshold = float(np.quantile(opening, np.clip(neutral_quantile, 0.02, 0.50)))
    neutral_frames = opening <= threshold
    if int(neutral_frames.sum()) < 3:
        neutral_frames = np.ones(len(anchors), dtype=bool)
    neutral = np.median(anchors[neutral_frames], axis=0).astype(np.float32)
    return (anchors - neutral[None]).astype(np.float32), neutral


def apply_expression_anchor_to_projection_numpy(
    source_projection63: np.ndarray,
    source_expression_anchor3: np.ndarray,
    target_expression_anchor3: np.ndarray,
    face_scale: float,
) -> np.ndarray:
    """Replace source articulation translation while preserving source pose."""

    projection = np.asarray(source_projection63, dtype=np.float32).reshape(63).copy()
    rotation = projection[ROTATION_SLICE].reshape(3, 3)
    local_delta = (
        np.asarray(target_expression_anchor3, dtype=np.float32).reshape(3)
        - np.asarray(source_expression_anchor3, dtype=np.float32).reshape(3)
    ) * max(float(face_scale), 1e-6)
    camera_delta = local_delta @ rotation.T
    projection[ORIGIN_SLICE] += camera_delta.astype(np.float32)
    return projection


def _orthonormalize_rotation(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    left, _, right = np.linalg.svd(matrix)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1.0
        rotation = left @ right
    return rotation.astype(np.float32)


class CanonicalFacePoseEstimator:
    """Estimate canonical-face-to-camera rotation in FaceMesh xyz space."""

    def __init__(self, face_landmarker_model: str | Path):
        from mediapipe.tasks.cc.vision.face_geometry.proto import (
            geometry_pipeline_metadata_pb2,
        )

        with zipfile.ZipFile(face_landmarker_model) as archive:
            payload = archive.read(
                "geometry_pipeline_metadata_landmarks.binarypb"
            )
        metadata = geometry_pipeline_metadata_pb2.GeometryPipelineMetadata()
        metadata.ParseFromString(payload)
        vertices = np.asarray(
            metadata.canonical_mesh.vertex_buffer,
            dtype=np.float64,
        ).reshape(-1, 5)
        anchor_ids = np.asarray(
            [
                reference.landmark_id
                for reference in metadata.procrustes_landmark_basis
            ],
            dtype=np.int32,
        )
        weights = np.asarray(
            [
                reference.weight
                for reference in metadata.procrustes_landmark_basis
            ],
            dtype=np.float64,
        )
        self.canonical_anchors = vertices[anchor_ids, :3]
        self.anchor_ids = anchor_ids
        self.weights = weights / max(float(weights.sum()), 1e-12)

    def estimate(self, landmarks_xyz: np.ndarray) -> np.ndarray:
        points = np.asarray(landmarks_xyz, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] <= int(self.anchor_ids.max()):
            raise ValueError(
                f"Expected MediaPipe face landmarks [>=468, 3], got "
                f"{points.shape}"
            )
        observed = points[self.anchor_ids, :3].copy()
        observed[:, 1:] *= -1.0
        source = self.canonical_anchors
        source_center = np.sum(source * self.weights[:, None], axis=0)
        target_center = np.sum(observed * self.weights[:, None], axis=0)
        source_centered = source - source_center
        target_centered = observed - target_center
        covariance = (
            source_centered * self.weights[:, None]
        ).T @ target_centered
        left, _, right = np.linalg.svd(covariance)
        rotation = right.T @ left.T
        if np.linalg.det(rotation) < 0:
            right[-1] *= -1.0
            rotation = right.T @ left.T
        return _orthonormalize_rotation(rotation)


def interpolate_rotations(
    rotations: list[np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray, int]:
    valid = np.asarray(
        [rotation is not None for rotation in rotations],
        dtype=bool,
    )
    if not valid.any():
        raise RuntimeError("No valid MediaPipe facial transformation matrices")
    valid_indices = np.flatnonzero(valid)
    matrices = np.stack(
        [
            _orthonormalize_rotation(rotations[index])
            for index in valid_indices
        ],
        axis=0,
    )
    if len(valid_indices) == 1:
        output = np.repeat(matrices, len(rotations), axis=0)
    else:
        slerp = Slerp(
            valid_indices.astype(np.float64),
            Rotation.from_matrix(matrices.astype(np.float64)),
        )
        query = np.clip(
            np.arange(len(rotations), dtype=np.float64),
            float(valid_indices[0]),
            float(valid_indices[-1]),
        )
        output = slerp(query).as_matrix().astype(np.float32)
    missing_runs: list[int] = []
    current = 0
    for is_valid in valid:
        if is_valid:
            if current:
                missing_runs.append(current)
            current = 0
        else:
            current += 1
    if current:
        missing_runs.append(current)
    return output, valid, max(missing_runs, default=0)


def canonical_align_2d(
    points: np.ndarray,
    left_corner: int,
    right_corner: int,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    center = 0.5 * (points[left_corner] + points[right_corner])
    delta = points[right_corner] - points[left_corner]
    angle = math.atan2(float(delta[1]), float(delta[0]))
    cosine, sine = math.cos(-angle), math.sin(-angle)
    rotation = np.asarray(
        [[cosine, -sine], [sine, cosine]],
        dtype=np.float32,
    )
    width = max(float(np.linalg.norm(delta)), 1e-6)
    canonical = ((points - center) @ rotation.T) / width
    alignment5 = np.asarray(
        [
            float(center[0]),
            float(center[1]),
            width,
            math.sin(angle),
            math.cos(angle),
        ],
        dtype=np.float32,
    )
    return canonical.astype(np.float32), alignment5


def compose_original_to_roi_affine(
    face_affine: np.ndarray,
    mouth_box: tuple[int, int, int, int],
    roi_size: int,
) -> np.ndarray:
    x, y, width, height = mouth_box
    face_h = np.eye(3, dtype=np.float64)
    face_h[:2] = np.asarray(face_affine, dtype=np.float64).reshape(2, 3)
    crop_h = np.asarray(
        [
            [float(roi_size) / width, 0.0, -x * float(roi_size) / width],
            [0.0, float(roi_size) / height, -y * float(roi_size) / height],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return (crop_h @ face_h)[:2].astype(np.float32)


def pack_projection63(
    rotation: np.ndarray,
    origin_camera: np.ndarray,
    frontal_alignment5: np.ndarray,
    frontal_depth40: np.ndarray,
    original_to_roi_affine: np.ndarray,
) -> np.ndarray:
    projection = np.concatenate(
        [
            _orthonormalize_rotation(rotation).reshape(-1),
            np.asarray(origin_camera, dtype=np.float32).reshape(3),
            np.asarray(frontal_alignment5, dtype=np.float32).reshape(5),
            np.asarray(frontal_depth40, dtype=np.float32).reshape(40),
            np.asarray(original_to_roi_affine, dtype=np.float32).reshape(6),
        ],
        axis=0,
    ).astype(np.float32)
    if projection.shape != (MOUTH_PROJECTION63_DIM,):
        raise RuntimeError(f"Invalid projection shape: {projection.shape}")
    return projection


def frontalize_lips_to_2d(
    lip_points_xyz: np.ndarray,
    face_rotation: np.ndarray,
    original_to_roi_affine: np.ndarray,
    left_corner: int,
    right_corner: int,
) -> tuple[np.ndarray, np.ndarray]:
    lips = np.asarray(lip_points_xyz, dtype=np.float32).reshape(40, 3)
    rotation = _orthonormalize_rotation(face_rotation)
    camera = lips.copy()
    camera[:, 1:] *= -1.0
    origin = 0.5 * (camera[left_corner] + camera[right_corner])
    frontal3d = (camera - origin) @ rotation
    frontal2d = np.stack(
        [frontal3d[:, 0], -frontal3d[:, 1]],
        axis=1,
    )
    canonical, frontal_alignment5 = canonical_align_2d(
        frontal2d,
        left_corner,
        right_corner,
    )
    projection63 = pack_projection63(
        rotation,
        origin,
        frontal_alignment5,
        frontal3d[:, 2],
        original_to_roi_affine,
    )
    return canonical, projection63


def project_frontal2d_to_roi_numpy(
    canonical_points: np.ndarray,
    projection63: np.ndarray,
) -> np.ndarray:
    points = np.asarray(canonical_points, dtype=np.float32).reshape(40, 2)
    projection = np.asarray(projection63, dtype=np.float32).reshape(
        MOUTH_PROJECTION63_DIM
    )
    rotation = projection[ROTATION_SLICE].reshape(3, 3)
    origin = projection[ORIGIN_SLICE]
    alignment = projection[FRONTAL_ALIGNMENT_SLICE]
    depth = projection[DEPTH_SLICE]
    affine = projection[ROI_AFFINE_SLICE].reshape(2, 3)

    center = alignment[:2]
    scale = max(abs(float(alignment[2])), 1e-6)
    sine, cosine = float(alignment[3]), float(alignment[4])
    norm = max(math.hypot(sine, cosine), 1e-6)
    sine, cosine = sine / norm, cosine / norm
    x = points[:, 0] * cosine - points[:, 1] * sine
    y = points[:, 0] * sine + points[:, 1] * cosine
    frontal2d = center + scale * np.stack([x, y], axis=1)
    frontal3d = np.stack(
        [frontal2d[:, 0], -frontal2d[:, 1], depth],
        axis=1,
    )
    camera = frontal3d @ rotation.T + origin
    original_xy = np.stack([camera[:, 0], -camera[:, 1]], axis=1)
    return (
        original_xy @ affine[:, :2].T + affine[:, 2]
    ).astype(np.float32)


class FaceTransformDetector:
    def __init__(self, model_path: str | Path, fps: float = 25.0):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core import base_options

        self.mp = mp
        self.vision = vision
        self.frame_duration_ms = 1000.0 / max(float(fps), 1e-6)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options.BaseOptions(
                model_asset_buffer=Path(model_path).read_bytes()
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        self.landmarker.close()

    def detect(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
    ) -> np.ndarray | None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=rgb,
        )
        timestamp_ms = int(round(frame_index * self.frame_duration_ms))
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        if not result.facial_transformation_matrixes:
            return None
        matrix = np.asarray(
            result.facial_transformation_matrixes[0],
            dtype=np.float32,
        )
        return _orthonormalize_rotation(matrix[:3, :3])

    def __enter__(self) -> "FaceTransformDetector":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
