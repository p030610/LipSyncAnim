from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


MEDIAPIPE_NOSE_INDICES = (
    1,
    2,
    4,
    5,
    6,
    45,
    51,
    94,
    97,
    98,
    168,
    195,
    197,
    275,
    278,
    279,
    281,
    294,
    326,
    327,
    344,
    360,
    420,
    440,
)


def detect_mediapipe_nose_points(
    frames_bgr: list[np.ndarray],
    model_path: Path,
    fps: float,
    min_detection_confidence: float = 0.35,
    min_presence_confidence: float = 0.35,
    min_tracking_confidence: float = 0.35,
) -> list[np.ndarray | None]:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    model_path = model_path.resolve()
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=float(min_detection_confidence),
        min_face_presence_confidence=float(min_presence_confidence),
        min_tracking_confidence=float(min_tracking_confidence),
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    results: list[np.ndarray | None] = []
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for index, frame in enumerate(frames_bgr):
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(round(index * 1000.0 / max(float(fps), 1.0e-6)))
            result = landmarker.detect_for_video(image, timestamp_ms)
            if not result.face_landmarks:
                results.append(None)
                continue
            landmarks = result.face_landmarks[0]
            points = np.asarray(
                [
                    (
                        np.clip(landmarks[point].x * width, 0.0, width - 1.0),
                        np.clip(landmarks[point].y * height, 0.0, height - 1.0),
                    )
                    for point in MEDIAPIPE_NOSE_INDICES
                ],
                dtype=np.float32,
            )
            results.append(points)
    return results
