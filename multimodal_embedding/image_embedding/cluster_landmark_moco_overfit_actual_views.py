import argparse
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import cv2
import numpy as np
from tqdm import tqdm

try:
    import mediapipe as mp
    _MP_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - runtime dependency
    mp = None
    _MP_IMPORT_ERROR = exc

try:
    from scipy.optimize import linear_sum_assignment
    _SCIPY_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - runtime dependency
    linear_sum_assignment = None
    _SCIPY_IMPORT_ERROR = exc

import cluster_landmark_moco_overfit as base
from alignment import CanonicalAligner
from calculate_teeth_score import FaceAligner, TeethDetector


VALID_VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv", ".webm"}

# 40 lip points from MediaPipe Face Mesh (commonly used set)
MEDIAPIPE_LIP_IDXS_40 = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 308, 324, 318, 402, 317, 14, 87, 178, 88,
    95, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    415, 310, 311, 312, 13, 82, 81, 80, 191, 78,
]
MP_LEFT_CORNER_POS = MEDIAPIPE_LIP_IDXS_40.index(61)
MP_RIGHT_CORNER_POS = MEDIAPIPE_LIP_IDXS_40.index(291)


@dataclass
class CFG(base.CFG):
    # Raw data
    actual_root: str = r"D:\dataset\actual"
    views: Tuple[str, ...] = ("C", "D", "E", "F", "G", "H", "I")

    # Preprocess output roots
    preprocess_root: str = "data/processed/actual_views_cdefghi_v4(epoch=300)"
    landmark_raw_subdir: str = "landmarks"
    landmark_final_subdir: str = "landmarks_final_fix"
    image_subdir: str = "image_landmarks"
    canonical_subdir: str = "landmarks_canonical"

    # MediaPipe
    mp_static_image_mode: bool = False
    mp_max_num_faces: int = 1
    mp_refine_landmarks: bool = True
    mp_min_detection_confidence: float = 0.5
    mp_min_face_presence_confidence: float = 0.5
    mp_min_tracking_confidence: float = 0.5
    mp_face_landmarker_model: str = ""
    mp_auto_download_model: bool = True

    # Legacy ordering reference
    legacy_template_root: str = "data/processed/landmarks"
    legacy_template_path: str = ""
    save_permutation: bool = True

    # Frame extraction
    frame_stride: int = 1
    start_frame: int = 0
    max_frames_per_video: int = 0  # 0 = all frames
    max_videos: int = 0  # 0 = all videos
    max_total_samples: int = 100000  # 0 = unlimited

    # Mouth crop
    mouth_crop_scale_x: float = 1.8
    mouth_crop_scale_y: float = 1.8
    mouth_crop_min_size: int = 64
    mouth_crop_size: int = 256  # 0 keeps original crop size
    jpeg_quality: int = 95

    # I/O behavior
    overwrite_preprocessed: bool = False
    save_canonical_landmarks: bool = False
    save_raw_landmarks: bool = False

    # Subset-from-existing mode (no landmark re-extraction)
    subset_from_existing: bool = False
    source_preprocessed_root: str = ""
    subset_target_samples: int = 0
    subset_seed: int = 42
    subset_link_mode: str = "hardlink"  # hardlink | copy
    subset_include_raw: bool = False
    subset_include_canonical: bool = False

    # Runtime controls
    preprocess_only: bool = False
    train_only: bool = True

    # Safer default on Windows for very large cached datasets.
    num_workers: int = 0

    def __post_init__(self):
        pre_root = Path(self.preprocess_root)

        self.landmark_raw_root = str(pre_root / self.landmark_raw_subdir)
        self.npy_root = str(pre_root / self.landmark_final_subdir)
        self.img_root = str(pre_root / self.image_subdir)
        self.canonical_root = str(pre_root / self.canonical_subdir)
        self.out_root = str(pre_root / "moco_landmark_out_teeth_overfit_actual_views_cdefghi_v5")

        # Keep the same input convention as base script.
        self.input_dim = 81 if self.use_teeth else 80


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def resolve_face_landmarker_model_path(cfg: CFG) -> Path:
    if cfg.mp_face_landmarker_model:
        p = Path(cfg.mp_face_landmarker_model)
        if not p.exists():
            raise FileNotFoundError(f"mp_face_landmarker_model not found: {p}")
        return p

    model_dir = Path(cfg.preprocess_root) / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "face_landmarker.task"
    if model_path.exists():
        return model_path

    if not cfg.mp_auto_download_model:
        raise FileNotFoundError(
            f"Face landmarker model not found at {model_path}. "
            "Provide --mp-face-landmarker-model or enable auto download."
        )

    urls = [
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    ]
    last_err: Optional[Exception] = None
    for url in urls:
        try:
            print(f"Downloading face landmarker model from: {url}")
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            if len(data) < 1024:
                raise RuntimeError(f"Downloaded file too small ({len(data)} bytes)")
            model_path.write_bytes(data)
            print(f"Saved model to: {model_path}")
            return model_path
        except Exception as exc:
            last_err = exc
            continue

    raise RuntimeError(
        "Failed to download MediaPipe Face Landmarker model automatically. "
        "Provide --mp-face-landmarker-model <path/to/face_landmarker.task>."
    ) from last_err


class MediaPipeMouthExtractor:
    def __init__(self, cfg: CFG):
        self.cfg = cfg
        self.backend = ""
        self.face_mesh = None
        self.landmarker = None
        self.tasks_vision = None

    def __enter__(self):
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=self.cfg.mp_static_image_mode,
                max_num_faces=self.cfg.mp_max_num_faces,
                refine_landmarks=self.cfg.mp_refine_landmarks,
                min_detection_confidence=self.cfg.mp_min_detection_confidence,
                min_tracking_confidence=self.cfg.mp_min_tracking_confidence,
            )
            self.backend = "solutions"
            print("MediaPipe backend: solutions.face_mesh")
            return self

        try:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core import base_options
        except Exception as exc:
            raise ImportError(
                "Could not import MediaPipe Tasks API. "
                "Install/update mediapipe package."
            ) from exc

        model_path = resolve_face_landmarker_model_path(self.cfg)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=self.cfg.mp_max_num_faces,
            min_face_detection_confidence=self.cfg.mp_min_detection_confidence,
            min_face_presence_confidence=self.cfg.mp_min_face_presence_confidence,
            min_tracking_confidence=self.cfg.mp_min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.tasks_vision = vision
        self.backend = "tasks.face_landmarker"
        print("MediaPipe backend: tasks.face_landmarker")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if self.face_mesh is not None:
                self.face_mesh.close()
        finally:
            self.face_mesh = None
        try:
            if self.landmarker is not None:
                self.landmarker.close()
        finally:
            self.landmarker = None
        return False

    def extract(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self.backend == "solutions.face_mesh":
            result = self.face_mesh.process(rgb)
            if not result.multi_face_landmarks:
                return None
            lm = result.multi_face_landmarks[0].landmark
            if len(lm) <= max(MEDIAPIPE_LIP_IDXS_40):
                return None
            pts = np.zeros((40, 2), dtype=np.float32)
            for i, idx in enumerate(MEDIAPIPE_LIP_IDXS_40):
                pts[i, 0] = float(lm[idx].x * w)
                pts[i, 1] = float(lm[idx].y * h)
            return pts

        if self.backend == "tasks.face_landmarker":
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self.landmarker.detect(mp_image)
            if not result.face_landmarks:
                return None
            lm = result.face_landmarks[0]
            if len(lm) <= max(MEDIAPIPE_LIP_IDXS_40):
                return None
            pts = np.zeros((40, 2), dtype=np.float32)
            for i, idx in enumerate(MEDIAPIPE_LIP_IDXS_40):
                pts[i, 0] = float(lm[idx].x * w)
                pts[i, 1] = float(lm[idx].y * h)
            return pts

        raise RuntimeError("MediaPipe extractor not initialized.")


def find_view_videos(actual_root: Path, views: Sequence[str]) -> List[Tuple[str, str, str, Path]]:
    view_set = {v.upper() for v in views}
    records = []

    for subject_dir in sorted(actual_root.iterdir()):
        if not subject_dir.is_dir():
            continue
        subject_id = subject_dir.name

        for clip_dir in sorted(subject_dir.iterdir()):
            if not clip_dir.is_dir():
                continue
            clip_id = clip_dir.name
            videos_dir = clip_dir / "videos"
            if not videos_dir.exists():
                continue

            for video_path in sorted(videos_dir.iterdir()):
                if not video_path.is_file():
                    continue
                if video_path.suffix.lower() not in VALID_VIDEO_EXTS:
                    continue
                view = video_path.stem.upper()
                if view not in view_set:
                    continue
                records.append((subject_id, clip_id, view, video_path))

    return records


def _resolve_existing_image_path(src_img_root: Path, rel_npy: Path) -> Optional[Path]:
    rel_no_ext = rel_npy.with_suffix("")
    for ext in [".jpg", ".png", ".jpeg", ".webp", ".bmp"]:
        cand = src_img_root / rel_no_ext.with_suffix(ext)
        if cand.exists():
            return cand
    return None


def _materialize_file(src: Path, dst: Path, link_mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "skip"

    if link_mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlink"
        except Exception:
            shutil.copy2(src, dst)
            return "copy_fallback"

    if link_mode == "copy":
        shutil.copy2(src, dst)
        return "copy"

    raise ValueError(f"Unsupported subset link mode: {link_mode}")


def build_subset_from_existing_preprocessed(cfg: CFG):
    src_root = Path(cfg.source_preprocessed_root) if cfg.source_preprocessed_root else Path(cfg.preprocess_root)
    dst_root = Path(cfg.preprocess_root)

    try:
        same_root = (src_root.resolve() == dst_root.resolve())
    except Exception:
        same_root = (str(src_root) == str(dst_root))

    if same_root:
        raise ValueError(
            "subset mode requires different source/destination roots. "
            "Set --source-preprocessed-root to existing dataset and --preprocess-root to new subset root."
        )

    src_final_root = src_root / cfg.landmark_final_subdir
    src_img_root = src_root / cfg.image_subdir
    src_raw_root = src_root / cfg.landmark_raw_subdir
    src_canon_root = src_root / cfg.canonical_subdir

    if not src_final_root.exists():
        raise FileNotFoundError(f"Source final landmark root not found: {src_final_root}")
    if not src_img_root.exists():
        raise FileNotFoundError(f"Source image root not found: {src_img_root}")

    target_samples = int(cfg.subset_target_samples)
    if target_samples <= 0:
        if cfg.max_total_samples > 0:
            target_samples = int(cfg.max_total_samples)
        else:
            raise ValueError("Set --subset-target-samples (or --max-total-samples) to a positive integer.")

    if cfg.subset_link_mode not in {"hardlink", "copy"}:
        raise ValueError("--subset-link-mode must be one of: hardlink, copy")

    dst_final_root = Path(cfg.npy_root)
    dst_img_root = Path(cfg.img_root)
    dst_raw_root = Path(cfg.landmark_raw_root)
    dst_canon_root = Path(cfg.canonical_root)
    dst_final_root.mkdir(parents=True, exist_ok=True)
    dst_img_root.mkdir(parents=True, exist_ok=True)
    if cfg.subset_include_raw:
        dst_raw_root.mkdir(parents=True, exist_ok=True)
    if cfg.subset_include_canonical:
        dst_canon_root.mkdir(parents=True, exist_ok=True)

    print("Building subset from existing preprocessed files...")
    print(f"  source root        : {src_root}")
    print(f"  destination root   : {dst_root}")
    print(f"  target samples     : {target_samples}")
    print(f"  subset seed        : {cfg.subset_seed}")
    print(f"  link mode          : {cfg.subset_link_mode}")
    print(f"  include raw        : {cfg.subset_include_raw}")
    print(f"  include canonical  : {cfg.subset_include_canonical}")

    rng = random.Random(cfg.subset_seed)
    reservoir: List[Tuple[Path, Path, Path]] = []
    total_valid = 0
    total_scanned = 0
    total_missing_img = 0

    for npy_path in tqdm(src_final_root.rglob("*.npy"), desc="Scanning source .npy"):
        total_scanned += 1
        rel = npy_path.relative_to(src_final_root)
        img_path = _resolve_existing_image_path(src_img_root, rel)
        if img_path is None:
            total_missing_img += 1
            continue

        total_valid += 1
        item = (rel, npy_path, img_path)
        if len(reservoir) < target_samples:
            reservoir.append(item)
        else:
            j = rng.randrange(total_valid)
            if j < target_samples:
                reservoir[j] = item

    if total_valid == 0:
        raise RuntimeError("No valid (landmark_final_fix + matching image) pairs found in source root.")

    selected = reservoir
    print(
        f"Scan complete | scanned={total_scanned}, valid_pairs={total_valid}, "
        f"missing_img={total_missing_img}, selected={len(selected)}"
    )

    copied_final = 0
    copied_img = 0
    copied_raw = 0
    copied_canon = 0
    link_fallbacks = 0

    for rel, src_npy, src_img in tqdm(selected, desc="Materializing subset"):
        dst_npy = dst_final_root / rel
        dst_img = dst_img_root / rel.with_suffix(src_img.suffix)

        r1 = _materialize_file(src_npy, dst_npy, cfg.subset_link_mode)
        r2 = _materialize_file(src_img, dst_img, cfg.subset_link_mode)
        if r1 == "copy_fallback" or r2 == "copy_fallback":
            link_fallbacks += 1
        if r1 != "skip":
            copied_final += 1
        if r2 != "skip":
            copied_img += 1

        if cfg.subset_include_raw:
            src_raw = src_raw_root / rel
            if src_raw.exists():
                dst_raw = dst_raw_root / rel
                rr = _materialize_file(src_raw, dst_raw, cfg.subset_link_mode)
                if rr == "copy_fallback":
                    link_fallbacks += 1
                if rr != "skip":
                    copied_raw += 1

        if cfg.subset_include_canonical:
            src_canon = src_canon_root / rel
            if src_canon.exists():
                dst_canon = dst_canon_root / rel
                rc = _materialize_file(src_canon, dst_canon, cfg.subset_link_mode)
                if rc == "copy_fallback":
                    link_fallbacks += 1
                if rc != "skip":
                    copied_canon += 1

    print("\nSubset summary")
    print(f"  selected samples    : {len(selected)}")
    print(f"  copied final npy    : {copied_final}")
    print(f"  copied images       : {copied_img}")
    if cfg.subset_include_raw:
        print(f"  copied raw npy      : {copied_raw}")
    if cfg.subset_include_canonical:
        print(f"  copied canonical    : {copied_canon}")
    if cfg.subset_link_mode == "hardlink":
        print(f"  hardlink fallback   : {link_fallbacks}")
    print(f"  subset npy_root     : {dst_final_root}")
    print(f"  subset img_root     : {dst_img_root}")


def crop_mouth(
    frame_bgr: np.ndarray,
    mouth_points: np.ndarray,
    scale_x: float,
    scale_y: float,
    min_size: int,
    target_size: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    h, w = frame_bgr.shape[:2]
    min_xy = mouth_points.min(axis=0)
    max_xy = mouth_points.max(axis=0)

    cx, cy = (min_xy + max_xy) * 0.5
    bw = max(1.0, float(max_xy[0] - min_xy[0]))
    bh = max(1.0, float(max_xy[1] - min_xy[1]))

    crop_w = max(float(min_size), bw * scale_x)
    crop_h = max(float(min_size), bh * scale_y)

    x1 = int(round(cx - crop_w * 0.5))
    y1 = int(round(cy - crop_h * 0.5))
    x2 = int(round(cx + crop_w * 0.5))
    y2 = int(round(cy + crop_h * 0.5))

    x1 = _clamp(x1, 0, w - 1)
    y1 = _clamp(y1, 0, h - 1)
    x2 = _clamp(x2, 1, w)
    y2 = _clamp(y2, 1, h)
    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    points = mouth_points.copy().astype(np.float32)
    points[:, 0] -= float(x1)
    points[:, 1] -= float(y1)

    if target_size > 0:
        ch, cw = crop.shape[:2]
        if ch <= 1 or cw <= 1:
            return None
        sx = float(target_size) / float(cw)
        sy = float(target_size) / float(ch)
        points[:, 0] *= sx
        points[:, 1] *= sy
        crop = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    return crop, points


def load_legacy_template(cfg: CFG) -> Tuple[np.ndarray, Path]:
    if cfg.legacy_template_path:
        p = Path(cfg.legacy_template_path)
        if not p.exists():
            raise FileNotFoundError(f"legacy_template_path not found: {p}")
        arr = np.load(p).astype(np.float32).flatten()
        if arr.size < 80:
            raise ValueError(f"Template at {p} has invalid size: {arr.size}")
        return arr[:80].reshape(40, 2), p

    root = Path(cfg.legacy_template_root)
    if not root.exists():
        raise FileNotFoundError(f"legacy_template_root not found: {root}")

    for p in root.rglob("*.npy"):
        try:
            arr = np.load(p).astype(np.float32).flatten()
        except Exception:
            continue
        if arr.size >= 80:
            return arr[:80].reshape(40, 2), p

    raise RuntimeError(f"No valid template .npy found in: {root}")


def find_first_valid_mp_mouth40(cfg: CFG, videos: Sequence[Tuple[str, str, str, Path]], extractor: MediaPipeMouthExtractor):
    for _, _, _, video_path in videos:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            continue

        frame_idx = -1
        sample_limit = 300
        while sample_limit > 0:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            sample_limit -= 1

            if frame_idx < cfg.start_frame:
                continue
            if cfg.frame_stride > 1 and ((frame_idx - cfg.start_frame) % cfg.frame_stride != 0):
                continue

            pts = extractor.extract(frame)
            if pts is not None:
                cap.release()
                return pts, video_path, frame_idx

        cap.release()

    return None, None, None


def compute_mp_to_legacy_permutation(cfg: CFG, template_legacy40: np.ndarray, sample_mp40: np.ndarray) -> np.ndarray:
    if linear_sum_assignment is None:
        raise ImportError(
            "scipy is required for stable 40-point index mapping. Install with `pip install scipy`."
        ) from _SCIPY_IMPORT_ERROR

    legacy_aligner = CanonicalAligner(corner_idx=cfg.corner_idx)
    mp_aligner = CanonicalAligner(corner_idx=(MP_LEFT_CORNER_POS, MP_RIGHT_CORNER_POS))

    legacy_norm, _ = legacy_aligner.align(template_legacy40.astype(np.float32))
    mp_norm, _ = mp_aligner.align(sample_mp40.astype(np.float32))

    # cost[i, j]: distance from legacy index i to MediaPipe index j
    cost = np.linalg.norm(legacy_norm[:, None, :] - mp_norm[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)

    if len(rows) != 40:
        raise RuntimeError("Failed to compute full 40-point permutation.")

    perm = np.zeros(40, dtype=np.int32)
    perm[rows] = cols

    if len(set(perm.tolist())) != 40:
        raise RuntimeError("Invalid permutation: duplicate source indices detected.")

    assigned = cost[rows, cols]
    print(
        "Legacy index mapping fit cost | "
        f"mean={assigned.mean():.4f}, max={assigned.max():.4f}, min={assigned.min():.4f}"
    )
    print(
        f"Legacy corner idx ({cfg.corner_idx[0]}, {cfg.corner_idx[1]}) "
        f"<- MP idx ({perm[cfg.corner_idx[0]]}, {perm[cfg.corner_idx[1]]})"
    )
    return perm


def preprocess_actual_dataset(cfg: CFG):
    if mp is None:
        raise ImportError(
            "mediapipe is required for preprocessing. Install it with `pip install mediapipe`."
        ) from _MP_IMPORT_ERROR

    actual_root = Path(cfg.actual_root)
    if not actual_root.exists():
        raise FileNotFoundError(f"actual_root not found: {actual_root}")

    raw_root = Path(cfg.landmark_raw_root)
    final_root = Path(cfg.npy_root)
    img_root = Path(cfg.img_root)
    canonical_root = Path(cfg.canonical_root)

    if cfg.save_raw_landmarks:
        raw_root.mkdir(parents=True, exist_ok=True)
    final_root.mkdir(parents=True, exist_ok=True)
    img_root.mkdir(parents=True, exist_ok=True)
    if cfg.save_canonical_landmarks:
        canonical_root.mkdir(parents=True, exist_ok=True)

    videos = find_view_videos(actual_root, cfg.views)
    if not videos:
        print(f"No matching videos found in {actual_root} for views={cfg.views}")
        return
    if cfg.max_videos > 0:
        videos = videos[:cfg.max_videos]
        print(f"Applying max_videos cap: using first {len(videos)} videos.")

    print(f"Found {len(videos)} videos for views={cfg.views}")
    print(
        "Sampling config | "
        f"frame_stride={cfg.frame_stride}, "
        f"max_frames_per_video={cfg.max_frames_per_video}, "
        f"max_total_samples={cfg.max_total_samples}, "
        f"save_raw_landmarks={cfg.save_raw_landmarks}, "
        f"save_canonical_landmarks={cfg.save_canonical_landmarks}"
    )
    print("Initializing MediaPipe...")

    with MediaPipeMouthExtractor(cfg) as mp_extractor:
        template_legacy40, template_path = load_legacy_template(cfg)
        sample_mp40, sample_video, sample_frame = find_first_valid_mp_mouth40(cfg, videos, mp_extractor)
        if sample_mp40 is None:
            raise RuntimeError("Could not detect any valid mouth landmarks from the selected videos.")

        print(f"Loaded legacy template: {template_path}")
        print(f"First valid MediaPipe sample: {sample_video} (frame {sample_frame})")

        perm = compute_mp_to_legacy_permutation(cfg, template_legacy40, sample_mp40)
        if cfg.save_permutation:
            perm_path = Path(cfg.preprocess_root) / "mediapipe_to_legacy40_permutation.npy"
            np.save(perm_path, perm)
            print(f"Saved permutation to: {perm_path}")

        teeth_aligner = FaceAligner()
        teeth_aligner.left_corner_idx = int(cfg.corner_idx[0])
        teeth_aligner.right_corner_idx = int(cfg.corner_idx[1])
        teeth_detector = TeethDetector()
        canonical_aligner = CanonicalAligner(corner_idx=cfg.corner_idx)

        total_seen = 0
        total_saved = 0
        total_failed = 0
        total_skipped_existing = 0
        stop_due_to_total_cap = False

        for subject_id, clip_id, view, video_path in tqdm(videos, desc="Video files"):
            if stop_due_to_total_cap:
                break
            clip_tag = f"{subject_id}_{clip_id}_{view}"

            clip_raw_dir = raw_root / clip_tag
            clip_final_dir = final_root / clip_tag
            clip_img_dir = img_root / clip_tag
            clip_canon_dir = canonical_root / clip_tag

            if cfg.save_raw_landmarks:
                clip_raw_dir.mkdir(parents=True, exist_ok=True)
            clip_final_dir.mkdir(parents=True, exist_ok=True)
            clip_img_dir.mkdir(parents=True, exist_ok=True)
            if cfg.save_canonical_landmarks:
                clip_canon_dir.mkdir(parents=True, exist_ok=True)

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                total_failed += 1
                continue

            frame_idx = -1
            kept_from_video = 0
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                frame_idx += 1
                if frame_idx < cfg.start_frame:
                    continue
                if cfg.frame_stride > 1 and ((frame_idx - cfg.start_frame) % cfg.frame_stride != 0):
                    continue
                if cfg.max_frames_per_video > 0 and kept_from_video >= cfg.max_frames_per_video:
                    break
                if cfg.max_total_samples > 0 and total_saved >= cfg.max_total_samples:
                    stop_due_to_total_cap = True
                    break

                total_seen += 1
                stem = f"{clip_tag}_f{frame_idx:06d}"
                out_img = clip_img_dir / f"{stem}.jpg"
                out_raw = clip_raw_dir / f"{stem}.npy"
                out_final = clip_final_dir / f"{stem}.npy"
                out_canon = clip_canon_dir / f"{stem}.npy"

                already_done = out_img.exists() and out_final.exists()
                if cfg.save_canonical_landmarks:
                    already_done = already_done and out_canon.exists()

                if already_done and not cfg.overwrite_preprocessed:
                    total_skipped_existing += 1
                    kept_from_video += 1
                    continue

                mp_mouth40 = mp_extractor.extract(frame_bgr)
                if mp_mouth40 is None:
                    total_failed += 1
                    continue

                # Reorder MediaPipe points to the legacy 40-index convention.
                mouth40_abs = mp_mouth40[perm]

                cropped = crop_mouth(
                    frame_bgr,
                    mouth_points=mouth40_abs,
                    scale_x=cfg.mouth_crop_scale_x,
                    scale_y=cfg.mouth_crop_scale_y,
                    min_size=cfg.mouth_crop_min_size,
                    target_size=cfg.mouth_crop_size,
                )
                if cropped is None:
                    total_failed += 1
                    continue

                crop_img, mouth40 = cropped

                try:
                    aligned_img, aligned_lm = teeth_aligner.align(crop_img, mouth40)
                    teeth_score = teeth_detector.get_robust_teeth_score(aligned_img, aligned_lm, debug=False)
                except Exception:
                    teeth_score = 0.0

                packed = np.concatenate(
                    [mouth40.reshape(-1), np.array([teeth_score], dtype=np.float32)],
                    axis=0,
                ).astype(np.float32)

                ok_write = cv2.imwrite(
                    str(out_img),
                    crop_img,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.jpeg_quality)],
                )
                if not ok_write:
                    total_failed += 1
                    continue

                if cfg.save_raw_landmarks:
                    np.save(out_raw, mouth40.astype(np.float32))
                np.save(out_final, packed)

                if cfg.save_canonical_landmarks:
                    canonical40, _ = canonical_aligner.align(mouth40)
                    np.save(out_canon, canonical40.astype(np.float32))

                total_saved += 1
                kept_from_video += 1

            cap.release()

    print("\nPreprocess summary")
    print(f"  total sampled frames : {total_seen}")
    print(f"  saved                : {total_saved}")
    print(f"  failed/no-face       : {total_failed}")
    print(f"  skipped(existing)    : {total_skipped_existing}")
    if cfg.max_total_samples > 0:
        print(f"  max_total_samples    : {cfg.max_total_samples}")
        if total_saved >= cfg.max_total_samples:
            print("  stop reason          : reached max_total_samples")
    if cfg.save_raw_landmarks:
        print(f"  landmark raw root    : {raw_root}")
    else:
        print("  landmark raw root    : skipped (save_raw_landmarks=False)")
    print(f"  landmark final root  : {final_root}")
    print(f"  image root           : {img_root}")
    if cfg.save_canonical_landmarks:
        print(f"  canonical root       : {canonical_root}")
    else:
        print("  canonical root       : skipped (save_canonical_landmarks=False)")


def apply_args(cfg: CFG, args: argparse.Namespace) -> CFG:
    if args.actual_root:
        cfg.actual_root = args.actual_root
    if args.preprocess_root:
        cfg.preprocess_root = args.preprocess_root
    if args.views:
        cfg.views = tuple(v.upper() for v in args.views)
    if args.legacy_template_root:
        cfg.legacy_template_root = args.legacy_template_root
    if args.legacy_template_path:
        cfg.legacy_template_path = args.legacy_template_path
    if args.source_preprocessed_root:
        cfg.source_preprocessed_root = args.source_preprocessed_root

    if args.frame_stride is not None:
        cfg.frame_stride = max(1, args.frame_stride)
    if args.start_frame is not None:
        cfg.start_frame = max(0, args.start_frame)
    if args.max_frames_per_video is not None:
        cfg.max_frames_per_video = max(0, args.max_frames_per_video)
    if args.max_videos is not None:
        cfg.max_videos = max(0, args.max_videos)
    if args.max_total_samples is not None:
        cfg.max_total_samples = max(0, args.max_total_samples)
    if args.subset_target_samples is not None:
        cfg.subset_target_samples = max(0, args.subset_target_samples)
    if args.subset_seed is not None:
        cfg.subset_seed = int(args.subset_seed)
    if args.subset_link_mode:
        cfg.subset_link_mode = str(args.subset_link_mode).lower()

    if args.epochs is not None:
        cfg.epochs = max(1, args.epochs)
    if args.batch_size is not None:
        cfg.batch_size = max(1, args.batch_size)
    if args.k is not None:
        cfg.k = max(2, args.k)
    if args.eval_interval is not None:
        cfg.eval_interval = max(1, args.eval_interval)
    if args.num_workers is not None:
        cfg.num_workers = max(0, args.num_workers)

    if args.overwrite_preprocessed:
        cfg.overwrite_preprocessed = True
    if args.preprocess_only:
        cfg.preprocess_only = True
    if args.train_only:
        cfg.train_only = True
    if args.subset_from_existing:
        cfg.subset_from_existing = True
    if args.no_canonical:
        cfg.save_canonical_landmarks = False
    if args.save_canonical:
        cfg.save_canonical_landmarks = True
    if args.save_raw_landmarks:
        cfg.save_raw_landmarks = True
    if args.subset_include_raw:
        cfg.subset_include_raw = True
    if args.subset_include_canonical:
        cfg.subset_include_canonical = True
    if args.no_teeth:
        cfg.use_teeth = False
        cfg.input_dim = 80

    if args.mp_min_detection_confidence is not None:
        cfg.mp_min_detection_confidence = float(args.mp_min_detection_confidence)
    if args.mp_min_face_presence_confidence is not None:
        cfg.mp_min_face_presence_confidence = float(args.mp_min_face_presence_confidence)
    if args.mp_min_tracking_confidence is not None:
        cfg.mp_min_tracking_confidence = float(args.mp_min_tracking_confidence)
    if args.mp_no_refine_landmarks:
        cfg.mp_refine_landmarks = False
    if args.mp_face_landmarker_model:
        cfg.mp_face_landmarker_model = args.mp_face_landmarker_model
    if args.mp_no_auto_download_model:
        cfg.mp_auto_download_model = False

    # Recompute path fields if preprocess_root changed.
    cfg.__post_init__()
    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess D:\\dataset\\actual (views C~I) with MediaPipe into landmarks_final_fix and "
            "run the same MoCo clustering pipeline as cluster_landmark_moco_overfit.py"
        )
    )

    parser.add_argument("--actual-root", type=str, default=None)
    parser.add_argument("--preprocess-root", type=str, default=None)
    parser.add_argument("--source-preprocessed-root", type=str, default=None)
    parser.add_argument("--views", type=str, nargs="+", default=None)
    parser.add_argument("--legacy-template-root", type=str, default=None)
    parser.add_argument("--legacy-template-path", type=str, default=None)

    parser.add_argument("--frame-stride", type=int, default=None)
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--max-frames-per-video", type=int, default=None)
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--max-total-samples", type=int, default=None)
    parser.add_argument("--subset-target-samples", type=int, default=None)
    parser.add_argument("--subset-seed", type=int, default=None)
    parser.add_argument("--subset-link-mode", type=str, choices=["hardlink", "copy"], default=None)

    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)

    parser.add_argument("--mp-min-detection-confidence", type=float, default=None)
    parser.add_argument("--mp-min-face-presence-confidence", type=float, default=None)
    parser.add_argument("--mp-min-tracking-confidence", type=float, default=None)
    parser.add_argument("--mp-no-refine-landmarks", action="store_true")
    parser.add_argument("--mp-face-landmarker-model", type=str, default=None)
    parser.add_argument("--mp-no-auto-download-model", action="store_true")

    parser.add_argument("--overwrite-preprocessed", action="store_true")
    parser.add_argument("--subset-from-existing", action="store_true")
    parser.add_argument("--subset-include-raw", action="store_true")
    parser.add_argument("--subset-include-canonical", action="store_true")
    parser.add_argument("--preprocess-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--no-canonical", action="store_true")
    parser.add_argument("--save-canonical", action="store_true")
    parser.add_argument("--save-raw-landmarks", action="store_true")
    parser.add_argument("--no-teeth", action="store_true")
    return parser


def train_moco_landmark_with_safe_dataloader(cfg: CFG):
    """
    Keep base training logic identical, but make DataLoader kwargs safe when
    num_workers == 0 (single-process loading on Windows).
    """
    original_dataloader = base.DataLoader

    def _safe_dataloader(*args, **kwargs):
        nw = kwargs.get("num_workers", 0)
        if nw == 0:
            kwargs.pop("prefetch_factor", None)
            if kwargs.get("persistent_workers", False):
                kwargs["persistent_workers"] = False
        return original_dataloader(*args, **kwargs)

    base.DataLoader = _safe_dataloader
    try:
        base.train_moco_landmark(cfg)
    finally:
        base.DataLoader = original_dataloader


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    cfg = CFG()
    cfg = apply_args(cfg, args)

    if cfg.preprocess_only and cfg.train_only:
        raise ValueError("Cannot set both --preprocess-only and --train-only.")

    os.makedirs(cfg.out_root, exist_ok=True)

    if not cfg.train_only:
        preprocess_actual_dataset(cfg)

    if not cfg.preprocess_only:
        print("\nStarting MoCo training + clustering with base pipeline...")
        print(f"  npy_root : {cfg.npy_root}")
        print(f"  img_root : {cfg.img_root}")
        print(f"  out_root : {cfg.out_root}")
        train_moco_landmark_with_safe_dataloader(cfg)
        base.save_cluster_images(cfg)


if __name__ == "__main__":
    main()
