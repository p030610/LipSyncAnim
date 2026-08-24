import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROI_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_TEACHER_DIR = PROJECT_ROOT / "data/processed/moco_landmark_out_teeth_overfit_k_64"
DEFAULT_TRAIN_ONLY_TEACHER_DIR = PROJECT_ROOT / "data/processed/moco_landmark_out_teeth_overfit_k_64_train_only"
PAT_ROI_STEM = re.compile(r"^(?P<video>P\d+_\d+)_f(?P<frame>\d+)$", re.IGNORECASE)
PAT_LANDMARK_STEM = re.compile(r"^crop_f(?P<frame>\d+)_p\d+_mask$", re.IGNORECASE)
PAT_VID = re.compile(r"(?<![A-Za-z0-9])P(\d+_\d+)(?![A-Za-z0-9])")
PAT_FRM = re.compile(r"(?:^|[\\/ _-])f(\d+)(?!\d)")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def resolve_num_workers(num_workers: int) -> int:
    if num_workers >= 0:
        return num_workers
    cpu_count = os.cpu_count() or 1
    if not torch.cuda.is_available():
        return min(4, max(cpu_count - 1, 0))
    return max(2, min(8, cpu_count // 2))


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    prefetch_factor: int = 4,
) -> DataLoader:
    resolved_workers = resolve_num_workers(num_workers)
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": resolved_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    if resolved_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = max(2, int(prefetch_factor))
    return DataLoader(**kwargs)


def letterbox_square(img: Image.Image, size: int, pad_value: int = 0) -> Image.Image:
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (size, size), (pad_value, pad_value, pad_value))
    scale = min(size / float(w), size / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), resample=Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (pad_value, pad_value, pad_value))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


class LetterboxSquare:
    def __init__(self, size: int, pad_value: int = 0):
        self.size = size
        self.pad_value = pad_value

    def __call__(self, img: Image.Image) -> Image.Image:
        return letterbox_square(img, self.size, self.pad_value)


def letterbox_tensor(img: torch.Tensor, size: int, pad_value: int = 0) -> torch.Tensor:
    if img.ndim == 2:
        img = img.unsqueeze(0)
    if img.shape[0] == 1:
        img = img.expand(3, -1, -1)
    elif img.shape[0] > 3:
        img = img[:3]

    _, h, w = img.shape
    if h <= 0 or w <= 0:
        return torch.full((3, size, size), float(pad_value), dtype=torch.float32)

    scale = min(size / float(w), size / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    if nh != h or nw != w:
        img = TF.resize(img, [nh, nw], antialias=True)

    canvas = torch.full((3, size, size), pad_value, dtype=img.dtype)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[:, top : top + nh, left : left + nw] = img
    return canvas.float().div_(255.0)


def get_runtime_device_summary() -> Tuple[str, Optional[float]]:
    if not torch.cuda.is_available():
        return "CPU", None
    props = torch.cuda.get_device_properties(0)
    return props.name, props.total_memory / float(1024**3)


def resolve_default_teacher_artifact_path(filename: str) -> Path:
    train_only_path = DEFAULT_TRAIN_ONLY_TEACHER_DIR / filename
    if train_only_path.exists():
        return train_only_path
    return DEFAULT_TEACHER_DIR / filename


def parse_roi_path(path: Path) -> Optional[Tuple[str, str, int]]:
    match = PAT_ROI_STEM.match(path.stem)
    if match is None:
        return None
    video_id = match.group("video")
    frame_idx = int(match.group("frame"))
    subject_id = video_id.split("_")[0]
    return video_id, subject_id, frame_idx


def build_roi_map(roi_root: Path) -> Dict[Tuple[str, int], Path]:
    roi_map: Dict[Tuple[str, int], Path] = {}
    for path in roi_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in ROI_EXTS or path.name.startswith("."):
            continue
        parsed = parse_roi_path(path)
        if parsed is None:
            continue
        video_id, _, frame_idx = parsed
        roi_map[(video_id, frame_idx)] = path
    return roi_map


def parse_landmark_path(path: Path) -> Optional[Tuple[str, int]]:
    if not path.is_file() or path.suffix.lower() != ".npy":
        return None
    match = PAT_LANDMARK_STEM.match(path.stem)
    if match is None:
        return None
    video_id = path.parent.name
    if not PAT_VID.search(video_id):
        return None
    return video_id, int(match.group("frame"))


def build_landmark_map(landmark_root: Path) -> Dict[Tuple[str, int], Path]:
    landmark_map: Dict[Tuple[str, int], Path] = {}
    for path in landmark_root.rglob("*.npy"):
        if path.name.startswith("."):
            continue
        parsed = parse_landmark_path(path)
        if parsed is None:
            continue
        landmark_map[parsed] = path
    return landmark_map


def parse_pose_path(path: Path) -> Optional[Tuple[str, int]]:
    if not path.is_file() or path.suffix.lower() != ".npy":
        return None
    match = PAT_LANDMARK_STEM.match(path.stem)
    if match is None:
        return None
    video_id = path.parent.name
    if not PAT_VID.search(video_id):
        return None
    return video_id, int(match.group("frame"))


def build_pose_map(pose_root: Path) -> Dict[Tuple[str, int], Path]:
    pose_map: Dict[Tuple[str, int], Path] = {}
    for path in pose_root.rglob("*.npy"):
        if path.name.startswith("."):
            continue
        parsed = parse_pose_path(path)
        if parsed is None:
            continue
        pose_map[parsed] = path
    return pose_map


def build_audio_map(audio_root: Path) -> Dict[str, Path]:
    audio_map: Dict[str, Path] = {}
    for path in audio_root.rglob("*.npy"):
        audio_map[path.stem] = path
    return audio_map


def parse_teacher_key(file_key: str) -> Optional[Tuple[str, int]]:
    video_match = PAT_VID.search(file_key)
    frame_match = PAT_FRM.search(file_key)
    if video_match is None or frame_match is None:
        return None
    return f"P{video_match.group(1)}", int(frame_match.group(1))


def build_landmark_path(landmark_root: Path, video_id: str, frame_idx: int) -> Path:
    subject_num = video_id.split("_")[0][1:]
    return landmark_root / video_id / f"crop_f{frame_idx}_p{subject_num}_mask.npy"


def list_unique_clips(roi_root: Path) -> Dict[str, List[str]]:
    by_subject: Dict[str, set] = defaultdict(set)
    for path in roi_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in ROI_EXTS or path.name.startswith("."):
            continue
        parsed = parse_roi_path(path)
        if parsed is None:
            continue
        video_id, subject_id, _ = parsed
        by_subject[subject_id].add(video_id)
    return {subject: sorted(clips) for subject, clips in by_subject.items()}


def _split_subject_clips(clips: Sequence[str], val_ratio: float, test_ratio: float) -> Tuple[List[str], List[str], List[str]]:
    clips = list(clips)
    n = len(clips)
    if n == 0:
        return [], [], []
    if n == 1:
        return clips, [], []
    if n == 2:
        return [clips[0]], [clips[1]], []

    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))

    if n_test <= 0:
        n_test = 1
    if n_val <= 0:
        n_val = 1
    while n_test + n_val >= n:
        if n_test >= n_val and n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break

    test_clips = clips[:n_test]
    val_clips = clips[n_test : n_test + n_val]
    train_clips = clips[n_test + n_val :]
    if not train_clips:
        train_clips = val_clips[:1]
        val_clips = val_clips[1:]
    return train_clips, val_clips, test_clips


def load_or_create_clip_split(
    roi_root: Path,
    split_path: Path,
    seed: int,
    val_ratio: float,
    test_ratio: float,
    overwrite: bool = False,
) -> Dict[str, object]:
    if split_path.exists() and not overwrite:
        return json.loads(split_path.read_text(encoding="utf-8"))

    by_subject = list_unique_clips(roi_root)
    rng = random.Random(seed)

    train_clips: List[str] = []
    val_clips: List[str] = []
    test_clips: List[str] = []
    per_subject: Dict[str, Dict[str, int]] = {}

    for subject, clips in sorted(by_subject.items()):
        clips = list(clips)
        rng.shuffle(clips)
        tr, va, te = _split_subject_clips(clips, val_ratio=val_ratio, test_ratio=test_ratio)
        train_clips.extend(tr)
        val_clips.extend(va)
        test_clips.extend(te)
        per_subject[subject] = {
            "train": len(tr),
            "val": len(va),
            "test": len(te),
        }

    split = {
        "seed": seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "train_clips": sorted(train_clips),
        "val_clips": sorted(val_clips),
        "test_clips": sorted(test_clips),
        "per_subject_counts": per_subject,
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


def clip_membership(split: Dict[str, object], split_name: str) -> set:
    key = f"{split_name}_clips"
    if key not in split:
        raise KeyError(f"split key not found: {key}")
    return set(split[key])
