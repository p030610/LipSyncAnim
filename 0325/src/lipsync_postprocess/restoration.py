from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from .torchvision_compat import install_torchvision_compat


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
VENDOR_ROOT = PROJECT_ROOT / "vendor" / "videoretalking"
DEFAULT_CHECKPOINT_ROOTS = [
    PROJECT_ROOT / "checkpoints" / "postprocess",
    REPO_ROOT / "checkpoints" / "postprocess",
    REPO_ROOT / "checkpoints",
]


def install_vendor_paths() -> None:
    gfpgan_root = VENDOR_ROOT / "GFPGAN"
    for path in (gfpgan_root,):
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


def resolve_checkpoint_root(checkpoint_root: Path | None) -> Path:
    if checkpoint_root is not None:
        root = checkpoint_root.resolve()
        if not root.exists():
            raise FileNotFoundError(f"Checkpoint root does not exist: {root}")
        return root

    for root in DEFAULT_CHECKPOINT_ROOTS:
        if (root / "GFPGANv1.3.pth").exists():
            return root
    candidates = ", ".join(str(p) for p in DEFAULT_CHECKPOINT_ROOTS)
    raise FileNotFoundError(f"GFPGANv1.3.pth was not found. Checked: {candidates}")


def build_gfpgan(checkpoint_root: Path | None = None):
    install_torchvision_compat()
    install_vendor_paths()
    from gfpgan import GFPGANer

    root = resolve_checkpoint_root(checkpoint_root)
    return GFPGANer(
        model_path=str(root / "GFPGANv1.3.pth"),
        upscale=1,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
    )


def restore_frame_gfpgan(frame_bgr: np.ndarray, gfpgan) -> np.ndarray:
    _, _, restored = gfpgan.enhance(
        frame_bgr,
        has_aligned=False,
        only_center_face=True,
        paste_back=True,
    )
    if restored is None:
        return frame_bgr
    return restored


def restore_aligned_face_gfpgan(frame_bgr: np.ndarray, gfpgan) -> np.ndarray:
    """Restore an already aligned face crop without running face detection again."""
    height, width = frame_bgr.shape[:2]
    _, restored_faces, _ = gfpgan.enhance(
        frame_bgr,
        has_aligned=True,
        only_center_face=True,
        paste_back=False,
    )
    if not restored_faces:
        return frame_bgr
    return cv2.resize(restored_faces[0], (width, height), interpolation=cv2.INTER_AREA)
