from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Approximate Bertalmio et al. 2000 PDE-based inpainting demo.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--inpaint_steps", type=int, default=15)
    parser.add_argument("--diffuse_steps", type=int, default=2)
    parser.add_argument("--diffuse_every", type=int, default=15)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--init_mode", type=str, default="mean", choices=["mean", "blur", "zero"])
    parser.add_argument("--color_space", type=str, default="lab", choices=["rgb", "lab"])
    parser.add_argument("--mask_dilate", type=int, default=0)
    parser.add_argument("--baseline", type=str, default="none", choices=["none", "telea", "ns"])
    return parser.parse_args()


def load_image_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def load_mask(path: Path, mask_dilate: int = 0) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Failed to read mask: {path}")
    out = mask > 0
    if int(mask_dilate) > 0:
        out = binary_dilation(out, iterations=int(mask_dilate), border_value=0)
    return out


def make_ring(mask: np.ndarray, outer: int = 10) -> np.ndarray:
    outer_mask = binary_dilation(mask, iterations=max(1, int(outer)), border_value=0)
    return outer_mask & (~mask)


def rgb_to_lab01(image_rgb: np.ndarray) -> np.ndarray:
    rgb8 = np.clip(image_rgb * 255.0, 0, 255).astype(np.uint8)
    lab8 = cv2.cvtColor(rgb8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = np.empty_like(lab8, dtype=np.float32)
    lab[:, :, 0] = lab8[:, :, 0] / 255.0
    lab[:, :, 1] = (lab8[:, :, 1] - 128.0) / 127.0
    lab[:, :, 2] = (lab8[:, :, 2] - 128.0) / 127.0
    return lab


def lab01_to_rgb(image_lab: np.ndarray) -> np.ndarray:
    lab8 = np.empty_like(image_lab, dtype=np.float32)
    lab8[:, :, 0] = np.clip(image_lab[:, :, 0], 0.0, 1.0) * 255.0
    lab8[:, :, 1] = np.clip(image_lab[:, :, 1], -1.0, 1.0) * 127.0 + 128.0
    lab8[:, :, 2] = np.clip(image_lab[:, :, 2], -1.0, 1.0) * 127.0 + 128.0
    lab8u = np.clip(lab8, 0, 255).astype(np.uint8)
    rgb8 = cv2.cvtColor(lab8u, cv2.COLOR_LAB2RGB)
    return rgb8.astype(np.float32) / 255.0


def initialize_hole(image: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    out = image.copy()
    if mode == "zero":
        out[mask] = 0.0
        return out

    ring = make_ring(mask, outer=10)
    if ring.any():
        fill_color = image[ring].mean(axis=0)
    else:
        valid = image[~mask]
        fill_color = valid.mean(axis=0) if valid.size else np.zeros((image.shape[2],), dtype=np.float32)
    out[mask] = fill_color

    if mode == "mean":
        return out

    blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=4.0, sigmaY=4.0, borderType=cv2.BORDER_REFLECT)
    out[mask] = blurred[mask]
    return out


def laplacian(channel: np.ndarray) -> np.ndarray:
    return cv2.Laplacian(channel, cv2.CV_32F, ksize=3, borderType=cv2.BORDER_REFLECT)


def gradient(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    gy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
    return gx, gy


def pde_inpaint_step(image: np.ndarray, mask: np.ndarray, dt: float) -> np.ndarray:
    out = image.copy()
    work_mask = mask.astype(bool)
    for ch in range(image.shape[2]):
        channel = image[:, :, ch]
        # Bertalmio-style smoothness estimator: Laplacian of the current channel.
        lap = laplacian(channel)
        # Image gradient used to build the isophote direction.
        ix, iy = gradient(channel)
        # Gradient of the Laplacian propagates curvature information inward.
        lx, ly = gradient(lap)
        # Isophote direction, perpendicular to the image gradient.
        nx = -iy
        ny = ix
        norm = np.sqrt(nx * nx + ny * ny) + 1e-6
        nx = nx / norm
        ny = ny / norm
        # Propagation term inside the mask.
        update = lx * nx + ly * ny
        out[:, :, ch][work_mask] = channel[work_mask] + float(dt) * update[work_mask]
    return np.clip(out, 0.0, 1.0)


def diffuse_step(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # Simplified substitute for the anisotropic diffusion stage in Bertalmio et al.:
    # use local Gaussian smoothing, but only write back inside the masked region
    # and a narrow surrounding band to avoid blurring the full image.
    band = mask | make_ring(mask, outer=3)
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0, sigmaY=1.0, borderType=cv2.BORDER_REFLECT)
    out = image.copy()
    out[band] = blurred[band]
    return np.clip(out, 0.0, 1.0)


def save_progress_frame(path: Path, image_rgb: np.ndarray) -> None:
    rgb8 = np.clip(image_rgb * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(rgb8).save(path)


def bertalmio_inpaint(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    iterations: int,
    dt: float,
    inpaint_steps: int,
    diffuse_steps: int,
    diffuse_every: int,
    save_every: int,
    out_progress_dir: Path | None,
    init_mode: str,
    color_space: str,
) -> tuple[np.ndarray, np.ndarray]:
    initialized_rgb = initialize_hole(image_rgb, mask, init_mode)
    if color_space == "lab":
        work = rgb_to_lab01(initialized_rgb)
    else:
        work = initialized_rgb.copy()

    for step in range(1, int(iterations) + 1):
        work = pde_inpaint_step(work, mask, dt)
        if int(diffuse_every) > 0 and step % int(diffuse_every) == 0:
            for _ in range(max(0, int(diffuse_steps))):
                work = diffuse_step(work, mask)
        elif int(inpaint_steps) > 0 and step % int(inpaint_steps) == 0:
            for _ in range(max(0, int(diffuse_steps))):
                work = diffuse_step(work, mask)

        if out_progress_dir is not None and int(save_every) > 0 and step % int(save_every) == 0:
            out_progress_dir.mkdir(parents=True, exist_ok=True)
            preview = lab01_to_rgb(work) if color_space == "lab" else work
            save_progress_frame(out_progress_dir / f"frame_{step:04d}.png", preview)

    result_rgb = lab01_to_rgb(work) if color_space == "lab" else work
    return initialized_rgb, np.clip(result_rgb, 0.0, 1.0)


def make_mask_overlay(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image_rgb.copy()
    tint = np.array([1.0, 0.25, 0.1], dtype=np.float32)
    alpha = 0.45
    overlay[mask] = overlay[mask] * (1.0 - alpha) + tint * alpha
    return np.clip(overlay, 0.0, 1.0)


def make_panel(original: np.ndarray, mask: np.ndarray, initialized: np.ndarray, inpainted: np.ndarray) -> np.ndarray:
    panels = [
        ("original", original),
        ("mask overlay", make_mask_overlay(original, mask)),
        ("initialized", initialized),
        ("inpainted", inpainted),
    ]
    margin = 16
    header = 42
    rgb_panels = [np.clip(p * 255.0, 0, 255).astype(np.uint8) for _, p in panels]
    h, w = rgb_panels[0].shape[:2]
    sheet = Image.new("RGB", (margin * (len(panels) + 1) + w * len(panels), header + margin * 2 + h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 10), "Bertalmio PDE Inpainting Demo", fill=(235, 235, 235))
    for i, ((label, _), panel) in enumerate(zip(panels, rgb_panels)):
        x = margin + i * (w + margin)
        sheet.paste(Image.fromarray(panel), (x, header + margin))
        draw.text((x, header - 18), label, fill=(220, 220, 220))
    return np.asarray(sheet)


def maybe_run_baseline(image_rgb: np.ndarray, mask: np.ndarray, baseline: str) -> np.ndarray | None:
    if baseline == "none":
        return None
    img_bgr = cv2.cvtColor(np.clip(image_rgb * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    mask_u8 = (mask.astype(np.uint8) * 255)
    flag = cv2.INPAINT_TELEA if baseline == "telea" else cv2.INPAINT_NS
    out_bgr = cv2.inpaint(img_bgr, mask_u8, 3, flag)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_dir = args.out_dir / "progress"

    image_rgb = load_image_rgb(args.image)
    mask = load_mask(args.mask, mask_dilate=int(args.mask_dilate))
    initialized_rgb, result_rgb = bertalmio_inpaint(
        image_rgb=image_rgb,
        mask=mask,
        iterations=int(args.iterations),
        dt=float(args.dt),
        inpaint_steps=int(args.inpaint_steps),
        diffuse_steps=int(args.diffuse_steps),
        diffuse_every=int(args.diffuse_every),
        save_every=int(args.save_every),
        out_progress_dir=progress_dir if int(args.save_every) > 0 else None,
        init_mode=str(args.init_mode),
        color_space=str(args.color_space),
    )

    panel = make_panel(image_rgb, mask, initialized_rgb, result_rgb)
    Image.fromarray(np.clip(result_rgb * 255.0, 0, 255).astype(np.uint8)).save(args.out_dir / "result.png")
    Image.fromarray(panel).save(args.out_dir / "panel.png")
    Image.fromarray((mask.astype(np.uint8) * 255)).save(args.out_dir / "mask.png")

    baseline = maybe_run_baseline(image_rgb, mask, str(args.baseline))
    if baseline is not None:
        Image.fromarray(np.clip(baseline * 255.0, 0, 255).astype(np.uint8)).save(args.out_dir / f"baseline_{args.baseline}.png")

    print(args.out_dir)


if __name__ == "__main__":
    main()
