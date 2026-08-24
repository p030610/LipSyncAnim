from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import binary_dilation


class PDEInpainter:
    @classmethod
    def skin_fill_preset(cls) -> "PDEInpainter":
        # Tuned for "reasonable skin-colored base fill" instead of structure recovery.
        return cls(
            iterations=600,
            dt=0.08,
            inpaint_every=10,
            diffuse_steps=4,
            init_mode="mean",
            pre_smooth_sigma=2.0,
            diffusion_sigma=1.0,
            diffusion_band_outer=8,
            ring_outer=18,
        )

    def __init__(
        self,
        iterations: int = 3000,
        dt: float = 0.1,
        inpaint_every: int = 15,
        diffuse_steps: int = 2,
        init_mode: str = "mean",
        pre_smooth_sigma: float = 0.8,
        diffusion_sigma: float = 1.0,
        diffusion_band_outer: int = 3,
        ring_outer: int = 10,
    ) -> None:
        self.iterations = int(iterations)
        self.dt = float(dt)
        self.inpaint_every = int(inpaint_every)
        self.diffuse_steps = int(diffuse_steps)
        self.init_mode = str(init_mode)
        self.pre_smooth_sigma = float(pre_smooth_sigma)
        self.diffusion_sigma = float(diffusion_sigma)
        self.diffusion_band_outer = int(diffusion_band_outer)
        self.ring_outer = int(ring_outer)

    def process(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        image_f, input_dtype = self._normalize_image(image)
        mask_b = self._normalize_mask(mask)

        smoothed = self._pre_smooth(image_f)
        current = self._initialize(smoothed, mask_b)

        for step in range(1, self.iterations + 1):
            current = self._inpaint_step(current, mask_b)
            if self.inpaint_every > 0 and step % self.inpaint_every == 0:
                for _ in range(max(0, self.diffuse_steps)):
                    current = self._diffuse_step(current, mask_b)

        return self._restore_dtype(current, input_dtype)

    def _normalize_image(self, image: np.ndarray) -> tuple[np.ndarray, np.dtype]:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 image, got shape {image.shape}")
        input_dtype = image.dtype
        if np.issubdtype(image.dtype, np.integer):
            image_f = image.astype(np.float32) / 255.0
        else:
            image_f = image.astype(np.float32)
            if image_f.max() > 1.0 or image_f.min() < 0.0:
                image_f = np.clip(image_f, 0.0, 255.0) / 255.0
        return np.clip(image_f, 0.0, 1.0), input_dtype

    def _normalize_mask(self, mask: np.ndarray) -> np.ndarray:
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        return mask.astype(bool)

    def _restore_dtype(self, image: np.ndarray, input_dtype: np.dtype) -> np.ndarray:
        image = np.clip(image, 0.0, 1.0)
        if np.issubdtype(input_dtype, np.integer):
            return np.clip(image * 255.0, 0, 255).astype(np.uint8)
        return image.astype(np.float32)

    def _make_ring(self, mask: np.ndarray, outer: int | None = None) -> np.ndarray:
        outer = self.ring_outer if outer is None else int(outer)
        outer_mask = binary_dilation(mask, iterations=max(1, outer), border_value=0)
        return outer_mask & (~mask)

    def _pre_smooth(self, image: np.ndarray) -> np.ndarray:
        if self.pre_smooth_sigma <= 0:
            return image.copy()
        blurred = cv2.GaussianBlur(
            image.astype(np.float32),
            (0, 0),
            sigmaX=self.pre_smooth_sigma,
            sigmaY=self.pre_smooth_sigma,
            borderType=cv2.BORDER_REFLECT,
        )
        return np.clip(blurred, 0.0, 1.0)

    def _initialize(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = image.copy()
        if self.init_mode == "zero":
            out[mask] = 0.0
            return out

        ring = self._make_ring(mask, outer=self.ring_outer)
        if ring.any():
            fill_color = image[ring].mean(axis=0)
        else:
            valid = image[~mask]
            fill_color = valid.mean(axis=0) if valid.size else np.array([0.5, 0.5, 0.5], dtype=np.float32)
        out[mask] = fill_color
        return out

    def _laplacian(self, channel: np.ndarray) -> np.ndarray:
        return cv2.Laplacian(channel, cv2.CV_32F, ksize=3, borderType=cv2.BORDER_REFLECT)

    def _central_gradient(self, channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
        gy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
        return gx, gy

    def _slope_limited_grad_mag(self, channel: np.ndarray, beta: np.ndarray) -> np.ndarray:
        left = channel - np.roll(channel, 1, axis=1)
        right = np.roll(channel, -1, axis=1) - channel
        up = channel - np.roll(channel, 1, axis=0)
        down = np.roll(channel, -1, axis=0) - channel

        pos = beta >= 0
        neg = ~pos

        gx = np.zeros_like(channel, dtype=np.float32)
        gy = np.zeros_like(channel, dtype=np.float32)

        # Upwind-style slope limiter inspired by the paper's Equation 10 behavior.
        gx[pos] = self._minmod(left, right)[pos]
        gy[pos] = self._minmod(up, down)[pos]
        gx[neg] = self._minmod(right, left)[neg]
        gy[neg] = self._minmod(down, up)[neg]

        gx[:, 0] = 0.0
        gx[:, -1] = 0.0
        gy[0, :] = 0.0
        gy[-1, :] = 0.0

        return np.sqrt(gx * gx + gy * gy)

    def _minmod(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        same_sign = (a * b) > 0
        out = np.zeros_like(a, dtype=np.float32)
        out[same_sign] = np.sign(a[same_sign]) * np.minimum(np.abs(a[same_sign]), np.abs(b[same_sign]))
        return out

    def _inpaint_step(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = image.copy()
        for ch in range(image.shape[2]):
            channel = image[:, :, ch]
            # Laplacian as smoothness estimator.
            lap = self._laplacian(channel)
            # Isophote direction from gradient rotated by 90 degrees.
            ix, iy = self._central_gradient(channel)
            nx = -iy
            ny = ix
            iso_norm = np.sqrt(nx * nx + ny * ny) + 1e-6
            nx = nx / iso_norm
            ny = ny / iso_norm

            # grad(L) projected onto the isophote direction.
            lx, ly = self._central_gradient(lap)
            beta = lx * nx + ly * ny

            # Slope-limited |grad I| for numerical stability.
            grad_mag = self._slope_limited_grad_mag(channel, beta)

            # Propagation inside the mask.
            update = beta * grad_mag
            out[:, :, ch][mask] = channel[mask] + self.dt * update[mask]

        return np.clip(out, 0.0, 1.0)

    def _curvature(self, channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ix, iy = self._central_gradient(channel)
        ixx = cv2.Sobel(channel, cv2.CV_32F, 2, 0, ksize=3, borderType=cv2.BORDER_REFLECT) / 4.0
        iyy = cv2.Sobel(channel, cv2.CV_32F, 0, 2, ksize=3, borderType=cv2.BORDER_REFLECT) / 4.0
        ixy = cv2.Sobel(channel, cv2.CV_32F, 1, 1, ksize=3, borderType=cv2.BORDER_REFLECT) / 4.0
        denom = np.power(ix * ix + iy * iy + 1e-6, 1.5)
        kappa = (ixx * iy * iy - 2.0 * ix * iy * ixy + iyy * ix * ix) / denom
        grad_mag = np.sqrt(ix * ix + iy * iy)
        return kappa, grad_mag

    def _diffuse_step(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        # Simplified anisotropic diffusion update limited to the hole and a narrow band.
        band = mask | self._make_ring(mask, outer=self.diffusion_band_outer)
        out = image.copy()
        for ch in range(image.shape[2]):
            channel = image[:, :, ch]
            kappa, grad_mag = self._curvature(channel)
            g = 1.0 / (1.0 + grad_mag * grad_mag * 20.0)
            update = g * kappa * grad_mag
            out[:, :, ch][band] = channel[band] + 0.1 * update[band]
        return np.clip(out, 0.0, 1.0)
