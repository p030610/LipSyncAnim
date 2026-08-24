from __future__ import annotations

import cv2
import numpy as np


def inpaint_original_mouth(
    background_bgr: np.ndarray,
    erase_mask: np.ndarray,
    radius: float = 7.0,
    method: str = "telea",
) -> np.ndarray:
    mask_u8 = (erase_mask > 0.5).astype(np.uint8) * 255
    if int(mask_u8.sum()) == 0:
        return background_bgr.copy()
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    return cv2.inpaint(background_bgr, mask_u8, max(1.0, float(radius)), flag)
