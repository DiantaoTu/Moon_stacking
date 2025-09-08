from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def crop_around_center(
    img: np.ndarray,
    center: Tuple[float, float],
    size: Tuple[int, int],
    fill_value: int | Tuple[int, int, int] = 0,
) -> np.ndarray:
    """Crop a window of given size centered at center. Pads if needed.

    center: (cx, cy) in pixels in input image
    size: (width, height) of crop
    """
    h, w = img.shape[:2]
    cw, ch = size
    cx, cy = center
    cx_i, cy_i = int(round(cx)), int(round(cy))

    x0 = cx_i - cw // 2
    y0 = cy_i - ch // 2
    x1 = x0 + cw
    y1 = y0 + ch

    # Compute required padding
    pad_left = max(0, -x0)
    pad_top = max(0, -y0)
    pad_right = max(0, x1 - w)
    pad_bottom = max(0, y1 - h)

    if any(v > 0 for v in (pad_left, pad_right, pad_top, pad_bottom)):
        border_type = cv2.BORDER_CONSTANT
        img = cv2.copyMakeBorder(
            img,
            top=pad_top,
            bottom=pad_bottom,
            left=pad_left,
            right=pad_right,
            borderType=border_type,
            value=fill_value,
        )
        x0 += pad_left
        x1 += pad_left
        y0 += pad_top
        y1 += pad_top

    return img[y0:y1, x0:x1]

