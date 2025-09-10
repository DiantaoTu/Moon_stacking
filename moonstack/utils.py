from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List

import numpy as np



IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def list_images(root: Path | str) -> List[Path]:
    root_p = Path(root)
    files: List[Path] = []
    for p in sorted(root_p.rglob("*")):
        if p.suffix in IMAGE_EXTS and p.is_file():
            files.append(p)
    return files


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def basename_no_ext(p: Path | str) -> str:
    return Path(p).stem


def name_to_num(name:str) -> int:
    '''
    convert image name to number, e.g. xxx/xxx/x_efg_123_xx.abc -> 123
    '''
    name = os.path.basename(name)   # xxx/xxx/xxx.abc  -> xxx.abc
    name = name.split(".")[0]       # xxx.abc -> xxx
    start, end = 0, len(name)
    for i in range(len(name)-1, -1, -1):
        if name[i].isdigit():
            end = i
            break
    for i in range(end, -1, -1):
        if not name[i].isdigit():
            start = i
            break
    # the first character is digit
    if i == 0:
        return int(name[start:end+1])
    return int(name[start+1:end+1])


def circular_mask(h: int, w: int, cx: float, cy: float, r: float) -> np.ndarray:
    """Create a boolean circular mask.

    Args:
        h: 图像高度, int.
        w: 图像宽度, int.
        cx: 圆心 x 坐标, float 像素单位.
        cy: 圆心 y 坐标, float 像素单位.
        r: 圆半径, float 像素单位.

    Returns:
        numpy.ndarray: 布尔掩码, 形状为 (H, W), True 表示圆内像素。
    """
    yy, xx = np.ogrid[:h, :w]
    dist2 = (xx - float(cx)) ** 2 + (yy - float(cy)) ** 2
    return dist2 <= float(r) ** 2
