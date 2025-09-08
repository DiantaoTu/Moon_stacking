from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List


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

