from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List, Optional

import cv2
import numpy as np

from .detect import Circle


def imread(path: Path | str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


def imwrite(path: Path | str, img: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(p), img)
    if not ok:
        raise IOError(f"Failed to write: {p}")


def write_circles_csv(path: Path | str, rows: List[tuple[str, Circle]]) -> None:
    header = ["filename", "cx", "cy", "r", "inlier_ratio"]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for fname, c in rows:
            w.writerow([fname, c.cx, c.cy, c.r, c.inlier_ratio])


def read_circles_csv(path: Path | str) -> dict[str, Circle]:
    out: dict[str, Circle] = {}
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            fname = row["filename"]
            cx = float(row["cx"]) ; cy = float(row["cy"]) ; r_ = float(row["r"]) ; ir = float(row["inlier_ratio"])
            out[fname] = Circle(cx, cy, r_, ir)
    return out


def write_jsonl(path: Path | str, records: Iterable[dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

