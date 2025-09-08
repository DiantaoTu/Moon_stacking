from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class AffineResult:
    M: np.ndarray  # 2x3
    success: bool
    num_inliers: int
    num_matches: int


def _keypoints_and_desc(img: np.ndarray, roi_mask: Optional[np.ndarray] = None):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=8)
    kps, des = orb.detectAndCompute(gray, mask=roi_mask)
    return kps, des


def _match_desc(des1, des2):
    if des1 is None or des2 is None:
        return []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    return good


def estimate_similarity_transform(
    img_src: np.ndarray,
    img_dst: np.ndarray,
    mask: Optional[np.ndarray] = None,
    ransac_reproj_threshold: float = 2.0,
) -> AffineResult:
    """Estimate similarity (rotation+scale+translation) from src to dst."""
    k1, d1 = _keypoints_and_desc(img_src, roi_mask=mask)
    k2, d2 = _keypoints_and_desc(img_dst, roi_mask=mask)
    matches = _match_desc(d1, d2)
    if len(matches) < 6:
        return AffineResult(M=np.eye(2, 3, dtype=np.float32), success=False, num_inliers=0, num_matches=len(matches))

    pts1 = np.float32([k1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([k2[m.trainIdx].pt for m in matches])

    M, inliers = cv2.estimateAffinePartial2D(
        pts1, pts2,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_reproj_threshold,
        maxIters=2000,
        refineIters=10,
    )
    success = M is not None
    if not success:
        M = np.eye(2, 3, dtype=np.float32)
        num_in = 0
    else:
        num_in = int(inliers.sum()) if inliers is not None else 0
        M = M.astype(np.float32)

    return AffineResult(M=M, success=success, num_inliers=num_in, num_matches=len(matches))


def warp_like(img: np.ndarray, reference_shape: Tuple[int, int]) -> np.ndarray:
    h, w = reference_shape
    return cv2.warpAffine(img, np.eye(2, 3, dtype=np.float32), (w, h))


def apply_affine(img: np.ndarray, M: np.ndarray, out_wh: Tuple[int, int], border_value=0) -> np.ndarray:
    w, h = out_wh
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)

