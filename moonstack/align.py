from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from .utils import circular_mask


@dataclass
class AffineResult:
    M: np.ndarray  # 2x3
    num_inliers: int
    num_matches: int


def _create_sift(nfeatures: int = 3000):
    """Create a SIFT detector if available.

    Args:
        nfeatures: 期望的特征点数量上限.

    Returns:
        OpenCV SIFT 实例.

    Raises:
        RuntimeError: 当前 OpenCV 构建不支持 SIFT 时.
    """
    if hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=nfeatures)
    # Older contrib path
    if hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, "SIFT_create"):
        return cv2.xfeatures2d.SIFT_create(nfeatures=nfeatures)
    raise RuntimeError("SIFT is not available in this OpenCV build.")


def _keypoints_and_desc(
    img: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
    *,
    feature: str = "orb",
    nfeatures: int = 2000,
):
    """Detect keypoints/descriptors with optional ROI mask.

    Args:
        img: 输入图像, numpy.ndarray 形状为 (H, W) 或 (H, W, 3).
        roi_mask: 可选的单通道掩码, 形状为 (H, W), uint8, 0/255.
        feature: 特征类型, 'orb' 或 'sift'.
        nfeatures: 特征点数量上限.

    Returns:
        tuple[list[cv2.KeyPoint], np.ndarray | None]: 关键点与描述子.

    Raises:
        RuntimeError: 当请求 'sift' 但当前 OpenCV 不支持时.
    """
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if feature.lower() == "sift":
        det = _create_sift(nfeatures=max(1, int(nfeatures)))
    else:
        # default to ORB
        det = cv2.ORB_create(nfeatures=max(1, int(nfeatures)), scaleFactor=1.2, nlevels=8)
    kps, des = det.detectAndCompute(gray, mask=roi_mask)
    return kps, des


def _match_desc(des1: Optional[np.ndarray], des2: Optional[np.ndarray], *, feature: str = "orb", ratio: float = 0.75):
    """Match descriptors using BFMatcher with ratio test.

    Args:
        des1: 源描述子, 形状为 (N1, D).
        des2: 目标描述子, 形状为 (N2, D).
        feature: 'orb' 使用 NORM_HAMMING, 'sift' 使用 NORM_L2.
        ratio: Lowe 比例测试阈值.

    Returns:
        list[cv2.DMatch]: 通过比例测试的匹配.
    """
    if des1 is None or des2 is None:
        return []
    if feature.lower() == "sift":
        norm = cv2.NORM_L2
    else:
        norm = cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm, crossCheck=False)
    raw = bf.knnMatch(des1, des2, k=2)
    good = []
    for pair in raw:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def estimate_similarity_transform(
    img_src: np.ndarray,
    img_dst: np.ndarray,
    mask: Optional[np.ndarray] = None,
    ransac_reproj_threshold: float = 2.0,
    debug_prefix: Optional[str] = None,
    moon_radius: Optional[float] = None,
    feature: str = "orb",
) -> AffineResult:
    """Estimate similarity (rotation+scale+translation) from src to dst.

    Args:
        img_src: 源图像, numpy.ndarray 形状为 (H, W) 或 (H, W, 3), dtype=uint8/float32.
        img_dst: 目标图像, numpy.ndarray 形状为 (H, W) 或 (H, W, 3), dtype=uint8/float32.
        mask: 可选的 ROI 掩码, numpy.ndarray 形状为 (H, W), dtype=uint8, 为 0/255.
        ransac_reproj_threshold: RANSAC 重投影阈值, 像素单位.
        debug_prefix: 若不为 None, 写出匹配可视化图像, 路径前缀.
        moon_radius: 若提供, 在每张图像中心生成半径为 r 的圆形掩码, 仅在圆内提取特征.
        feature: 特征类型, 'orb' 或 'sift'.

    Returns:
        AffineResult: 包含 2x3 仿射矩阵 `M` (numpy.ndarray, dtype=float32)、是否成功、内点数量与匹配数量。

    Raises:
        RuntimeError: 当请求 'sift' 但当前 OpenCV 不支持时.
    """
    # Build ROI masks if requested.
    roi1 = roi2 = mask
    if mask is None and moon_radius is not None:
        h1, w1 = img_src.shape[:2]
        h2, w2 = img_dst.shape[:2]
        c1x, c1y = float(w1) / 2.0, float(h1) / 2.0
        c2x, c2y = float(w2) / 2.0, float(h2) / 2.0
        m1 = circular_mask(h1, w1, c1x, c1y, float(moon_radius))
        m2 = circular_mask(h2, w2, c2x, c2y, float(moon_radius))
        roi1 = (m1.astype(np.uint8) * 255)
        roi2 = (m2.astype(np.uint8) * 255)

    k1, d1 = _keypoints_and_desc(img_src, roi_mask=roi1, feature=feature)
    k2, d2 = _keypoints_and_desc(img_dst, roi_mask=roi2, feature=feature)
    # Typical Lowe ratio for SIFT is 0.75; for ORB, 0.75 also works well.
    matches = _match_desc(d1, d2, feature=feature, ratio=0.75)
    if len(matches) < 6:
        # Optional visualization even if insufficient matches
        if debug_prefix is not None:
            _draw_and_save_matches(img_src, img_dst, [], [], f"{debug_prefix}_1_matches.jpg")
        return AffineResult(M=np.eye(2, 3, dtype=np.float32), num_inliers=-1, num_matches=len(matches))

    pts1 = np.float32([k1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([k2[m.trainIdx].pt for m in matches])
    if debug_prefix is not None:
        _draw_and_save_matches(img_src, img_dst, pts1, pts2, f"{debug_prefix}_1_matches.jpg")

    M, inliers = cv2.estimateAffinePartial2D(
        pts1, pts2,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_reproj_threshold,
        maxIters=2000,
        refineIters=10,
    )

    if M is None:  # 估计失败, 返回单位矩阵
        return AffineResult(M=np.eye(2, 3, dtype=np.float32), num_inliers=-1, num_matches=len(matches))

    num_in = int(inliers.sum()) if inliers is not None else 0
    M = M.astype(np.float32)

    # Debug visualization of matches (all matches, random colors)
    if debug_prefix is not None:
        inlier_mask = None
        if inliers is not None and inliers.shape[0] == len(matches):
            inlier_mask = inliers.flatten().astype(bool)
        _draw_and_save_matches(
            img_src,
            img_dst,
            pts1,
            pts2,
            f"{debug_prefix}_2_inlier.jpg",
            inlier_mask=inlier_mask,
        )

    return AffineResult(M=M, num_inliers=num_in, num_matches=len(matches))


def _to_bgr(img: np.ndarray) -> np.ndarray:
    """Ensure image is 3-channel BGR for visualization.

    Args:
        img: 输入图像, numpy.ndarray 形状为 (H, W) 或 (H, W, 3).

    Returns:
        numpy.ndarray: BGR 图像, 形状为 (H, W, 3), dtype 与输入一致。
    """
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()


def _draw_and_save_matches(
    img1: np.ndarray,
    img2: np.ndarray,
    pts1: Sequence[Tuple[float, float]] | np.ndarray,
    pts2: Sequence[Tuple[float, float]] | np.ndarray,
    out_path: str,
    inlier_mask: Optional[np.ndarray] = None,
) -> None:
    """Draw side-by-side match visualization and save to disk.

    行为规则:
    - 若提供 `inlier_mask`, 仅为内点画连线; 非内点仅画特征点.
    - 若未提供 `inlier_mask`, 为所有匹配点画连线.

    Args:
        img1: 左侧图像, numpy.ndarray 形状为 (H, W) 或 (H, W, 3).
        img2: 右侧图像, numpy.ndarray 形状为 (H, W) 或 (H, W, 3).
        pts1: 左图匹配点, 形状为 (N, 2), dtype=float32/float64, 列为 (x, y).
        pts2: 右图匹配点, 形状为 (N, 2), dtype=float32/float64, 列为 (x, y).
        out_path: 输出路径, 字符串.
        inlier_mask: 可选内点布尔数组, 形状为 (N,), True 表示内点.

    Returns:
        None.
    """
    vis1 = _to_bgr(img1)
    vis2 = _to_bgr(img2)
    h1, w1 = vis1.shape[:2]
    h2, w2 = vis2.shape[:2]
    H = max(h1, h2)
    W = w1 + w2
    canvas = np.zeros((H, W, 3), dtype=vis1.dtype)
    canvas[:h1, :w1] = vis1
    canvas[:h2, w1:w1 + w2] = vis2

    # If no points provided, just save side-by-side image
    if pts1 is None or pts2 is None or len(pts1) == 0 or len(pts2) == 0:
        cv2.imwrite(out_path, canvas)
        return

    pts1 = np.asarray(pts1, dtype=np.float32)
    pts2 = np.asarray(pts2, dtype=np.float32)
    n = min(len(pts1), len(pts2))
    if inlier_mask is not None and len(inlier_mask) != n:
        # Fallback silently if shape mismatch
        inlier_mask = None

    rng = np.random.default_rng(42)
    for i in range(n):
        color = tuple(int(c) for c in rng.integers(0, 256, size=3))  # BGR
        x1, y1 = float(pts1[i, 0]), float(pts1[i, 1])
        x2, y2 = float(pts2[i, 0]) + float(w1), float(pts2[i, 1])
        # Always draw feature points
        cv2.circle(canvas, (int(round(x1)), int(round(y1))), 6, color, 2)
        cv2.circle(canvas, (int(round(x2)), int(round(y2))), 6, color, 2)
        # Draw line based on inlier rule
        draw_line = (inlier_mask is None) or bool(inlier_mask[i])
        if draw_line:
            cv2.line(
                canvas,
                (int(round(x1)), int(round(y1))),
                (int(round(x2)), int(round(y2))),
                color,
                3,
            )

    cv2.imwrite(out_path, canvas)


def warp_like(img: np.ndarray, reference_shape: Tuple[int, int]) -> np.ndarray:
    h, w = reference_shape
    return cv2.warpAffine(img, np.eye(2, 3, dtype=np.float32), (w, h))


def apply_affine(img: np.ndarray, M: np.ndarray, out_wh: Tuple[int, int], border_value=0) -> np.ndarray:
    w, h = out_wh
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)
