from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import uuid

import cv2
import numpy as np

@dataclass
class Circle:
    cx: float
    cy: float
    r: float
    inlier_ratio: float


def _fit_circle_from_3(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> Optional[Tuple[float, float, float]]:
    # Compute circle from 3 non-colinear points
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    det = 2 * (x1*(y2 - y3) + x2*(y3 - y1) + x3*(y1 - y2))
    if abs(det) < 1e-6:
        return None
    x1s = x1*x1 + y1*y1
    x2s = x2*x2 + y2*y2
    x3s = x3*x3 + y3*y3
    cx = (x1s*(y2 - y3) + x2s*(y3 - y1) + x3s*(y1 - y2)) / det
    cy = (x1s*(x3 - x2) + x2s*(x1 - x3) + x3s*(x2 - x1)) / det
    r = float(np.hypot(cx - x1, cy - y1))
    return cx, cy, r

def draw_circle_overlay(img: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    out = img.copy()
    c = (int(round(cx)), int(round(cy)))
    r = int(round(r))
    cv2.circle(out, c, r, (0, 255, 0), 4)
    cv2.circle(out, c, 3, (0, 0, 255), 3)
    return out

def fit_circle(pts: np.ndarray, ransac_iters:int, inlier_tol:float, 
               h:int, w:int) -> Optional[Tuple[Circle, np.ndarray]]:
    """
    Fit a circle using a set of 2D points via RANSAC.
    Args:
        pts: points, [N, 2]
        ransac_iters: number of RANSAC iterations
        inlier_tol: inlier tolerance in pixels
        h: image height
        w: image width
    Returns:
        (circle, inlier): Circle(cx, cy, r), inlier points [M, 2]
    """
    reject_reason = {"fit_model":0, "radius":0, "boundary":0}
    best_inliers = -1
    rng = np.random.default_rng(42)
    for _ in range(ransac_iters):
        i, j, k = rng.choice(len(pts), size=3, replace=False)
        model = _fit_circle_from_3(pts[i], pts[j], pts[k])
        if model is None:
            reject_reason["fit_model"] += 1
            continue
        cx, cy, r = model
        # the circle can not be too large or too small
        if not np.isfinite(r) or r <= min(h, w)*0.05 or r > min(h, w) * 0.5:
            reject_reason["radius"] += 1
            continue
        # Skip if circle would extend beyond image boundaries
        if (cx - r) < 0 or (cy - r) < 0 or (cx + r) > (w - 1) or (cy + r) > (h - 1):
            reject_reason["boundary"] += 1
            continue
        # Fast inlier count using vectorized distance-to-circle residual
        d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        residual = np.abs(d - r)
        inliers = int(np.sum(residual <= inlier_tol))
        if inliers > best_inliers:
            best_inliers = inliers
            best_model = (cx, cy, r)

    # print(f"[INFO] RANSAC reject reasons: {reject_reason}, best_inliers: {best_inliers}")
    if best_model is None or best_inliers <= 0:
        return None, None

    cx, cy, r = best_model
    inlier_ratio = best_inliers / float(len(pts))

    # Optional local refinement by least-squares on inliers
    d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    mask = np.abs(d - r) <= inlier_tol
    inlier_pts = pts[mask]

        
    if len(inlier_pts) >= 3:
        # algebraic circle fit (Kasa method)
        x = inlier_pts[:, 0]
        y = inlier_pts[:, 1]
        A = np.c_[2*x, 2*y, np.ones_like(x)]
        b = x*x + y*y
        try:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            cx2, cy2, c = sol
            r2 = float(np.sqrt(max(c + cx2*cx2 + cy2*cy2, 0)))
            if np.isfinite(r2) and r2 > 0:
                # Accept refinement only if circle remains fully within image
                if (cx2 - r2) >= 0 and (cy2 - r2) >= 0 and (cx2 + r2) <= (w - 1) and (cy2 + r2) <= (h - 1):
                    cx, cy, r = float(cx2), float(cy2), float(r2)
        except np.linalg.LinAlgError:
            pass

    return Circle(float(cx), float(cy), float(r), float(inlier_ratio)), inlier_pts

def detect_moon_circle(
    img: np.ndarray,
    canny_low: int = 50,
    canny_high: int = 150,
    max_points: int = 4000,
    ransac_iters: int = 4000,
    inlier_tol: float = 2.0,
    blur_ksize: int = 3,
    debug_prefix: Optional[str] = None,
) -> Optional[Circle]:
    """Detect lunar limb circle from partial arc via RANSAC.

    Returns Circle(cx, cy, r, inlier_ratio) or None if failed.
    """
    gray = img
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur_ksize > 1:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    # 0. Build bright-region mask to suppress star noise; restrict edge detection to this mask
    _, mask_raw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_0a_bright_raw.png", mask_raw)

    num_br, lab_br, stats_br, _ = cv2.connectedComponentsWithStats(mask_raw, connectivity=8)
    if num_br <= 1:
        mask_kept = mask_raw
    else:
        areas = stats_br[1:, cv2.CC_STAT_AREA]
        largest_idx = int(np.argmax(areas)) + 1
        mask_kept = (lab_br == largest_idx).astype(np.uint8) * 255
    
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_0b_bright_kept.png", mask_kept)
    # 1. Detect edges directly on the bright-region initial mask
    edges = cv2.Canny(mask_kept, canny_low, canny_high, L2gradient=True)
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_1_edge.png", edges)

    # 2. 根据edges计算最小外接圆
    ys, xs = np.nonzero(edges)
    filtered_edges = np.zeros_like(edges)
    if xs.size > 0:
        pts = np.stack([xs, ys], axis=1).astype(np.float32) # [N, 2]
        hull_idx = cv2.convexHull(pts, returnPoints=False)
        pts_hull = pts[hull_idx[:,0]]
        (cx0, cy0), r0 = cv2.minEnclosingCircle(pts_hull)
        if debug_prefix is not None:
            tmp = np.zeros_like(img)
            tmp = draw_circle_overlay(tmp, cx0, cy0, r0)
            cv2.imwrite(f"{debug_prefix}_2_min_enclosing_circle.png", tmp)
    else:
        # No edges; keep filtered_edges empty so downstream returns None.
        cx0 = cy0 = r0 = 0.0

    
    # 3. 在外接圆的圆形附近保留边缘点, 即只保留距离圆心在[r-10, r+10]范围内的边缘点
    if xs.size > 0:
        band = 10.0
        dists = np.hypot(xs.astype(np.float32) - cx0, ys.astype(np.float32) - cy0)
        keep = np.abs(dists - float(r0)) <= band
        if np.any(keep):
            filtered_edges[ys[keep], xs[keep]] = 255
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_3_edge_filtered.png", filtered_edges)

    ys, xs = np.nonzero(filtered_edges)
    if xs.size < 30:
        print(f"[WARN] Too few edge points: {xs.size}")
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float32)

    # 5. Subsample to cap runtime
    if len(pts) > max_points:
        idx = np.random.choice(len(pts), size=max_points, replace=False)
        pts = pts[idx]

    if debug_prefix is not None:
        inlier_img = np.zeros_like(img)
        for pt in pts:
            cv2.circle(inlier_img, (int(pt[0]), int(pt[1])), 5, (255, 255, 255), 3)
        cv2.imwrite(f"{debug_prefix}_5_subpoints.png", inlier_img)

    # 6. RANSAC circle fit
    h, w = gray.shape[:2]
    circle, inlier_pts = fit_circle(pts, ransac_iters=ransac_iters, inlier_tol=inlier_tol, h=h, w=w)
    if circle is None:
        print(f"[WARN] RANSAC circle fit failed")
        return None
    
    if debug_prefix is not None:
        inlier_img = np.zeros_like(img)
        for pt in inlier_pts:
            cv2.circle(inlier_img, (int(pt[0]), int(pt[1])), 5, (255, 255, 255), 3)
        cv2.imwrite(f"{debug_prefix}_6_inliers.png", inlier_img)

    return circle




