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


def detect_moon_circle(
    img: np.ndarray,
    canny_low: int = 50,
    canny_high: int = 220,
    max_points: int = 4000,
    ransac_iters: int = 2000,
    inlier_tol: float = 2.5,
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
    h, w = gray.shape[:2]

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
    
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_closed = cv2.morphologyEx(mask_kept, cv2.MORPH_CLOSE, k_close, iterations=1)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_moon = cv2.dilate(mask_closed, k_dil, iterations=1)
    
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_0c_bright_mask.png", mask_moon)
    # 1. Detect edges, only in bright region
    edges_raw = cv2.Canny(gray, canny_low, canny_high, L2gradient=True)
    edges = cv2.bitwise_and(edges_raw, edges_raw, mask=mask_moon)
    # Fallback to all edges if too few edges after masking
    if np.count_nonzero(edges) < 30:
        edges = edges_raw
        
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_1_edge.png", edges)

    # 2. Dilate edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    a = cv2.dilate(edges, kernel, iterations=1)
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_2_a_dilate.png", a)

    # 3. Connected components on a, remove small components -> b
    num, labels, stats, _ = cv2.connectedComponentsWithStats(a, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.where(areas >= 100)[0]  # keep components with area >= 64 pixels
    keep = keep[keep != 0]  # exclude background 0
    if keep.size > 0:
        mask_b = np.isin(labels, keep)
    else:
        mask_b = np.zeros_like(labels, dtype=bool)
    b = (mask_b.astype(np.uint8)) * 255

    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_3_b_cc.png", b)

    # 4. Filter original edges by b -> filtered_edges
    filtered_edges = cv2.bitwise_and(edges, edges, mask=b)
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_4_filtered_edge.png", filtered_edges)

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

    best_inliers = -1
    best_model: Optional[Tuple[float, float, float]] = None

    reject_reason = {"fit_model":0, "radius":0, "boundary":0}

    # RANSAC sampling with distance constraints between sampled points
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
        return None

    cx, cy, r = best_model
    inlier_ratio = best_inliers / float(len(pts))

    # Optional local refinement by least-squares on inliers
    d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    mask = np.abs(d - r) <= inlier_tol
    inlier_pts = pts[mask]

    if debug_prefix is not None:
        inlier_img = np.zeros_like(img)
        for pt in inlier_pts:
            cv2.circle(inlier_img, (int(pt[0]), int(pt[1])), 5, (255, 255, 255), 3)
        cv2.imwrite(f"{debug_prefix}_6_inliers.png", inlier_img)
        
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

    return Circle(float(cx), float(cy), float(r), float(inlier_ratio))


def draw_circle_overlay(img: np.ndarray, circle: Circle) -> np.ndarray:
    out = img.copy()
    c = (int(round(circle.cx)), int(round(circle.cy)))
    r = int(round(circle.r))
    cv2.circle(out, c, r, (0, 255, 0), 4)
    cv2.circle(out, c, 3, (0, 0, 255), 3)
    return out


def compute_canny_edges(
    img: np.ndarray,
    canny_low: int = 50,
    canny_high: int = 150,
    blur_ksize: int = 3,
) -> np.ndarray:
    """Compute and return Canny edge map as uint8 image (H, W).

    Uses the same preprocessing as detect_moon_circle for consistency.
    """
    gray = img
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur_ksize > 1:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    edges = cv2.Canny(gray, canny_low, canny_high, L2gradient=True)
    return edges
