from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List, Iterable, Union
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

def _detect_edge_points(
    img: np.ndarray,
    *,
    canny_low: int = 50,
    canny_high: int = 150,
    blur_ksize: int = 3,
    debug_prefix: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute edges and edge points on the bright region mask only.

    Args:
        img: 输入图像, numpy.ndarray 形状为 (H, W, 3) 或 (H, W), dtype=uint8.
        canny_low: Canny 低阈值.
        canny_high: Canny 高阈值.
        blur_ksize: 高斯模糊核大小, 奇数.
        debug_prefix: 若不为 None, 写入调试图像前缀.

    Returns:
        edges: 边缘图, uint8 形状为 (H, W).
        pts: 边缘点坐标, numpy.ndarray 形状为 (N, 2), dtype=float32, 列为 (x, y).
    """
    gray = img
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur_ksize > 1:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    # Step 0: bright mask via Otsu, keep largest component
    _, mask_raw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_1_bright_raw.png", mask_raw)
    num_br, lab_br, stats_br, _ = cv2.connectedComponentsWithStats(mask_raw, connectivity=8)
    if num_br <= 1:
        mask_kept = mask_raw
    else:
        areas = stats_br[1:, cv2.CC_STAT_AREA]
        largest_idx = int(np.argmax(areas)) + 1
        mask_kept = (lab_br == largest_idx).astype(np.uint8) * 255
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_2_bright_kept.png", mask_kept)

    # Step 1: edges on mask
    edges = cv2.Canny(mask_kept, canny_low, canny_high, L2gradient=True)
    if debug_prefix is not None:
        cv2.imwrite(f"{debug_prefix}_3_edge.png", edges)

    # Step 2: collect edge points directly without further filtering
    ys, xs = np.nonzero(edges)
    if xs.size > 0:
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
    else:
        pts = np.empty((0, 2), dtype=np.float32)
    return edges, pts


def draw_circle_overlay(img: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    """Overlay a circle on the image and return a copy.

    Args:
        img: 输入图像, numpy.ndarray 形状为 (H, W, 3) 或 (H, W), dtype=uint8.
        cx: 圆心 x 坐标.
        cy: 圆心 y 坐标.
        r: 圆半径, 像素.

    Returns:
        已叠加圆形的图像副本, 与输入通道数一致.
    """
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
    inlier_tol: float = 10.0,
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

    edges, _ = _detect_edge_points(
        img,
        canny_low=canny_low,
        canny_high=canny_high,
        blur_ksize=blur_ksize,
        debug_prefix=debug_prefix,
    )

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
            cv2.imwrite(f"{debug_prefix}_4_min_enclosing_circle.png", tmp)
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
        cv2.imwrite(f"{debug_prefix}_5_edge_filtered.png", filtered_edges)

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
        cv2.imwrite(f"{debug_prefix}_6_subpoints.png", inlier_img)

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
        cv2.imwrite(f"{debug_prefix}_7_inliers.png", inlier_img)

    return circle



def manual_check(
    items: Iterable[tuple[str, np.ndarray, Optional[Circle]]],
    *,
    canny_low: int = 50,
    canny_high: int = 150,
    blur_ksize: int = 3,
    ransac_iters: int = 4000,
    inlier_tol: float = 10.0,
    window_name: str = "Manual Check",
) -> Dict[str, Optional[Circle]]:
    """Interactive review and correction for circle detections.

    显示每张图像及当前圆形结果, 提供按钮: "OK", "clear", "detect edge", "crop"。
    初始窗口大小为 1000x1000。
    - OK: 接受当前结果并跳到下一张.
    - clear: 清空当前检测结果与手动选择点.
    - detect edge: 运行与 detect_moon_circle 相同流程的边缘检测, 用红色显示边缘点.
    - crop: 在当前显示区域上选择矩形 ROI, 仅在该 ROI 范围内显示与交互; 所有拟合与坐标计算依然在原图坐标系下进行。
    鼠标左键点击可选择角点; 当选择点数≥3 时, 自动 RANSAC 拟合圆并叠加显示。

    Args:
        items: 迭代器, 元素为 (filename, image, initial_circle)。
        canny_low: Canny 低阈值.
        canny_high: Canny 高阈值.
        blur_ksize: 高斯模糊核大小.
        ransac_iters: RANSAC 迭代次数.
        inlier_tol: RANSAC 内点阈值.
        window_name: 窗口名称.

    Returns:
        filename -> Circle 的字典; 若某图像被 clear, 则对应值为 None。
    """
    items_list: List[tuple[str, np.ndarray, Optional[Circle]]] = list(items)
    results: Dict[str, Optional[Circle]] = {name: circ for name, _, circ in items_list}
    if not items_list:
        return results

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    # Set initial window size to 1000x1000 for consistent layout
    try:
        cv2.resizeWindow(window_name, 1000, 1000)
    except Exception:
        # Some environments may not support programmatic resize; ignore.
        pass
    idx = 0
    select_pts: List[tuple[int, int]] = []
    edge_pts_xy_disp: Optional[np.ndarray] = None  # display coords
    edge_pts_xy_orig: Optional[np.ndarray] = None  # original coords
    show_edges = False

    # crop rectangle in original image coords: (x, y, w, h); None means full image
    crop_xywh_orig: Optional[tuple[int, int, int, int]] = None

    # target display size (approx 1080p bounding box)
    TARGET_W, TARGET_H = 1920, 1080

    def make_ui_metrics(Hd: int, Wd: int) -> tuple[int, int, int]:
        # dynamic sizes based on display resolution
        btn_h = int(max(36, min(90, 0.06 * Hd)))
        gap = int(max(8, min(24, 0.015 * Wd)))
        btn_w = int(max(120, min(int(Wd * 0.18), 280)))
        return btn_h, gap, btn_w

    def draw_ui(base_disp: np.ndarray, circ: Optional[Circle], scale: float, img_name: str,
                crop_offset: tuple[int, int]) -> tuple[np.ndarray, int, int, int]:
        Hd, Wd = base_disp.shape[:2]
        BTN_H, GAP, BTN_W = make_ui_metrics(Hd, Wd)
        # panel above image
        panel = np.full((BTN_H, Wd, 3), 30, dtype=base_disp.dtype)
        view = np.vstack([panel, base_disp.copy()])
        # draw scaled circle and selected points onto image region (offset by BTN_H)
        if circ is not None:
            offx, offy = crop_offset
            sx, sy, sr = (circ.cx - offx) * scale, (circ.cy - offy) * scale, circ.r * scale
            cv2.circle(view, (int(round(sx)), int(round(sy + BTN_H))), int(round(sr)), (0, 255, 0), 2)
            cv2.circle(view, (int(round(sx)), int(round(sy + BTN_H))), 3, (0, 0, 255), 2)
        for (px, py) in select_pts:
            if 0 <= px < Wd and 0 <= py < Hd:
                cv2.circle(view, (px, py + BTN_H), 4, (0, 0, 255), -1)
        # draw edge points
        if show_edges and edge_pts_xy_disp is not None and edge_pts_xy_disp.size > 0:
            for ex, ey in edge_pts_xy_disp.astype(int):
                if 0 <= ex < Wd and 0 <= ey < Hd:
                    cv2.circle(view, (int(ex), int(ey) + BTN_H), 1, (255, 0, 255), -1)
        # draw buttons on panel region (y in [0, BTN_H))
        btn_y1 = 4
        btn_y2 = BTN_H - 6
        btns = {
            "OK": (GAP, btn_y1, GAP + BTN_W, btn_y2),
            "clear": (GAP * 2 + BTN_W, btn_y1, GAP * 2 + BTN_W * 2, btn_y2),
            "detect edge": (GAP * 3 + BTN_W * 2, btn_y1, GAP * 3 + BTN_W * 3, btn_y2),
            "crop": (GAP * 4 + BTN_W * 3, btn_y1, GAP * 4 + BTN_W * 4, btn_y2),
        }
        # dynamic font sizing to center text and keep crisp
        font = cv2.FONT_HERSHEY_SIMPLEX
        # target font scale based on button height
        base_scale = max(0.5, min(1.6, BTN_H / 38.0))
        base_thickness = max(1, int(round(BTN_H / 20.0)))
        for label, (x1, y1, x2, y2) in btns.items():
            cv2.rectangle(view, (x1, y1), (x2, y2), (220, 220, 220), -1)
            cv2.rectangle(view, (x1, y1), (x2, y2), (10, 10, 10), 2)
            # adjust scale to fit width if necessary
            scale = base_scale
            thickness = base_thickness
            (tw, th), bl = cv2.getTextSize(label, font, scale, thickness)
            max_w = (x2 - x1) - 16
            if tw > max_w and tw > 0:
                scale = scale * (max_w / float(tw))
                (tw, th), bl = cv2.getTextSize(label, font, scale, thickness)
            # center text
            tx = x1 + ((x2 - x1) - tw) // 2
            ty = y1 + ((y2 - y1) + th) // 2
            # draw solid black text
            cv2.putText(view, label, (tx, ty), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)

        # draw image name area as a full-height button-like panel on the right
        info_label = img_name
        last_x2 = GAP * 4 + BTN_W * 4
        rect_x1 = min(last_x2 + GAP, Wd - GAP)
        rect_x2 = Wd - GAP
        if rect_x2 > rect_x1:
            # fill rect with same height as other buttons
            cv2.rectangle(view, (rect_x1, btn_y1), (rect_x2, btn_y2), (220, 220, 220), -1)
            cv2.rectangle(view, (rect_x1, btn_y1), (rect_x2, btn_y2), (10, 10, 10), 2)
            # dynamic font based on BTN_H; adjust to fit width if needed
            info_scale = max(0.5, min(1.4, BTN_H / 38.0))
            info_th = max(1, int(round(BTN_H / 20.0)))
            (iw, ih), _ = cv2.getTextSize(info_label, font, info_scale, info_th)
            max_w = (rect_x2 - rect_x1) - 16
            if iw > max_w and iw > 0:
                info_scale = info_scale * (max_w / float(iw))
                (iw, ih), _ = cv2.getTextSize(info_label, font, info_scale, info_th)
            tx = rect_x1 + ((rect_x2 - rect_x1) - iw) // 2
            ty = btn_y1 + ((btn_y2 - btn_y1) + ih) // 2
            cv2.putText(view, info_label, (tx, ty), font, info_scale, (0, 0, 0), info_th, cv2.LINE_AA)
        return view, BTN_H, GAP, BTN_W

    def which_button(x: int, y: int, BTN_H: int, Wd: int, GAP: int, BTN_W: int) -> Optional[str]:
        if not (0 <= y < BTN_H):
            return None
        rects = [
            ("OK", (GAP, 4, GAP + BTN_W, BTN_H - 6)),
            ("clear", (GAP * 2 + BTN_W, 4, GAP * 2 + BTN_W * 2, BTN_H - 6)),
            ("detect edge", (GAP * 3 + BTN_W * 2, 4, GAP * 3 + BTN_W * 3, BTN_H - 6)),
            ("crop", (GAP * 4 + BTN_W * 3, 4, GAP * 4 + BTN_W * 4, BTN_H - 6)),
        ]
        for name, (x1, y1, x2, y2) in rects:
            if x1 <= x <= x2 and y1 <= y <= y2:
                return name
        return None

    click_action: Optional[str] = None

    def on_mouse(event, x, y, flags, userdata):
        nonlocal click_action, select_pts
        (Hd, Wd, BTN_H, GAP, BTN_W, scale) = userdata
        if event == cv2.EVENT_LBUTTONDOWN:
            btn = which_button(x, y, BTN_H, Wd, GAP, BTN_W)
            if btn is not None:
                click_action = btn
                return
            # normal click -> add point (snap to edge if close)
            if y < BTN_H:
                return  # clicks in panel outside image are ignored
            y_img = y - BTN_H
            if edge_pts_xy_disp is not None and edge_pts_xy_disp.size > 0:
                dx = edge_pts_xy_disp[:, 0] - float(x)
                dy = edge_pts_xy_disp[:, 1] + float(BTN_H) - float(y)  # display coords have BTN_H offset when drawn
                d2 = dx * dx + dy * dy
                j = int(np.argmin(d2))
                if d2[j] <= 100.0:
                    sx, sy = int(edge_pts_xy_disp[j, 0]), int(edge_pts_xy_disp[j, 1])
                else:
                    sx, sy = x, y_img
            else:
                sx, sy = x, y_img
            # clamp to image bounds
            sx = int(np.clip(sx, 0, Wd - 1))
            sy = int(np.clip(sy, 0, Hd - 1))
            select_pts.append((sx, sy))

    while 0 <= idx < len(items_list):
        name, img, circ = items_list[idx]
        H, W = img.shape[:2]
        # derive sub-image according to crop
        if crop_xywh_orig is not None:
            cx0, cy0, cw, ch = crop_xywh_orig
            cx0 = int(max(0, min(cx0, W - 1)))
            cy0 = int(max(0, min(cy0, H - 1)))
            cw = int(max(1, min(cw, W - cx0)))
            ch = int(max(1, min(ch, H - cy0)))
            cx1 = cx0 + cw
            cy1 = cy0 + ch
            sub_img = img[cy0:cy1, cx0:cx1]
            sub_h, sub_w = sub_img.shape[:2]
            crop_offset = (cx0, cy0)
        else:
            sub_img = img
            sub_h, sub_w = H, W
            crop_offset = (0, 0)

        scale = min(TARGET_W / float(sub_w), TARGET_H / float(sub_h), 1.0)
        # prepare display image
        base_disp = sub_img if sub_img.ndim == 3 else cv2.cvtColor(sub_img, cv2.COLOR_GRAY2BGR)
        if scale < 1.0:
            Wd, Hd = int(round(sub_w * scale)), int(round(sub_h * scale))
            base_disp = cv2.resize(base_disp, (Wd, Hd), interpolation=cv2.INTER_AREA)
        else:
            Hd, Wd = sub_h, sub_w
        view, BTN_H, GAP, BTN_W = draw_ui(base_disp, circ, scale, name, crop_offset)
        cv2.setMouseCallback(window_name, on_mouse, (Hd, Wd, BTN_H, GAP, BTN_W, scale))

        while True:
            # refit with RANSAC if enough points
            if len(select_pts) >= 3:
                # map display points back to original scale for fitting
                pts_np_disp = np.array(select_pts, dtype=np.float32)
                offx, offy = crop_offset
                pts_np = pts_np_disp / float(scale) + np.array([[float(offx), float(offy)]], dtype=np.float32)
                fitted, _ = fit_circle(pts_np, ransac_iters=ransac_iters, inlier_tol=inlier_tol, h=H, w=W)
                if fitted is not None:
                    circ = fitted
                    results[name] = circ
            # redraw
            view, BTN_H, GAP, BTN_W = draw_ui(base_disp, circ, scale, name, crop_offset)
            cv2.imshow(window_name, view)
            key = cv2.waitKey(30) & 0xFF
            action = None
            if key in (ord('o'), ord('O')):
                action = 'OK'
            elif key in (ord('c'), ord('C')):
                action = 'clear'
            elif key in (ord('d'), ord('D')):
                action = 'detect edge'
            elif key in (ord('x'), ord('X')):
                action = 'crop'
            elif key == 27:  # ESC
                cv2.destroyWindow(window_name)
                return results
            if click_action is not None:
                action = click_action
                click_action = None

            if action is None:
                continue
            if action == 'OK':
                items_list[idx] = (name, img, circ)
                idx += 1
                select_pts = []
                edge_pts_xy_disp = None
                edge_pts_xy_orig = None
                show_edges = False
                crop_xywh_orig = None  # reset crop for next image
                break
            elif action == 'clear':
                circ = None
                results[name] = None
                select_pts = []
                # stay on current image for rework
            elif action == 'detect edge':
                show_edges = True
                if crop_xywh_orig is not None:
                    cx0, cy0, cw, ch = crop_xywh_orig
                    cx0 = int(max(0, min(cx0, W - 1)))
                    cy0 = int(max(0, min(cy0, H - 1)))
                    cw = int(max(1, min(cw, W - cx0)))
                    ch = int(max(1, min(ch, H - cy0)))
                    sub = img[cy0:cy0+ch, cx0:cx0+cw]
                    _, pts_local = _detect_edge_points(sub, canny_low=canny_low, canny_high=canny_high, blur_ksize=blur_ksize)
                    if pts_local is not None and pts_local.size > 0:
                        edge_pts_xy_orig = pts_local + np.array([[cx0, cy0]], dtype=np.float32)
                        edge_pts_xy_disp = (pts_local * float(scale))
                    else:
                        edge_pts_xy_orig = None
                        edge_pts_xy_disp = None
                else:
                    _, pts = _detect_edge_points(img, canny_low=canny_low, canny_high=canny_high, blur_ksize=blur_ksize)
                    edge_pts_xy_orig = pts
                    if pts is not None and pts.size > 0:
                        edge_pts_xy_disp = (pts * float(scale))
                    else:
                        edge_pts_xy_disp = None
            elif action == 'crop':
                # interactive ROI selection on the current display image (no top panel)
                try:
                    roi = cv2.selectROI(window_name, base_disp, showCrosshair=True, fromCenter=False)
                except Exception:
                    roi = (0, 0, 0, 0)
                rx, ry, rw, rh = map(int, roi)
                if rw > 0 and rh > 0:
                    # map display ROI back to original coordinates considering current crop offset
                    offx, offy = crop_offset
                    x0_new = int(round(rx / float(scale))) + int(offx)
                    y0_new = int(round(ry / float(scale))) + int(offy)
                    w_new = int(round(rw / float(scale)))
                    h_new = int(round(rh / float(scale)))
                    # clamp within original image bounds
                    x0_new = max(0, min(x0_new, W - 1))
                    y0_new = max(0, min(y0_new, H - 1))
                    w_new = max(1, min(w_new, W - x0_new))
                    h_new = max(1, min(h_new, H - y0_new))
                    crop_xywh_orig = (x0_new, y0_new, w_new, h_new)
                    # reset interactive per-view state
                    select_pts = []
                    edge_pts_xy_disp = None
                    edge_pts_xy_orig = None
                    show_edges = False
                    # leave inner loop to rebuild view with new crop
                    break

    cv2.destroyWindow(window_name)
    return results
