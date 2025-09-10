from __future__ import annotations

"""
Brightness equalization utilities.

Applies robust, global gain matching on the moon region using the
detected circle as mask, with optional temporal smoothing, so that
image sequences play without brightness flicker.

Notes:
    - Operates on grayscale statistics but applies gain uniformly
      to all channels to preserve color balance.
    - Expects cropped images centered on the detected circle.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np

from .detect import Circle
from .io import imread, imwrite, write_jsonl
from .utils import list_images


def _circular_mask(h: int, w: int, cx: float, cy: float, r: float) -> np.ndarray:
    """Create a boolean circular mask.

    Args:
        h: Image height.
        w: Image width.
        cx: Circle center x coordinate in pixels.
        cy: Circle center y coordinate in pixels.
        r: Circle radius in pixels.

    Returns:
        Boolean mask of shape (H, W) where True indicates pixels inside the circle.
    """
    yy, xx = np.ogrid[:h, :w]
    dist2 = (xx - float(cx)) ** 2 + (yy - float(cy)) ** 2
    return dist2 <= float(r) ** 2


def _masked_median_luma(img: np.ndarray, mask: np.ndarray) -> float:
    """Compute the median of grayscale values within a mask.

    Args:
        img: Input image, numpy.ndarray of shape (H, W, 3) or (H, W), dtype=uint8.
        mask: Boolean mask, numpy.ndarray of shape (H, W), True for valid pixels.

    Returns:
        Median grayscale value in [0, 255]. Returns 0.0 if mask has no True.
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    m = mask.astype(bool)
    if not np.any(m):
        return 0.0
    return float(np.median(gray[m]))


def _refined_moon_mask(
    img: np.ndarray,
    circ_mask: np.ndarray,
    blur_ksize: int = 3,
    require_min_frac: float = 0.002,
) -> np.ndarray:
    """Refine a given circular moon mask by intersecting with the detected bright region.

    The procedure mirrors the bright-region step in `detect._detect_edge_points`:
    apply Otsu threshold on a lightly blurred grayscale image to obtain a bright mask,
    keep the largest connected component, then intersect it with the provided
    circular mask. If the refined region is too small, fall back to the input
    circular mask to keep processing robust.

    Args:
        img: Input image, numpy.ndarray of shape (H, W, 3) or (H, W), dtype=uint8.
        circ_mask: Boolean circular mask of shape (H, W), True inside the circle.
        blur_ksize: Gaussian blur kernel size, odd; 0/1 disables blur.
        require_min_frac: Minimum fraction of `circ_mask` area required for refined mask;
            otherwise fall back to `circ_mask`.

    Returns:
        Boolean mask of shape (H, W), True for ROI pixels.
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    if blur_ksize and blur_ksize > 1:
        gray = cv2.GaussianBlur(gray, (int(blur_ksize), int(blur_ksize)), 0)

    # Bright region via Otsu; keep largest connected component
    _, mask_raw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    num_br, lab_br, stats_br, _ = cv2.connectedComponentsWithStats(mask_raw, connectivity=8)
    if num_br <= 1:
        bright = mask_raw.astype(bool)
    else:
        areas = stats_br[1:, cv2.CC_STAT_AREA]
        largest_idx = int(np.argmax(areas)) + 1
        bright = (lab_br == largest_idx)

    # Intersect with provided circle to avoid background contamination
    refined = np.logical_and(bright, circ_mask.astype(bool))

    # Optional morphological open to clean small specks
    if np.any(refined):
        kernel = np.ones((3, 3), np.uint8)
        refined_u8 = cv2.morphologyEx(refined.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
        refined = refined_u8.astype(bool)

    # Fallback if too small
    circ_area = float(np.sum(circ_mask))
    refined_area = float(np.sum(refined))
    if circ_area <= 0 or refined_area < max(1.0, require_min_frac * circ_area):
        return circ_mask.astype(bool)
    return refined


@dataclass
class EqualizeParams:
    """Parameters controlling brightness equalization.

    Attributes:
        shrink_ratio: Inner ratio for the moon mask to avoid limb/edge, in (0, 1].
        ema_alpha: Exponential smoothing factor for gains, in [0, 1]. 0 disables smoothing.
        min_gain: Lower clamp for per-frame gain.
        max_gain: Upper clamp for per-frame gain.
        apply_space: Where to apply gain. "rgb" multiplies all channels uniformly;
            "ycrcb" scales luminance (Y) only to preserve chroma.
    """

    shrink_ratio: float = 0.92
    ema_alpha: float = 0.4
    min_gain: float = 0.5
    max_gain: float = 2.0
    apply_space: str = "rgb"


def equalize_brightness_dir(
    input_dir: Path | str,
    output_dir: Path | str,
    circles: dict[str, Circle],
    params: Optional[EqualizeParams] = None,
) -> List[dict]:
    """Equalize brightness for all images in a directory.

    Workflow:
        1) Build a per-frame refined moon mask: Otsu bright-region ∩ shrunk circle
           (falls back to circle-only if insufficient area).
        2) Compute masked median per frame; target is the median of per-frame medians.
        3) Compute per-frame gain g = target / median, clamp to [min_gain, max_gain].
        4) Apply EMA smoothing on gains with `ema_alpha`.
        5) Apply gain either in RGB (all channels) or luminance Y (YCrCb) but only
           inside the circular moon area; background pixels remain unchanged.

    Args:
        input_dir: Directory of input (cropped) images.
        output_dir: Where to write equalized images.
        circles: Mapping from filename to Circle(cx, cy, r, ...). Used to form masks.
        params: Equalization parameters. If None, defaults are used.

    Returns:
        A list of per-frame records with statistics and applied gain suitable for JSONL logging.

    Raises:
        FileNotFoundError: If no images are found in `input_dir`.
    """
    p = params or EqualizeParams()
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    paths = list_images(in_dir)
    if not paths:
        raise FileNotFoundError(f"No images found in {in_dir}")

    # First pass: compute per-frame medians
    medians: List[float] = []
    masks: List[np.ndarray] = []
    apply_masks: List[np.ndarray] = []
    imgs_cache: List[tuple[str, np.ndarray]] = []

    for path in paths:
        img = imread(path)
        H, W = img.shape[:2]
        # Center expected at crop center
        cx = W / 2.0
        cy = H / 2.0
        # Determine radius: prefer detected, fallback to inscribed radius
        c = circles.get(path.name)
        if c is not None and np.isfinite(c.r) and c.r > 0:
            r_raw = float(c.r)
        else:
            r_raw = min(W, H) * 0.48
        # Build masks: refined for statistics, full circle for application
        r_stat = max(1.0, min(r_raw * float(p.shrink_ratio), (W - 1) / 2.0, (H - 1) / 2.0))
        circ_mask_stat = _circular_mask(H, W, cx, cy, r_stat)
        mask = _refined_moon_mask(img, circ_mask_stat)
        r_apply = max(1.0, min(r_raw, (W - 1) / 2.0, (H - 1) / 2.0))
        circ_mask_apply = _circular_mask(H, W, cx, cy, r_apply)

        med = _masked_median_luma(img, mask)
        medians.append(med)
        masks.append(mask)
        apply_masks.append(circ_mask_apply)
        imgs_cache.append((path.name, img))

    # Target median across frames
    valid_meds = [m for m in medians if m > 0.0]
    if not valid_meds:
        target = 0.0
    else:
        target = float(np.median(np.array(valid_meds, dtype=np.float32)))

    # Second pass: compute gains (raw -> smoothed) and write outputs
    records: List[dict] = []
    g_prev: Optional[float] = None
    out_dir.mkdir(parents=True, exist_ok=True)
    eps = 1e-6
    for (fname, img), med, mask, apply_mask in zip(imgs_cache, medians, masks, apply_masks):
        # Compute raw gain and clamp
        if med <= eps or target <= eps:
            g_raw = 1.0
        else:
            g_raw = target / max(med, eps)
        g_raw = float(np.clip(g_raw, p.min_gain, p.max_gain))

        # EMA smoothing
        if g_prev is None or p.ema_alpha <= 0.0:
            g_smooth = g_raw
        else:
            a = float(p.ema_alpha)
            g_smooth = a * g_raw + (1.0 - a) * g_prev
        g_prev = g_smooth

        # Apply gain in the selected color space, only inside the circular moon region
        img_eq = _apply_gain(img, g_smooth, space=p.apply_space, mask=apply_mask)
        imwrite(out_dir / fname, img_eq)

        records.append({
            "filename": fname,
            "median": float(med),
            "target": float(target),
            "gain_raw": float(g_raw),
            "gain": float(g_smooth),
        })

    # Also write a JSONL for reproducibility
    write_jsonl(out_dir / "brightness.jsonl", records)
    return records


@dataclass
class HistMatchParams:
    """Parameters for histogram matching on the moon ROI.

    Attributes:
        shrink_ratio: Inner ratio for the moon mask to avoid limb/edge, in (0, 1].
        reference: Optional path to a reference image. If provided, its histogram
            (on ROI) is used as the target; otherwise, `ref_mode` decides.
        ref_mode: How to choose reference when `reference` is None. One of:
            - "first": use the first frame as reference (fixed reference).
            - "pooled": robust pooled CDF across frames (fixed reference).
            - "ema": dynamic reference that follows frames gradually (uses `ema_alpha`).
        apply_space: Color space for application. "ycrcb" adjusts luminance only;
            "rgb" applies mapping to all channels uniformly.
        ema_alpha: EMA smoothing factor for dynamic reference when `ref_mode="ema"`.
    """

    shrink_ratio: float = 0.92
    reference: Optional[Path | str] = None
    ref_mode: str = "pooled"
    apply_space: str = "ycrcb"
    ema_alpha: float = 0.25


def _masked_histogram(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute 256-bin histogram on masked grayscale.

    Args:
        gray: Input grayscale image, numpy.ndarray of shape (H, W), dtype=uint8.
        mask: Boolean mask, numpy.ndarray of shape (H, W), True for ROI pixels.

    Returns:
        hist: Counts array of shape (256,), dtype=float64. Sum equals number of masked pixels.
    """
    m = mask.astype(bool)
    if not np.any(m):
        return np.zeros(256, dtype=np.float64)
    vals = gray[m]
    hist, _ = np.histogram(vals, bins=256, range=(0, 256))
    return hist.astype(np.float64)


def _cdf_from_hist(hist: np.ndarray) -> np.ndarray:
    """Compute CDF from histogram.

    Args:
        hist: Histogram counts, shape (256,), dtype=float.

    Returns:
        cdf: Monotonic CDF in [0, 1], shape (256,), dtype=float64. All zeros if empty.
    """
    total = float(hist.sum())
    if total <= 0.0:
        return np.zeros(256, dtype=np.float64)
    pdf = hist / total
    cdf = np.cumsum(pdf)
    # Ensure exactly 1.0 at the end to avoid numerical drift
    cdf[-1] = 1.0
    return cdf


def _build_mapping_from_cdfs(src_cdf: np.ndarray, ref_cdf: np.ndarray) -> np.ndarray:
    """Build intensity mapping via CDF matching.

    Args:
        src_cdf: Source CDF, shape (256,), values in [0, 1].
        ref_cdf: Reference CDF, shape (256,), values in [0, 1].

    Returns:
        mapping: Lookup table of shape (256,), dtype=uint8. maps input gray -> output gray.
    """
    # Handle degenerate cases: empty or flat CDFs
    if not np.any(src_cdf) or not np.any(ref_cdf):
        return np.arange(256, dtype=np.uint8)
    x = np.linspace(0, 1, 256)
    # map src_cdf(i) -> ref intensity via interpolation on ref_cdf
    # ref_cdf may have flat regions; np.interp handles monotonic inputs.
    j = np.interp(src_cdf, ref_cdf, np.arange(256))
    j = np.clip(np.round(j), 0, 255).astype(np.uint8)
    return j


def _apply_luma_mapping(
    img: np.ndarray,
    lut: np.ndarray,
    space: str = "ycrcb",
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply 8-bit LUT to image luminance.

    Args:
        img: Input image, numpy.ndarray of shape (H, W, 3), dtype=uint8.
        lut: Lookup table, numpy.ndarray of shape (256,), dtype=uint8.
        space: "ycrcb" to map Y only; "rgb" to map each channel independently using same LUT.
        mask: Optional boolean mask, numpy.ndarray of shape (H, W), True for pixels to adjust.

    Returns:
        out: Output image, same shape/dtype as input.
    """
    if space.lower() == "rgb":
        # Apply to each channel uniformly
        mapped = cv2.LUT(img, lut)
        if mask is None:
            return mapped
        out = img.copy()
        mask = (mask[..., None]).repeat(3, -1)   # [H, W, 3]
        out[mask] = mapped[mask]
        return out
    # Default: Y channel in YCrCb
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y = ycc[:, :, 0]
    y_m = cv2.LUT(y, lut)
    if mask is None:
        ycc[:, :, 0] = y_m
    else:
        yc = ycc[:, :, 0]
        yc[mask] = y_m[mask]
        ycc[:, :, 0] = yc
    out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    return out


def _apply_gain(img: np.ndarray, gain: float, space: str = "rgb", mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply scalar gain to an image in RGB or luminance space.

    Args:
        img: Input image, numpy.ndarray of shape (H, W, 3) or (H, W), dtype=uint8.
        gain: Multiplicative gain factor.
        space: "rgb" multiplies all channels uniformly; "ycrcb" scales Y only.
        mask: Optional boolean mask, numpy.ndarray of shape (H, W), True for pixels to adjust.

    Returns:
        Output image with gain applied, same shape/dtype as input.

    Raises:
        ValueError: If `space` is unsupported.
    """
    if img.ndim == 2:
        if mask is None:
            out = (img.astype(np.float32) * float(gain))
            return np.clip(out, 0.0, 255.0).astype(np.uint8)
        out = img.copy().astype(np.float32)
        out[mask] = out[mask] * float(gain)
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    if space.lower() == "rgb":
        scaled = (img.astype(np.float32) * float(gain))
        scaled = np.clip(scaled, 0.0, 255.0).astype(np.uint8)
        if mask is None:
            return scaled
        out = img.copy()        # [H, W, 3], uint8
        mask = (mask[..., None]).repeat(3, -1)   # [H, W, 3]
        out[mask] = scaled[mask]
        return out
    elif space.lower() == "ycrcb":
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y = ycc[:, :, 0].astype(np.float32)
        if mask is None:
            y = y * float(gain)
        else:
            y[mask] = y[mask] * float(gain)
        ycc[:, :, 0] = np.clip(y, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    else:
        raise ValueError(f"Unsupported apply_space: {space}")


def match_histogram_dir(
    input_dir: Path | str,
    output_dir: Path | str,
    circles: dict[str, Circle],
    params: Optional[HistMatchParams] = None,
) -> List[dict]:
    """Match histograms of all images to a reference using the moon ROI.

    Workflow:
        1) For each frame, build a circular mask from detected radius (shrunk by `shrink_ratio`).
        2) Compute grayscale ROI histogram and its CDF per frame using refined mask.
        3) Select reference CDF: explicit reference image, or first frame, or pooled across frames.
        4) Build LUT by matching per-frame CDF to reference CDF.
        5) Apply LUT to luminance (Y in YCrCb) or RGB uniformly, but only inside the
           circular moon area; background pixels remain unchanged.

    Args:
        input_dir: Directory of input (cropped) images.
        output_dir: Where to write histogram-matched images.
        circles: Mapping from filename to Circle(cx, cy, r, ...). Used to form masks.
        params: Histogram matching parameters. If None, defaults are used.

    Returns:
        A list of per-frame records with statistics and applied configuration for JSONL logging.

    Raises:
        FileNotFoundError: If no images are found in `input_dir`.
        ValueError: If `params.ref_mode` is invalid.
    """
    p = params or HistMatchParams()
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    paths = list_images(in_dir)
    if not paths:
        raise FileNotFoundError(f"No images found in {in_dir}")

    # First pass: cache images, masks, and per-frame CDFs
    imgs_cache: List[tuple[Path, np.ndarray]] = []
    masks: List[np.ndarray] = []
    apply_masks: List[np.ndarray] = []
    cdfs: List[np.ndarray] = []
    meds: List[float] = []

    for path in paths:
        img = imread(path)
        H, W = img.shape[:2]
        cx = W / 2.0
        cy = H / 2.0
        c = circles.get(path.name)
        if c is not None and np.isfinite(c.r) and c.r > 0:
            r_raw = float(c.r)
        else:
            r_raw = min(W, H) * 0.48
        r = max(1.0, min(r_raw * float(p.shrink_ratio), (W - 1) / 2.0, (H - 1) / 2.0))
        # Build circular mask for statistics and refine via bright-region intersection
        circ_mask = _circular_mask(H, W, cx, cy, r)
        mask = _refined_moon_mask(img, circ_mask)
        # Build full circular mask for application (do not shrink)
        r_apply = max(1.0, min(r_raw, (W - 1) / 2.0, (H - 1) / 2.0))
        apply_masks.append(_circular_mask(H, W, cx, cy, r_apply))

        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        hist = _masked_histogram(gray, mask)
        cdf = _cdf_from_hist(hist)
        cdfs.append(cdf)
        masks.append(mask)
        imgs_cache.append((path, img))
        meds.append(float(np.median(gray[mask])) if np.any(mask) else 0.0)

    # Build reference CDF
    ref_cdf: np.ndarray
    ref_used: str
    if p.reference is not None:
        ref_path = Path(p.reference)
        # Attempt to read reference image
        ref_img = imread(ref_path)
        H, W = ref_img.shape[:2]
        cx = W / 2.0
        cy = H / 2.0
        c = circles.get(ref_path.name)
        if c is not None and np.isfinite(c.r) and c.r > 0:
            r_raw = float(c.r)
        else:
            r_raw = min(W, H) * 0.48
        r = max(1.0, min(r_raw * float(p.shrink_ratio), (W - 1) / 2.0, (H - 1) / 2.0))
        circ_mask_ref = _circular_mask(H, W, cx, cy, r)
        mask_ref = _refined_moon_mask(ref_img, circ_mask_ref)
        gray_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY) if ref_img.ndim == 3 else ref_img
        ref_hist = _masked_histogram(gray_ref, mask_ref)
        ref_cdf = _cdf_from_hist(ref_hist)
        ref_used = f"external:{ref_path.name}"
    else:
        mode = p.ref_mode.lower().strip()
        if mode == "first":
            ref_cdf = cdfs[0]
            ref_used = "first"
        elif mode == "pooled":
            # Pool histograms by averaging CDFs across frames (robust to outliers)
            ref_cdf = np.median(np.stack(cdfs, axis=0), axis=0)
            # Ensure monotonic and normalized
            ref_cdf = np.clip(ref_cdf, 0.0, 1.0)
            ref_cdf = np.maximum.accumulate(ref_cdf)
            ref_cdf[-1] = 1.0
            ref_used = "pooled"
        elif mode == "ema":
            # Dynamic reference initialized from the first frame and then
            # exponentially smoothed with subsequent frames to allow gradual change.
            ref_cdf = cdfs[0].copy()
            ref_used = f"ema:{p.ema_alpha:.3f}"
        else:
            raise ValueError(f"Invalid ref_mode: {p.ref_mode}")

    # Second pass: per-frame mapping and write outputs
    records: List[dict] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = (p.reference is None) and p.ref_mode.lower().strip() or None
    if mode == "ema":
        # Iterate in sequence order, slowly updating the reference CDF.
        alpha = float(p.ema_alpha)
        for (path, img), cdf, med, apply_mask in zip(imgs_cache, cdfs, meds, apply_masks):
            lut = _build_mapping_from_cdfs(cdf, ref_cdf)
            img_eq = _apply_luma_mapping(img, lut, space=p.apply_space, mask=apply_mask)
            imwrite(out_dir / path.name, img_eq)
            records.append({
                "filename": path.name,
                "ref": ref_used,
                "median": float(med),
                "apply_space": p.apply_space,
            })
            # Update dynamic reference toward current frame's CDF
            ref_cdf = ((1.0 - alpha) * ref_cdf + alpha * cdf).astype(np.float64)
            # Re-enforce monotonicity and final 1.0
            ref_cdf = np.clip(ref_cdf, 0.0, 1.0)
            ref_cdf = np.maximum.accumulate(ref_cdf)
            ref_cdf[-1] = 1.0
    else:
        for (path, img), cdf, med, apply_mask in zip(imgs_cache, cdfs, meds, apply_masks):
            lut = _build_mapping_from_cdfs(cdf, ref_cdf)
            img_eq = _apply_luma_mapping(img, lut, space=p.apply_space, mask=apply_mask)
            imwrite(out_dir / path.name, img_eq)
            records.append({
                "filename": path.name,
                "ref": ref_used,
                "median": float(med),
                "apply_space": p.apply_space,
            })

    write_jsonl(out_dir / "histmatch.jsonl", records)
    return records
