from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from moonstack.utils import *
from moonstack.io import imread, imwrite, write_circles_csv, read_circles_csv, write_jsonl
from moonstack.detect import detect_moon_circle, draw_circle_overlay, Circle, manual_check
from moonstack.crop import crop_around_center
from moonstack.align import estimate_similarity_transform, apply_affine
from moonstack.brightness import (
    equalize_brightness_dir,
    EqualizeParams,
    match_histogram_dir,
    HistMatchParams,
)


def cmd_detect(args: argparse.Namespace) -> None:
    in_dir = Path(args.input)
    out_dir = ensure_dir(args.output + "/detected")
    debug_dir = ensure_dir(args.output + "/debug") if args.debug else None

    # Load existing detection results if skipping is enabled
    existing: dict[str, Circle] = {}
    csv_path = out_dir / "circles.csv"
    if args.skip_detected and csv_path.exists():
        try:
            existing = read_circles_csv(csv_path)
            print(f"[Detect]: loaded existing results from {csv_path} ({len(existing)} entries)")
        except Exception as e:
            print(f"[WARN] Failed to read existing results {csv_path}: {e}")

    items: list[tuple[str, np.ndarray, Optional[Circle]]] = []
    for p in list_images(in_dir):
        print(f"[Detect]: processing image {p}")
        img = imread(p)

        # If skipping already-detected images and result exists, reuse it
        if args.skip_detected and p.name in existing:
            circle = existing[p.name]
            print(f"[Detect]: skip-detected hit, reuse result for {p.name}")
        else:
            debug_prefix = (debug_dir / basename_no_ext(p)) if args.debug else None
            circle = detect_moon_circle(img, debug_prefix=debug_prefix)
            if circle is None:
                print(f"[WARN] Detection failed: {p}")
        items.append((p.name, img, circle))

    # Start with auto-detected results
    results: dict[str, Optional[Circle]] = {name: circ for name, _, circ in items}

    # 1) Manual check (independent of preview)
    if getattr(args, "manual", False):
        print("[Detect]: Entering manual check UI...")
        results = manual_check(items)

    # Write CSV from final results
    rows = [(fname, circ) for fname, circ in results.items() if circ is not None]
    write_circles_csv(out_dir / "circles.csv", rows)

    # 2) Preview overlays (independent of manual)
    if getattr(args, "preview", False):
        for fname, img, _ in items:
            circ = results.get(fname)
            if circ is not None:
                overlay = draw_circle_overlay(img, circ.cx, circ.cy, circ.r)
                imwrite(out_dir / f"{basename_no_ext(fname)}.jpg", overlay)



def cmd_crop(args: argparse.Namespace) -> None:
    in_dir = Path(args.input)
    out_dir = ensure_dir(args.output + "/cropped")

    if Path(args.output + "/detected/circles.csv").exists():
        circ = read_circles_csv(args.output + "/detected/circles.csv")
    else:
        circ = {}
    size = (args.width if args.width else args.size, args.height if args.height else args.size)

    for p in list_images(in_dir):
        print(f"[Crop]: cropping image {p}, output size {size}")
        img = imread(p)
        c: Optional[Circle] = circ.get(p.name)
        # Compute on-the-fly if circle not found in CSV
        if c is None:
            c = detect_moon_circle(img)
        if c is None:
            print(f"[WARN] Skip (no circle): {p}")
            continue
        crop = crop_around_center(img, (c.cx, c.cy), size=size)
        imwrite(out_dir / p.name, crop)


def cmd_align(args: argparse.Namespace) -> None:
    in_dir = Path(args.input)
    out_dir = ensure_dir(args.output)
    paths = list_images(in_dir)
    if not paths:
        print("No images found")
        return
    ref_img = imread(paths[0])
    H, W = ref_img.shape[:2]
    records = []
    imwrite(out_dir / paths[0].name, ref_img)
    for p in paths[1:]:
        img = imread(p)
        res = estimate_similarity_transform(img, ref_img)
        aligned = apply_affine(img, res.M, (W, H))
        imwrite(out_dir / p.name, aligned)
        records.append({
            "filename": p.name,
            "success": res.success,
            "num_inliers": res.num_inliers,
            "num_matches": res.num_matches,
            "M": res.M.tolist(),
        })
    if args.transforms:
        write_jsonl(args.transforms, records)
        print(f"Wrote transforms: {args.transforms}")


def cmd_equalize(args: argparse.Namespace) -> None:
    """Equalize brightness across cropped images using detected circles.

    Reads `circles.csv` to build a moon mask per image, computes a robust
    per-frame gain to match a global target median, applies optional temporal
    smoothing, and writes outputs under `<output>/equalized`.

    Args:
        args: Parsed CLI namespace with fields: input, output, circles (optional),
            ema_alpha, mask_shrink, min_gain, max_gain.
    """
    in_dir = Path(args.input)
    out_dir = ensure_dir(args.output + "/equalized")

    # Prefer explicit circles path; otherwise default to output/detected/circles.csv
    circles_path = Path(args.circles) if getattr(args, "circles", None) else (Path(args.output) / "detected" / "circles.csv")
    circles: dict[str, Circle] = {}
    if circles_path.exists():
        try:
            circles = read_circles_csv(circles_path)
            print(f"[Equalize]: loaded circles from {circles_path} ({len(circles)} entries)")
        except Exception as e:
            print(f"[WARN] Failed to read circles: {circles_path}: {e}")
    else:
        print(f"[WARN] circles.csv not found at {circles_path}, falling back to inscribed mask.")

    params = EqualizeParams(
        shrink_ratio=float(args.mask_shrink),
        ema_alpha=float(args.ema_alpha),
        min_gain=float(args.min_gain),
        max_gain=float(args.max_gain),
    )
    records = equalize_brightness_dir(in_dir, out_dir, circles, params)
    print(f"[Equalize]: processed {len(records)} images; wrote {out_dir}")


def cmd_histmatch(args: argparse.Namespace) -> None:
    """Histogram-match brightness across cropped images using the moon ROI.

    Allows both fixed and gradually varying references:
        - reference image: match to its ROI CDF.
        - ref_mode="first" or "pooled": fixed reference CDF.
        - ref_mode="ema": dynamic reference via EMA to allow slow changes (no flicker).

    Writes outputs under `<output>/histmatched`.

    Args:
        args: Parsed CLI namespace with fields: input, output, circles (optional),
            ref_mode, reference, ema_alpha, mask_shrink, apply_space.
    """
    in_dir = Path(args.input)
    out_dir = ensure_dir(args.output + "/histmatched")

    # Prefer explicit circles path; otherwise default to output/detected/circles.csv
    circles_path = Path(args.circles) if getattr(args, "circles", None) else (Path(args.output) / "detected" / "circles.csv")
    circles: dict[str, Circle] = {}
    if circles_path.exists():
        try:
            circles = read_circles_csv(circles_path)
            print(f"[HistMatch]: loaded circles from {circles_path} ({len(circles)} entries)")
        except Exception as e:
            print(f"[WARN] Failed to read circles: {circles_path}: {e}")
    else:
        print(f"[WARN] circles.csv not found at {circles_path}, falling back to inscribed mask.")

    params = HistMatchParams(
        shrink_ratio=float(args.mask_shrink),
        reference=str(args.reference) if getattr(args, "reference", None) else None,
        ref_mode=str(args.ref_mode),
        apply_space=str(args.apply_space),
        ema_alpha=float(args.ema_alpha),
    )
    records = match_histogram_dir(in_dir, out_dir, circles, params)
    print(f"[HistMatch]: processed {len(records)} images; wrote {out_dir}")

def cmd_process(args: argparse.Namespace) -> None:
    # Combined pipeline: detect->crop->align

    # 1) detect
    d_ns = argparse.Namespace(input=args.input, output=args.output, preview=False)
    cmd_detect(d_ns)

    # 2) crop
    crop_dir = Path(args.output) / "cropped"
    c_ns = argparse.Namespace(input=args.input, output=str(crop_dir), size=args.size, width=args.width, height=args.height)
    cmd_crop(c_ns)

    # 3) equalize brightness on cropped outputs
    # Note: cmd_crop writes under <output>/cropped/cropped when called with output=<output>/cropped
    # so we point equalize input to that actual directory.
    eq_input = crop_dir / "cropped"
    eq_out_root = Path(args.output)
    e_ns = argparse.Namespace(
        input=str(eq_input),
        output=str(eq_out_root),
        circles=str(Path(args.output) / "detected" / "circles.csv"),
        ema_alpha=0.4,
        mask_shrink=0.92,
        min_gain=0.5,
        max_gain=2.0,
    )
    cmd_equalize(e_ns)

    # 4) align (use equalized outputs as input)
    align_dir = Path(args.output) / "aligned"
    a_ns = argparse.Namespace(input=str(eq_out_root / "equalized"), output=str(align_dir), transforms=args.transforms)
    cmd_align(a_ns)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="moonstack", description="Simple lunar image align tool")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_detect = sub.add_parser("detect", help="Detect lunar circle per image")
    p_detect.add_argument("--input", required=True, help="Input directory of images")
    p_detect.add_argument("--output", help="Output directory")
    p_detect.add_argument("--preview", action="store_true", help="Write overlay previews")
    p_detect.add_argument("--debug", action="store_true", help="Write debug images")
    p_detect.add_argument("--skip-detected", action="store_true", help="Skip images with existing detection results")
    p_detect.add_argument("--manual", action="store_true", help="After auto-detect, open interactive review UI")
    p_detect.set_defaults(func=cmd_detect)

    p_crop = sub.add_parser("crop", help="Crop images around detected center")
    p_crop.add_argument("--input", required=True, help="Input directory of images")
    p_crop.add_argument("--output", required=True, help="Output directory for crops")
    p_crop.add_argument("--size", type=int, default=512, help="Square crop size (used if width/height not provided)")
    p_crop.add_argument("--width", type=int, help="Crop width")
    p_crop.add_argument("--height", type=int, help="Crop height")
    p_crop.set_defaults(func=cmd_crop)

    p_align = sub.add_parser("align", help="Align cropped images to first frame")
    p_align.add_argument("--input", required=True, help="Input directory (cropped images)")
    p_align.add_argument("--output", required=True, help="Output directory for aligned images")
    p_align.add_argument("--transforms", help="Output JSONL with affine transforms and stats")
    p_align.set_defaults(func=cmd_align)

    p_equal = sub.add_parser("equalize", help="Equalize brightness across images")
    p_equal.add_argument("--input", required=True, help="Input directory (cropped images)")
    p_equal.add_argument("--output", required=True, help="Output root directory (writes to output/equalized)")
    p_equal.add_argument("--circles", help="Path to circles.csv; default uses output/detected/circles.csv")
    p_equal.add_argument("--ema-alpha", type=float, default=0.4, help="EMA smoothing alpha for gains [0-1]")
    p_equal.add_argument("--mask-shrink", type=float, default=0.92, help="Mask shrink ratio to avoid limb [0-1]")
    p_equal.add_argument("--min-gain", type=float, default=0.5, help="Lower clamp for gain")
    p_equal.add_argument("--max-gain", type=float, default=2.0, help="Upper clamp for gain")
    p_equal.add_argument(
        "--apply-space",
        choices=["rgb", "ycrcb"],
        default="rgb",
        help="Apply gain in RGB (all channels) or luminance Y (YCrCb)",
    )
    p_equal.set_defaults(func=cmd_equalize)

    p_hist = sub.add_parser("histmatch", help="Histogram-match brightness across images")
    p_hist.add_argument("--input", required=True, help="Input directory (cropped images)")
    p_hist.add_argument("--output", required=True, help="Output root directory (writes to output/histmatched)")
    p_hist.add_argument("--circles", help="Path to circles.csv; default uses output/detected/circles.csv")
    p_hist.add_argument("--reference", help="Reference image path; if omitted, use ref-mode")
    p_hist.add_argument(
        "--ref-mode",
        choices=["first", "pooled", "ema"],
        default="ema",
        help="Reference strategy: fixed (first/pooled) or dynamic EMA",
    )
    p_hist.add_argument("--ema-alpha", type=float, default=0.25, help="EMA alpha for dynamic reference [0-1]")
    p_hist.add_argument("--mask-shrink", type=float, default=0.92, help="Mask shrink ratio to avoid limb [0-1]")
    p_hist.add_argument(
        "--apply-space",
        choices=["ycrcb", "rgb"],
        default="ycrcb",
        help="Apply LUT on Y (YCrCb) or on RGB channels",
    )
    p_hist.set_defaults(func=cmd_histmatch)

    p_process = sub.add_parser("process", help="Run detect->crop->align pipeline")
    p_process.add_argument("--input", required=True, help="Input directory of images")
    p_process.add_argument("--output", required=True, help="Output root directory")
    p_process.add_argument("--size", type=int, default=512, help="Square crop size")
    p_process.add_argument("--width", type=int, help="Crop width")
    p_process.add_argument("--height", type=int, help="Crop height")
    p_process.add_argument("--transforms", help="Where to write transforms JSONL; default under output")
    p_process.set_defaults(func=cmd_process)

    return p


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
