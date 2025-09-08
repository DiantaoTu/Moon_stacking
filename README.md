MoonStack (MVP)
================

Simple Python script to detect the moon (circle fit from partial limb), crop around center, and align frames using feature matching. Supports PNG/JPG. No build required.

Quick Start (run from repo root)
-----------------------------

- Detect lunar circle per image and save CSV (optionally, overlays):

    python main.py detect --input ./images --circles-csv ./out/circles.csv --output ./out/detect_preview --preview

- Crop images around detected center (uses CSV; otherwise detects on the fly):

    python main.py crop --input ./images --output ./out/cropped --circles-csv ./out/circles.csv --size 640

  or specify non-square:

    python main.py crop --input ./images --output ./out/cropped --width 800 --height 600

- Align cropped images to the first frame and write transforms:

    python main.py align --input ./out/cropped --output ./out/aligned --transforms ./out/transforms.jsonl

- Full pipeline:

    python main.py process --input ./images --output ./out --size 640 --transforms ./out/transforms.jsonl

Notes
-----

- Circle detection uses Canny edges + RANSAC circle fit (robust to partial arcs). It returns a confidence (`inlier_ratio`) to help spot weak detections.
- Alignment uses ORB features with a similarity model (rotation + uniform scale + translation). If too few matches, the image is copied without transform.
- All outputs are written as color images; cropping pads with black if needed.

Next
----

- Add mask limited to near the lunar limb to improve matching in totality.
- Add reference selection by sharpness.
- Parameterize detection thresholds per dataset.
