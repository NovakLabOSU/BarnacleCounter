"""
Test plate_segmenter.py against all 15 raw plate images.

Run from the repo root:
    python scripts/test_plate_segmenter.py

Outputs a results table and saves diagnostic images to data/segmentation_test/
so you can visually inspect each detection.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import cv2

from code.ml.plate_segmenter import draw_segmentation, segment_plate

IMAGES_DIR = ROOT / "images"
OUT_DIR = ROOT / "data" / "segmentation_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Update these once you measure your plates and washer
PLATE_WIDTH_MM = None   # e.g. 110.0
PLATE_HEIGHT_MM = None  # e.g. 110.0
WASHER_DIAMETER_MM = None  # e.g. 25.0
EDGE_MARGIN_MM = 0.0

raw_images = sorted(p for p in IMAGES_DIR.glob("*.jpg") if "_dots" not in p.name)

print(f"\nTesting plate segmenter on {len(raw_images)} images → diagnostic images in {OUT_DIR}\n")
header = f"{'Image':<14} {'Plate':>6} {'Washer':>7} {'Partial':>8} {'Area_px':>12} {'W_radius_px':>12}"
print(header)
print("-" * len(header))

for img_path in raw_images:
    result = segment_plate(
        img_path,
        plate_width_mm=PLATE_WIDTH_MM,
        plate_height_mm=PLATE_HEIGHT_MM,
        washer_diameter_mm=WASHER_DIAMETER_MM,
        edge_margin_mm=EDGE_MARGIN_MM,
    )

    plate_flag = "OK" if result.plate_detected else "FAIL"
    washer_flag = "OK" if result.washer_detected else "MISS"
    partial_flag = "YES" if result.partial_plate else "-"
    area_str = f"{result.plate_area_px:,.0f}" if result.plate_detected else "n/a"
    radius_str = f"{result.washer.radius_px:.1f}" if result.washer else "n/a"

    print(f"{img_path.stem:<14} {plate_flag:>6} {washer_flag:>7} {partial_flag:>8} {area_str:>12} {radius_str:>12}")

    # Save diagnostic image
    img_bgr = cv2.imread(str(img_path))
    vis = draw_segmentation(img_bgr, result, scale=0.25)
    out_path = OUT_DIR / f"{img_path.stem}_seg.jpg"
    cv2.imwrite(str(out_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])

print("-" * len(header))
print(f"\nDiagnostic images written to {OUT_DIR}\n")
