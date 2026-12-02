"""
Quick test of the tiled mask generator on a small subset of annotated dots.

Usage:
    python scripts/test_mask_generator.py [--image STEM] [--limit N]

Saves a diagnostic image showing which dots yielded masks and which were skipped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from code.data.database import Annotation, Image, SessionLocal
from code.ml.mask_generator import build_predictor, generate_masks_for_image, draw_mask_results

SETTINGS_PATH = ROOT / "data" / "settings.json"
IMAGES_DIR = ROOT / "images"
WEIGHTS = ROOT / "models" / "sam2" / "sam2.1_hiera_large.pt"
OUT_DIR = ROOT / "data" / "mask_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def hex_to_bgr(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="1B14N")
    parser.add_argument("--limit", type=int, default=50,
                        help="Max dots to test (default 50)")
    parser.add_argument("--min-area", type=float, default=150.0)
    parser.add_argument("--max-area", type=float, default=30000.0)
    args = parser.parse_args()

    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    species_list = settings["species"]
    active_sp = [s for s in species_list if s.get("active") and not s.get("is_undifferentiated")]
    class_map = {sp["id"]: i for i, sp in enumerate(active_sp)}
    species_colors = {sp["id"]: hex_to_bgr(sp["display_color_hex"]) for sp in active_sp}

    db = SessionLocal()
    img_rec = db.query(Image).filter(Image.filename == f"{args.image}.jpg").first()
    if img_rec is None:
        print(f"ERROR: {args.image}.jpg not in database")
        db.close()
        sys.exit(1)

    anns = db.query(Annotation).filter_by(image_id=img_rec.id).limit(args.limit).all()
    db.close()

    dots = [
        {"species_id": a.species_id, "x_px": a.x_px, "y_px": a.y_px}
        for a in anns if a.x_px is not None and a.y_px is not None
        and a.species_id in class_map
    ]
    print(f"\nTesting on {args.image}:  {len(dots)} dots (limit={args.limit})")
    print(f"Area range: [{args.min_area:.0f}, {args.max_area:.0f}] px²\n")

    img_path = IMAGES_DIR / f"{args.image}.jpg"
    img_bgr = cv2.imread(str(img_path))
    img_h, img_w = img_bgr.shape[:2]
    print(f"Image: {img_w}×{img_h} px")

    t0 = time.time()
    print("Loading SAM2 predictor...")
    predictor = build_predictor(WEIGHTS, device="auto")
    print(f"SAM2 loaded in {time.time()-t0:.1f}s\n")

    t1 = time.time()
    masks = generate_masks_for_image(
        img_bgr=img_bgr,
        dot_points=dots,
        predictor=predictor,
        min_area_px=args.min_area,
        max_area_px=args.max_area,
        circularity_thresh=0.4,
        tile_size=1024,
        tile_stride=512,
        report_every=10,
    )
    elapsed = time.time() - t1

    kept_pct = len(masks) / len(dots) * 100 if dots else 0
    print(f"\nResult: {len(masks)}/{len(dots)} dots yielded masks ({kept_pct:.1f}%) in {elapsed:.1f}s")

    if masks:
        areas = [m["area_px2"] for m in masks]
        circs = [m["circularity"] for m in masks]
        print(f"  area:  min={min(areas):.0f}  median={sorted(areas)[len(areas)//2]:.0f}  max={max(areas):.0f} px²")
        print(f"  circ:  min={min(circs):.2f}  median={sorted(circs)[len(circs)//2]:.2f}  max={max(circs):.2f}")
        equiv_diameters = [2 * (a / 3.14159) ** 0.5 for a in areas]
        print(f"  equiv diam: {min(equiv_diameters):.1f}–{max(equiv_diameters):.1f} px")

    # Diagnostic: show kept dots (green outline) and skipped dots (red cross)
    kept_set = {(round(m["x_px"]), round(m["y_px"])) for m in masks}
    vis = img_bgr.copy()

    # Draw masks
    overlay = vis.copy()
    for m in masks:
        color = species_colors.get(m["species_id"], (128, 128, 128))
        pts = np.array(m["contour"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [pts], color)
    vis = cv2.addWeighted(overlay, 0.4, vis, 0.6, 0)

    # Mark dots
    for dot in dots:
        cx, cy = int(dot["x_px"]), int(dot["y_px"])
        if (cx, cy) in kept_set:
            cv2.circle(vis, (cx, cy), 15, (0, 255, 0), 3)
        else:
            cv2.line(vis, (cx-15, cy-15), (cx+15, cy+15), (0, 0, 255), 3)
            cv2.line(vis, (cx+15, cy-15), (cx-15, cy+15), (0, 0, 255), 3)

    scale = 0.25
    out = cv2.resize(vis, (int(img_w * scale), int(img_h * scale)))
    out_path = OUT_DIR / f"{args.image}_mask_test.jpg"
    cv2.imwrite(str(out_path), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\nDiagnostic image: {out_path}")
    print("Green circle = mask kept;  Red X = no valid mask found\n")


if __name__ == "__main__":
    main()
