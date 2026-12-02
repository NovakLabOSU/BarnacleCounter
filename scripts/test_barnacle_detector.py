"""
Test the barnacle detector on one image (1B14N — clean plate, few barnacles).

Run from the repo root:
    python scripts/test_barnacle_detector.py [--image STEM] [--points-per-side N]

Outputs:
  - Console summary table
  - data/detection_test/<stem>_detections.jpg  — annotated diagnostic image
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

from code.data.database import PlateGeometry, Image, SessionLocal
from code.ml.barnacle_detector import build_amg, detect_barnacles, draw_detections

SETTINGS_PATH = ROOT / "data" / "settings.json"
IMAGES_DIR = ROOT / "images"
WEIGHTS = ROOT / "models" / "sam2" / "sam2.1_hiera_large.pt"
OUT_DIR = ROOT / "data" / "detection_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def hex_to_bgr(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="1B14N",
                        help="Image stem to process (default: 1B14N)")
    parser.add_argument("--points-per-side", type=int, default=16,
                        help="SAM2 points_per_side (16=fast test, 32=full accuracy)")
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    args = parser.parse_args()

    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    species_list = settings["species"]

    # Build species display colour map
    display_colors = {
        sp["id"]: hex_to_bgr(sp["display_color_hex"])
        for sp in species_list if sp.get("active")
    }

    # Load geometry from DB
    db = SessionLocal()
    img_rec = db.query(Image).filter(Image.filename == f"{args.image}.jpg").first()
    if img_rec is None:
        print(f"ERROR: image '{args.image}.jpg' not found in database.")
        db.close()
        sys.exit(1)
    geom = db.query(PlateGeometry).filter_by(image_id=img_rec.id).first()
    db.close()

    if geom is None:
        print("ERROR: No PlateGeometry for this image. Run run_plate_segmentation.py first.")
        sys.exit(1)

    plate_corners = np.array(json.loads(geom.plate_corners_json), dtype=np.float64)
    washer_data = json.loads(geom.washer_json) if geom.washer_json else None
    wx = washer_data["cx"] if washer_data else None
    wy = washer_data["cy"] if washer_data else None
    wr = washer_data["radius"] if washer_data else None
    affine = json.loads(geom.affine_transform_json) if geom.affine_transform_json else None

    img_path = IMAGES_DIR / f"{args.image}.jpg"
    print(f"\n=== Barnacle Detection Test: {args.image} ===")
    print(f"  SAM2 weights : {WEIGHTS.name}")
    print(f"  points/side  : {args.points_per_side}")
    print(f"  tile_size    : {args.tile_size}  stride: {args.stride}")
    print(f"  px_per_mm    : {geom.px_per_mm or 'not calibrated'}\n")

    # Load SAM2
    t0 = time.time()
    print("Loading SAM2...")
    amg = build_amg(WEIGHTS, device="auto", points_per_side=args.points_per_side)
    print(f"SAM2 loaded in {time.time()-t0:.1f}s\n")

    # Run detection
    t1 = time.time()
    print(f"Processing {img_path.name}...")
    detections = detect_barnacles(
        img_path=img_path,
        plate_corners=plate_corners,
        washer_cx_px=wx,
        washer_cy_px=wy,
        washer_radius_px=wr,
        px_per_mm=geom.px_per_mm,
        affine_transform=affine,
        species_list=species_list,
        settings=settings,
        amg=amg,
        tile_size=args.tile_size,
        stride=args.stride,
    )
    elapsed = time.time() - t1

    print(f"\nDetected {len(detections)} barnacles in {elapsed:.1f}s\n")

    # Summary table
    uncertain_count = sum(1 for d in detections if d.species_uncertain)
    confirmed_count = len(detections) - uncertain_count
    print(f"{'Rank':<5} {'Confidence':>10} {'Area_px2':>10} {'Area_mm2':>9} {'Circ':>6} {'Species':>18} {'Uncertain':>9}")
    print("-" * 75)
    for i, d in enumerate(detections[:30]):  # show top 30
        sp_name = "uncertain"
        if not d.species_uncertain and d.species_id is not None:
            sp = next((s for s in species_list if s["id"] == d.species_id), None)
            sp_name = sp["name"] if sp else str(d.species_id)
        area_mm2_str = f"{d.area_mm2:.2f}" if d.area_mm2 is not None else "n/a"
        print(f"{i+1:<5} {d.confidence:>10.3f} {d.area_px2:>10.0f} {area_mm2_str:>9} "
              f"{d.circularity:>6.2f} {sp_name:>18} {'YES' if d.species_uncertain else '-':>9}")
    if len(detections) > 30:
        print(f"  ... and {len(detections)-30} more")
    print("-" * 75)
    print(f"Total: {len(detections)}  |  Confirmed species: {confirmed_count}  |  Uncertain: {uncertain_count}\n")

    # Save annotated image
    img_bgr = cv2.imread(str(img_path))
    vis = draw_detections(img_bgr, detections, display_colors, scale=0.25)
    out_path = OUT_DIR / f"{args.image}_detections.jpg"
    cv2.imwrite(str(out_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"Annotated image saved to: {out_path}\n")


if __name__ == "__main__":
    main()
