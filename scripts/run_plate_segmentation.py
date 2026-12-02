"""
Run plate segmentation on all images in the database that have no PlateGeometry
record yet, and write the results to the database.

Usage:
    python scripts/run_plate_segmentation.py [--images-dir PATH]

Plate physical dimensions are read from data/settings.json.  If width_mm /
height_mm / washer_diameter_mm are null in settings the script still runs and
stores pixel-only geometry (mm² fields remain null).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from code.data.database import Image, PlateGeometry, SessionLocal, init_db
from code.ml.plate_segmenter import segment_plate

SETTINGS_PATH = ROOT / "data" / "settings.json"
IMAGES_DIR = ROOT / "images"


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    args = parser.parse_args()

    with open(SETTINGS_PATH) as f:
        settings = json.load(f)

    plate_cfg = settings.get("plate", {})
    plate_w_mm = plate_cfg.get("width_mm")
    plate_h_mm = plate_cfg.get("height_mm")
    washer_d_mm = plate_cfg.get("washer_diameter_mm")
    edge_mm = plate_cfg.get("edge_exclusion_margin_mm", 0.0) or 0.0

    init_db()
    db = SessionLocal()

    images = db.query(Image).all()
    if not images:
        print("No images in database. Run dot_importer first.")
        db.close()
        return

    print(f"\nRunning plate segmentation on {len(images)} images\n")
    hdr = f"{'Image':<14} {'Plate':>6} {'Washer':>7} {'Area_mm2':>10} {'Eff_mm2':>10}  Notes"
    print(hdr)
    print("-" * len(hdr))

    for img_rec in images:
        img_path = args.images_dir / img_rec.filename
        if not img_path.exists():
            print(f"{img_rec.filename:<14}  SKIP — file not found")
            continue

        # Skip if already processed
        existing = db.query(PlateGeometry).filter_by(image_id=img_rec.id).first()
        if existing:
            print(f"{img_rec.filename:<14}  SKIP — already has geometry")
            continue

        try:
            result = segment_plate(
                img_path,
                plate_width_mm=plate_w_mm,
                plate_height_mm=plate_h_mm,
                washer_diameter_mm=washer_d_mm,
                edge_margin_mm=edge_mm,
            )
        except Exception as e:
            print(f"{img_rec.filename:<14}  ERROR: {e}")
            continue

        # Persist
        washer_json = None
        if result.washer:
            washer_json = json.dumps({
                "cx": result.washer.cx_px,
                "cy": result.washer.cy_px,
                "radius": result.washer.radius_px,
            })

        geom = PlateGeometry(
            image_id=img_rec.id,
            plate_area_px=result.plate_area_px,
            washer_area_px=result.washer_area_px,
            edge_margin_area_px=result.edge_margin_area_px,
            effective_area_px=result.effective_area_px,
            px_per_mm=result.px_per_mm,
            plate_width_mm=result.plate_width_mm,
            plate_height_mm=result.plate_height_mm,
            plate_area_mm2=result.plate_area_mm2,
            washer_area_mm2=result.washer_area_mm2,
            edge_margin_area_mm2=result.edge_margin_area_mm2,
            effective_area_mm2=result.effective_area_mm2,
            affine_transform_json=json.dumps(result.affine_transform) if result.affine_transform else None,
            plate_corners_json=json.dumps(result.plate_corners),
            washer_json=washer_json,
        )
        db.add(geom)

        # Update processing_status on the image
        notes = []
        if not result.plate_detected:
            notes.append("plate_detection_failed")
            img_rec.processing_status = "plate_detection_failed"
            img_rec.quality_flag = True
            img_rec.quality_flag_reason = "Plate boundary not detected"
        elif result.partial_plate:
            notes.append("partial_plate")
            img_rec.quality_flag = True
            img_rec.quality_flag_reason = "Partial plate in frame"
        if not result.washer_detected:
            notes.append("washer_missed")

        db.commit()

        area_mm2_str = f"{result.plate_area_mm2:.1f}" if result.plate_area_mm2 else "n/a"
        eff_str = f"{result.effective_area_mm2:.1f}" if result.effective_area_mm2 else "n/a"
        note_str = ", ".join(notes) if notes else "OK"
        print(f"{img_rec.filename:<14} {'OK' if result.plate_detected else 'FAIL':>6} "
              f"{'OK' if result.washer_detected else 'MISS':>7} "
              f"{area_mm2_str:>10} {eff_str:>10}  {note_str}")

    print("-" * len(hdr))
    db.close()
    print("\nDone. Set plate.width_mm / height_mm / washer_diameter_mm in")
    print("data/settings.json and re-run to populate mm² columns.\n")


if __name__ == "__main__":
    main()
