"""
Generate SAM2-prompted segmentation masks from dot annotations and write
YOLO-seg training data for all annotated images.

Output layout:
  data/yolo_dataset/
    images/
      1B08N.jpg  (symlink or copy)
    labels/
      1B08N.txt  (YOLO-seg format)
    dataset.yaml

Usage:
    python scripts/generate_training_masks.py [--images-dir PATH] [--limit N]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from code.data.database import Annotation, Image, PlateGeometry, SessionLocal
from code.ml.mask_generator import (
    build_predictor, draw_mask_results, generate_masks_for_image, write_yolo_label,
)

SETTINGS_PATH = ROOT / "data" / "settings.json"
IMAGES_DIR = ROOT / "images"
WEIGHTS = ROOT / "models" / "sam2" / "sam2.1_hiera_large.pt"
YOLO_DIR = ROOT / "data" / "yolo_dataset"


def hex_to_bgr(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process this many images (for testing)")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Number of SAM2 point predictions per batch")
    parser.add_argument("--diag", action="store_true",
                        help="Save diagnostic overlay images")
    args = parser.parse_args()

    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    species_list = settings["species"]

    # Build class map: active non-undiff species → 0-based index
    active_sp = [s for s in species_list if s.get("active") and not s.get("is_undifferentiated")]
    class_map = {sp["id"]: i for i, sp in enumerate(active_sp)}
    species_colors = {sp["id"]: hex_to_bgr(sp["display_color_hex"]) for sp in active_sp}

    # Plate config for area filter
    # px/mm varies by plate size (not yet calibrated at training-data-generation time).
    # Observed SAM2 mask_0 areas: 300–1100 px² for barnacles on 5408-wide images
    # (plate ~200mm wide → px/mm ≈ 20–25; standard 40 px/mm fallback is too high).
    # Use fixed pixel limits so the threshold is independent of uncalibrated px/mm.
    det_cfg = settings.get("detection", {})
    min_area_px = det_cfg.get("min_barnacle_area_px", 150.0)
    max_area_px = det_cfg.get("max_barnacle_area_px", 30000.0)

    # Create YOLO dataset dirs
    (YOLO_DIR / "images").mkdir(parents=True, exist_ok=True)
    (YOLO_DIR / "labels").mkdir(parents=True, exist_ok=True)
    if args.diag:
        (YOLO_DIR / "diagnostics").mkdir(exist_ok=True)

    # Fetch images with annotations from DB
    db = SessionLocal()
    images = db.query(Image).filter(
        Image.review_status == "annotated"
    ).all()
    if args.limit:
        images = images[:args.limit]

    print(f"\nBuilding SAM2 predictor...")
    t0 = time.time()
    predictor = build_predictor(WEIGHTS, device="auto")
    print(f"SAM2 loaded in {time.time()-t0:.1f}s\n")

    print(f"Generating masks for {len(images)} annotated images...\n")
    hdr = f"{'Image':<14} {'Dots':>7} {'Masks':>7} {'Kept%':>6} {'Time':>7}"
    print(hdr)
    print("-" * len(hdr))

    for img_rec in images:
        img_path = args.images_dir / img_rec.filename
        if not img_path.exists():
            print(f"{img_rec.filename:<14}  SKIP — file not found")
            continue

        # Load annotations (dot positions)
        anns = db.query(Annotation).filter_by(image_id=img_rec.id).all()
        dots = [
            {"species_id": a.species_id, "x_px": a.x_px, "y_px": a.y_px}
            for a in anns if a.x_px is not None and a.y_px is not None
            and a.species_id in class_map
        ]
        if not dots:
            print(f"{img_rec.filename:<14}     n/a — no annotated dots")
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"{img_rec.filename:<14}  ERROR reading image")
            continue
        img_h, img_w = img_bgr.shape[:2]

        t1 = time.time()
        masks = generate_masks_for_image(
            img_bgr=img_bgr,
            dot_points=dots,
            predictor=predictor,
            min_area_px=min_area_px,
            max_area_px=max_area_px,
            circularity_thresh=0.4,
            batch_size=args.batch_size,
        )
        elapsed = time.time() - t1

        kept_pct = len(masks) / len(dots) * 100 if dots else 0

        # Write YOLO label
        label_path = YOLO_DIR / "labels" / (Path(img_rec.filename).stem + ".txt")
        write_yolo_label(label_path, masks, img_w, img_h, class_map)

        # Symlink image into dataset (avoid duplicating large files)
        img_link = YOLO_DIR / "images" / img_rec.filename
        if not img_link.exists():
            os.symlink(img_path.resolve(), img_link)

        if args.diag:
            diag = draw_mask_results(img_bgr, masks, species_colors, scale=0.25)
            cv2.imwrite(str(YOLO_DIR / "diagnostics" / f"{Path(img_rec.filename).stem}_masks.jpg"),
                        diag, [cv2.IMWRITE_JPEG_QUALITY, 85])

        print(f"{img_rec.filename:<14} {len(dots):>7} {len(masks):>7} {kept_pct:>5.1f}% {elapsed:>6.1f}s")

    db.close()

    # Write dataset.yaml
    class_names = [sp["name"] for sp in active_sp]
    yaml_content = f"""# BarnacleCounter YOLOv8-seg training dataset
path: {YOLO_DIR.resolve()}
train: images
val: images   # update with proper split before training

nc: {len(class_names)}
names: {class_names}
"""
    (YOLO_DIR / "dataset.yaml").write_text(yaml_content)

    print("-" * len(hdr))
    print(f"\nDataset written to {YOLO_DIR}")
    print(f"Class map: {class_map}")
    print(f"Next step: run scripts/train_yolov8.py to fine-tune the detector.\n")


if __name__ == "__main__":
    main()
