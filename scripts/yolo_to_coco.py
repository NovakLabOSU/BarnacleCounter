"""Convert YOLO segmentation labels to COCO JSON format for Mask R-CNN training.

Uses the existing train/val split from data/yolo_tiles/ so that Mask R-CNN is
evaluated on exactly the same validation plates as YOLO (split by plate).

Usage:
    # Defaults cover the full dataset:
    python scripts/yolo_to_coco.py

    # Custom paths:
    python scripts/yolo_to_coco.py \
        --train-images-dir data/yolo_tiles/images/train \
        --train-labels-dir data/yolo_tiles/labels/train \
        --val-images-dir   data/yolo_tiles/images/val \
        --val-labels-dir   data/yolo_tiles/labels/val \
        --output-dir       data/maskrcnn_coco
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
TILE_W = 1024
TILE_H = 1024

CATEGORIES = [
    {"id": 1, "name": "white_barnacle", "supercategory": "barnacle"},
    {"id": 2, "name": "dark_barnacle",  "supercategory": "barnacle"},
]
# YOLO class_id → COCO category_id (1-indexed)
YOLO_TO_COCO_CLASS = {0: 1, 1: 2}


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def shoelace_area(pts: np.ndarray) -> float:
    """Polygon area via shoelace formula. pts shape: (N, 2)."""
    x, y = pts[:, 0], pts[:, 1]
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0


def polygon_bbox(pts: np.ndarray):
    """Return COCO bbox [x, y, w, h] from polygon points array (N,2)."""
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    return [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)]


def parse_label_file(label_path: Path, tile_w: int = TILE_W, tile_h: int = TILE_H):
    """
    Parse a YOLO segmentation label file.

    Returns list of dicts:
        {class_id: int, pts: np.ndarray shape (N,2) in pixel coords}
    Skips degenerate lines (< 3 points = < 6 coordinate values after class_id).
    """
    instances = []
    if not label_path.exists():
        return instances
    text = label_path.read_text().strip()
    if not text:
        return instances
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7:  # class_id + 3 xy pairs minimum
            continue
        class_id = int(parts[0])
        coords = list(map(float, parts[1:]))
        if len(coords) % 2 != 0 or len(coords) < 6:
            continue
        xs = np.array(coords[0::2]) * tile_w
        ys = np.array(coords[1::2]) * tile_h
        pts = np.stack([xs, ys], axis=1)
        instances.append({"class_id": class_id, "pts": pts})
    return instances


# ---------------------------------------------------------------------------
# COCO builder
# ---------------------------------------------------------------------------

def build_coco(
    image_paths: list,
    labels_dir: Path,
    tile_w: int = TILE_W,
    tile_h: int = TILE_H,
) -> tuple:
    """
    Build a COCO dict from a list of tile image paths.
    Label file for each image is looked up by stem in labels_dir.
    Stores absolute image paths in file_name so images_dir is not needed
    at training/eval time.
    """
    coco = {
        "info": {"description": "BarnacleCounter", "version": "1.0"},
        "licenses": [],
        "categories": CATEGORIES,
        "images": [],
        "annotations": [],
    }

    ann_id = 1
    class_counts = {1: 0, 2: 0}

    for img_id, img_path in enumerate(sorted(image_paths), start=1):
        coco["images"].append({
            "id": img_id,
            "file_name": str(img_path.resolve()),
            "width": tile_w,
            "height": tile_h,
        })

        label_path = labels_dir / (img_path.stem + ".txt")
        instances = parse_label_file(label_path, tile_w, tile_h)

        for inst in instances:
            coco_cat = YOLO_TO_COCO_CLASS.get(inst["class_id"])
            if coco_cat is None:
                continue  # unknown class
            pts = inst["pts"]
            area = shoelace_area(pts)
            if area < 4.0:  # skip tiny degenerate polygons
                continue
            bbox = polygon_bbox(pts)
            # Drop degenerate boxes (zero width or height)
            if bbox[2] <= 0 or bbox[3] <= 0:
                continue
            seg_flat = pts.flatten().tolist()
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": coco_cat,
                "segmentation": [seg_flat],
                "bbox": bbox,
                "area": float(area),
                "iscrowd": 0,
            })
            class_counts[coco_cat] += 1
            ann_id += 1

    return coco, class_counts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert YOLO seg labels to COCO JSON for Mask R-CNN. "
                    "Uses the existing train/val directory split."
    )
    parser.add_argument(
        "--train-images-dir",
        type=Path,
        default=ROOT / "data" / "yolo_tiles" / "images" / "train",
        help="Directory of training tile images",
    )
    parser.add_argument(
        "--train-labels-dir",
        type=Path,
        default=ROOT / "data" / "yolo_tiles" / "labels" / "train",
        help="Directory of training YOLO label files",
    )
    parser.add_argument(
        "--val-images-dir",
        type=Path,
        default=ROOT / "data" / "yolo_tiles" / "images" / "val",
        help="Directory of validation tile images",
    )
    parser.add_argument(
        "--val-labels-dir",
        type=Path,
        default=ROOT / "data" / "yolo_tiles" / "labels" / "val",
        help="Directory of validation YOLO label files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "maskrcnn_coco",
        help="Output directory for train.json and val.json",
    )
    args = parser.parse_args()

    # Validate inputs
    for name, path in [
        ("--train-images-dir", args.train_images_dir),
        ("--train-labels-dir", args.train_labels_dir),
        ("--val-images-dir",   args.val_images_dir),
        ("--val-labels-dir",   args.val_labels_dir),
    ]:
        if not path.exists():
            print(f"ERROR: {name} not found: {path}", file=sys.stderr)
            sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Collect tile images for each split
    train_images = sorted(args.train_images_dir.glob("*.jpg"))
    val_images   = sorted(args.val_images_dir.glob("*.jpg"))

    if not train_images:
        print(f"ERROR: no .jpg files in {args.train_images_dir}", file=sys.stderr)
        sys.exit(1)
    if not val_images:
        print(f"ERROR: no .jpg files in {args.val_images_dir}", file=sys.stderr)
        sys.exit(1)

    # Derive plate names for reporting
    def plate_id(stem: str) -> str:
        m = re.match(r"^(.+?)_tx\d+_ty\d+$", stem)
        return m.group(1) if m else stem

    train_plates = sorted({plate_id(p.stem) for p in train_images})
    val_plates   = sorted({plate_id(p.stem) for p in val_images})

    print(f"Train: {len(train_images)} tiles across {len(train_plates)} plates: {train_plates}")
    print(f"Val  : {len(val_images)} tiles across {len(val_plates)} plates: {val_plates}")

    # Build COCO dicts using each split's own label directory
    train_coco, train_counts = build_coco(train_images, args.train_labels_dir)
    val_coco,   val_counts   = build_coco(val_images,   args.val_labels_dir)

    # Write JSON
    train_json = args.output_dir / "train.json"
    val_json   = args.output_dir / "val.json"
    train_json.write_text(json.dumps(train_coco, indent=2))
    val_json.write_text(json.dumps(val_coco, indent=2))

    total_train_ann = len(train_coco["annotations"])
    total_val_ann   = len(val_coco["annotations"])

    print(f"\nTrain annotations: {total_train_ann}  "
          f"(white={train_counts[1]}, dark={train_counts[2]})")
    print(f"Val   annotations: {total_val_ann}  "
          f"(white={val_counts[1]}, dark={val_counts[2]})")
    print(f"\nWrote:\n  {train_json}\n  {val_json}")


if __name__ == "__main__":
    main()
