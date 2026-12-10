"""
End-to-end pipeline for 8 new barnacle plates:
  1. SAM2 mask generation  → data/yolo_dataset_v2/  (labels + sidecars + image symlinks)
  2. YOLO tile generation  → data/yolo_tiles_new_plates/  (images/train, labels/train, dots/train)

Key difference from the original v2 pipeline:
  - Single-class output: both species (id=1 and id=2) map to YOLO class 0 (Barnacle).
  - Only the 8 new plates are processed; existing plates are untouched.
  - Tiles go to data/yolo_tiles_new_plates/ (not data/yolo_tiles_v2/).

Usage:
    .venv/bin/python scripts/run_new_plates_pipeline.py
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from code.data.database import Annotation, Image, SessionLocal
from code.ml.mask_generator import (
    build_predictor,
    generate_masks_v2_for_image,
    write_yolo_label,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
IMAGES_DIR = ROOT / "images"
WEIGHTS = ROOT / "models" / "sam2" / "sam2.1_hiera_large.pt"
YOLO_DIR_V2 = ROOT / "data" / "yolo_dataset_v2"       # masks land here
OUT_TILES = ROOT / "data" / "yolo_tiles_new_plates"   # tiles land here

# ---------------------------------------------------------------------------
# Plates to process
# ---------------------------------------------------------------------------
NEW_PLATE_FILENAMES = [
    "1Y01N.jpg",
    "2B01G.jpg",
    "2B01R.jpg",
    "2B02G.jpg",
    "2B02R.jpg",
    "2B03G.jpg",
    "2B03R.jpg",
    "2B04G.jpg",
]

# Single-class mapping: both active species → class 0
SINGLE_CLASS_MAP = {1: 0, 2: 0}

# SAM2 area bounds (pixel² defaults, same as generate_training_masks_v2.py)
MIN_AREA_PX = 150.0
MAX_AREA_PX = 30000.0

# Tiling parameters
TILE_SIZE = 1024
STRIDE = 512
MIN_AREA_FRACTION = 0.25   # min fraction of polygon inside tile to include it


# ===========================================================================
# STEP 1 — SAM2 mask generation
# ===========================================================================

def generate_masks_for_plates(images_dir: Path, predictor, db) -> dict[str, int]:
    """Run SAM2 mask generation for the 8 new plates.
    Returns {filename: n_masks} for reporting.
    """
    # Ensure output dirs exist
    for sub in ("images", "labels", "sidecars"):
        (YOLO_DIR_V2 / sub).mkdir(parents=True, exist_ok=True)

    # Fetch only the new plates from DB
    plate_set = set(NEW_PLATE_FILENAMES)
    all_imgs = db.query(Image).filter(Image.review_status == "annotated").all()
    target_imgs = [img for img in all_imgs if img.filename in plate_set]

    missing = plate_set - {img.filename for img in target_imgs}
    if missing:
        print(f"WARNING: {len(missing)} plates not found in DB with status=annotated: {missing}")

    hdr = f"{'Image':<14} {'Dots':>7} {'SAM2':>7} {'Fall':>6} {'Fall%':>6} {'OK':>4} {'Time':>7}"
    print(hdr)
    print("-" * len(hdr))

    result = {}
    for img_rec in target_imgs:
        img_path = images_dir / img_rec.filename
        if not img_path.exists():
            print(f"{img_rec.filename:<14}  SKIP — image file not found")
            continue

        anns = db.query(Annotation).filter_by(image_id=img_rec.id).all()
        dots = [
            {"id": a.id, "species_id": a.species_id, "x_px": a.x_px, "y_px": a.y_px}
            for a in anns
            if a.x_px is not None and a.y_px is not None
            and a.species_id in SINGLE_CLASS_MAP
        ]
        if not dots:
            print(f"{img_rec.filename:<14}     n/a — no annotated dots")
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"{img_rec.filename:<14}  ERROR reading image")
            continue

        t0 = time.time()
        masks = generate_masks_v2_for_image(
            img_bgr=img_bgr,
            dot_points=dots,
            predictor=predictor,
            min_area_px=MIN_AREA_PX,
            max_area_px=MAX_AREA_PX,
            circularity_thresh=0.4,
            use_neg_prompts=False,
            neg_radius_px=200.0,
            fallback_min_radius_px=5.0,
        )
        elapsed = time.time() - t0

        img_h, img_w = img_bgr.shape[:2]
        stem = Path(img_rec.filename).stem

        # Write YOLO label (single-class: both species → class 0)
        label_path = YOLO_DIR_V2 / "labels" / (stem + ".txt")
        write_yolo_label(label_path, masks, img_w, img_h, SINGLE_CLASS_MAP)

        # Symlink image into yolo_dataset_v2/images/
        img_link = YOLO_DIR_V2 / "images" / img_rec.filename
        if not img_link.exists():
            os.symlink((images_dir / img_rec.filename).resolve(), img_link)

        # Sidecar JSON
        sidecar = [
            {
                "dot_id": m["id"],
                "species_id": m["species_id"],
                "class": SINGLE_CLASS_MAP.get(m["species_id"], -1),
                "source": m["source"],
                "area_px2": round(m["area_px2"], 2),
                "iou": round(m.get("iou", 0.0), 4),
                "x_px": m["x_px"],
                "y_px": m["y_px"],
            }
            for m in masks
        ]
        (YOLO_DIR_V2 / "sidecars" / (stem + ".json")).write_text(
            json.dumps(sidecar, indent=2)
        )

        n_sam2 = sum(1 for m in masks if m["source"] == "sam2")
        n_fall = sum(1 for m in masks if m["source"] == "fallback")
        n_dots = len(dots)
        fall_pct = n_fall / n_dots * 100 if n_dots else 0
        ok = "YES" if len(masks) == n_dots else "NO"
        print(f"{img_rec.filename:<14} {n_dots:>7} {n_sam2:>7} {n_fall:>6} "
              f"{fall_pct:>5.1f}% {ok:>4} {elapsed:>6.1f}s")

        result[img_rec.filename] = len(masks)

    return result


# ===========================================================================
# STEP 2 — YOLO tile generation
# ===========================================================================

def _tile_origins(tile_size: int, stride: int, w: int, h: int) -> list[tuple[int, int]]:
    tiles = []
    ty = 0
    while ty < h:
        tx = 0
        while tx < w:
            tiles.append((tx, ty))
            tx += stride
        ty += stride
    return tiles


def _parse_labels(label_path: Path, img_w: int, img_h: int) -> list[dict]:
    polys = []
    if not label_path.exists():
        return polys
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        coords = list(map(float, parts[1:]))
        pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= img_w
        pts[:, 1] *= img_h
        polys.append({"cls": cls, "pts_px": pts})
    return polys


def _write_tile(
    img_bgr: np.ndarray,
    polys: list[dict],
    tx: int, ty: int, tile_size: int,
    out_img: Path, out_lbl: Path,
    min_area_fraction: float = MIN_AREA_FRACTION,
) -> int:
    """Extract one tile, write image + label (even if empty). Returns n instances."""
    from shapely.geometry import Polygon as SPoly, box as sbox
    from shapely.validation import make_valid

    img_h, img_w = img_bgr.shape[:2]
    x1 = min(tx + tile_size, img_w)
    y1 = min(ty + tile_size, img_h)
    tile = img_bgr[ty:y1, tx:x1]
    if tile.shape[0] < tile_size or tile.shape[1] < tile_size:
        pad = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
        pad[:tile.shape[0], :tile.shape[1]] = tile
        tile = pad

    tile_box = sbox(tx, ty, tx + tile_size, ty + tile_size)

    lines = []
    for poly in polys:
        pts = poly["pts_px"]
        if len(pts) < 3:
            continue
        try:
            sp = SPoly(pts.tolist())
            if not sp.is_valid:
                sp = make_valid(sp)
            if sp.is_empty or sp.area <= 0:
                continue
            isect = sp.intersection(tile_box)
            if isect.is_empty:
                continue
            if isect.area / sp.area < min_area_fraction:
                continue
            if isect.geom_type == "Polygon":
                coords = np.array(isect.exterior.coords[:-1], dtype=np.float32)
            elif isect.geom_type in ("MultiPolygon", "GeometryCollection"):
                parts_list = [g for g in isect.geoms
                              if g.geom_type == "Polygon" and not g.is_empty]
                if not parts_list:
                    continue
                largest = max(parts_list, key=lambda g: g.area)
                coords = np.array(largest.exterior.coords[:-1], dtype=np.float32)
            else:
                continue
            if len(coords) < 3:
                continue
            coords_local = coords.copy()
            coords_local[:, 0] -= tx
            coords_local[:, 1] -= ty
            coords_norm = np.clip(coords_local / tile_size, 0.0, 1.0)
            coords_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in coords_norm)
            lines.append(f"{poly['cls']} {coords_str}")
        except Exception:
            continue

    cv2.imwrite(str(out_img), tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out_lbl.write_text("\n".join(lines))
    return len(lines)


def tile_new_plates(db) -> dict[str, int]:
    """Tile the 8 new plates into data/yolo_tiles_new_plates/train/.
    Returns {stem: n_tiles}.
    """
    # Setup output dirs
    for sub in ("images", "labels", "dots"):
        (OUT_TILES / sub / "train").mkdir(parents=True, exist_ok=True)

    # Build stem → dots mapping from DB (for dots files)
    all_imgs = db.query(Image).filter(Image.review_status == "annotated").all()
    stem_to_dots: dict[str, list[tuple[int, float, float]]] = {}
    plate_set = {Path(fn).stem for fn in NEW_PLATE_FILENAMES}
    for img_rec in all_imgs:
        stem = Path(img_rec.filename).stem
        if stem not in plate_set:
            continue
        anns = db.query(Annotation).filter_by(image_id=img_rec.id).all()
        dots = [
            (SINGLE_CLASS_MAP[a.species_id], float(a.x_px), float(a.y_px))
            for a in anns
            if a.x_px is not None and a.y_px is not None
            and a.species_id in SINGLE_CLASS_MAP
        ]
        stem_to_dots[stem] = dots

    hdr = f"{'Image':<14} {'TilesTotal':>11} {'TilesEmpty':>11} {'Labels':>8}"
    print(hdr)
    print("-" * len(hdr))

    result = {}
    grand_tiles = 0
    grand_empty = 0
    grand_labels = 0

    for filename in NEW_PLATE_FILENAMES:
        stem = Path(filename).stem
        img_path = YOLO_DIR_V2 / "images" / filename
        lbl_path = YOLO_DIR_V2 / "labels" / (stem + ".txt")

        # Fall back to raw images dir if symlink not created yet
        if not img_path.exists():
            img_path = IMAGES_DIR / filename

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"{stem:<14} SKIP — cannot read image")
            continue

        h, w = img_bgr.shape[:2]
        polys = _parse_labels(lbl_path, w, h)
        tile_origins = _tile_origins(TILE_SIZE, STRIDE, w, h)
        dots_for_image = stem_to_dots.get(stem, [])

        tiles_written = 0
        empty_tiles = 0
        total_labels = 0

        for tx, ty in tile_origins:
            out_img = OUT_TILES / "images" / "train" / f"{stem}_tx{tx}_ty{ty}.jpg"
            out_lbl = OUT_TILES / "labels" / "train" / f"{stem}_tx{tx}_ty{ty}.txt"
            out_dot = OUT_TILES / "dots" / "train" / f"{stem}_tx{tx}_ty{ty}.txt"

            n_inst = _write_tile(img_bgr, polys, tx, ty, TILE_SIZE, out_img, out_lbl)
            tiles_written += 1
            total_labels += n_inst
            if n_inst == 0:
                empty_tiles += 1

            # Dots file
            dot_lines = [
                f"{cls} {dx - tx:.2f} {dy - ty:.2f}"
                for cls, dx, dy in dots_for_image
                if tx <= dx < tx + TILE_SIZE and ty <= dy < ty + TILE_SIZE
            ]
            out_dot.write_text("\n".join(dot_lines))

        grand_tiles += tiles_written
        grand_empty += empty_tiles
        grand_labels += total_labels
        result[stem] = tiles_written
        print(f"{stem:<14} {tiles_written:>11} {empty_tiles:>11} {total_labels:>8}")

    print("-" * len(hdr))
    print(f"{'TOTAL':<14} {grand_tiles:>11} {grand_empty:>11} {grand_labels:>8}")
    print(f"\n  Train tiles: {grand_tiles}, empty: {grand_empty}, labels: {grand_labels}")

    # Write dataset.yaml
    yaml_content = f"""# BarnacleCounter YOLOv8-seg new plates tiled dataset
# 8 new plates: single-class (class 0 = Barnacle)
path: {OUT_TILES.resolve()}
train: images/train
val:   ../yolo_tiles_v2/images/val

nc: 1
names: ['Barnacle']
"""
    (OUT_TILES / "dataset.yaml").write_text(yaml_content)

    return result


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 60)
    print("New Plates Pipeline: SAM2 masks + YOLO tiles")
    print(f"Plates: {NEW_PLATE_FILENAMES}")
    print("=" * 60)

    db = SessionLocal()

    # --- Step 1: SAM2 mask generation ---
    print(f"\n[Step 1] Loading SAM2 predictor from {WEIGHTS} ...")
    t0 = time.time()
    predictor = build_predictor(WEIGHTS, device="auto")
    print(f"SAM2 loaded in {time.time() - t0:.1f}s\n")

    print("[Step 1] Generating SAM2 masks ...")
    mask_counts = generate_masks_for_plates(IMAGES_DIR, predictor, db)
    print(f"\nMask generation complete. Processed {len(mask_counts)} plates.\n")

    # Release SAM2 memory before tiling
    del predictor
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    # --- Step 2: YOLO tiling ---
    print("[Step 2] Generating YOLO tiles → data/yolo_tiles_new_plates/ ...")
    tile_counts = tile_new_plates(db)

    db.close()

    # --- Summary ---
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    total_tiles = sum(tile_counts.values())
    print(f"{'Plate':<14} {'Masks':>8} {'Tiles':>8}")
    print("-" * 32)
    for fn in NEW_PLATE_FILENAMES:
        stem = Path(fn).stem
        n_masks = mask_counts.get(fn, 0)
        n_tiles = tile_counts.get(stem, 0)
        print(f"{stem:<14} {n_masks:>8} {n_tiles:>8}")
    print("-" * 32)
    print(f"{'TOTAL':<14} {sum(mask_counts.values()):>8} {total_tiles:>8}")
    print(f"\nAll labels are single-class (class 0 = Barnacle)")
    print(f"Masks written to:  {YOLO_DIR_V2}/labels/")
    print(f"Tiles written to:  {OUT_TILES}/images/train/")
    print(f"Labels written to: {OUT_TILES}/labels/train/")


if __name__ == "__main__":
    main()
