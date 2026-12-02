"""
Slice full-resolution barnacle images into 1024×1024 training tiles (v2).

V2 improvements over prepare_yolo_tiles.py:
  - Fixed val plates: 1B010N, 1B08N, 1B17N (not random split).
  - Polygon included in every tile where >=25% of its area is inside the tile.
  - Proper polygon clipping via Shapely (not coordinate clamping).
  - Every tile overlapping the image is written, even if it has no labels
    (empty label files act as background examples).
  - Parallel dots file per tile: data/yolo_tiles_v2/dots/{split}/{tile}.txt
    with one line per dot: class x_px_local y_px_local.

Outputs:
  data/yolo_tiles_v2/
    images/{train,val}/
    labels/{train,val}/
    dots/{train,val}/
    dataset.yaml

Usage:
    python scripts/prepare_yolo_tiles_v2.py [--tile-size 1024] [--stride 512]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from code.data.database import Annotation, Image, SessionLocal

# Source data: v2 label files
SRC_IMAGES = ROOT / "data" / "yolo_dataset_v2" / "images"
SRC_LABELS = ROOT / "data" / "yolo_dataset_v2" / "labels"
OUT_DIR = ROOT / "data" / "yolo_tiles_v2"

IMG_W, IMG_H = 5408, 3600  # native resolution

# Fixed validation plates (must match existing dataset)
VAL_PLATES = {"1B010N", "1B08N", "1B17N"}

# Plates excluded (no species labels)
EXCLUDED_PLATES = {"1B110N"}

# Minimum fraction of polygon area that must be inside a tile
MIN_AREA_FRACTION = 0.25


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
    """Return list of {cls, pts_px: np.array(N,2)} from YOLO-seg label file."""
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


def _write_tile_v2(
    img_bgr: np.ndarray,
    polys: list[dict],
    tx: int, ty: int, tile_size: int,
    out_img: Path, out_lbl: Path,
    min_area_fraction: float = MIN_AREA_FRACTION,
) -> int:
    """
    Extract one tile, write image + label (even if empty).
    Returns number of polygon instances written.
    Uses Shapely for proper polygon clipping.
    """
    from shapely.geometry import Polygon as SPoly, box as sbox
    from shapely.validation import make_valid

    # Crop and pad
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
            # Extract exterior coords from intersection
            if isect.geom_type == "Polygon":
                coords = np.array(isect.exterior.coords[:-1], dtype=np.float32)
            elif isect.geom_type in ("MultiPolygon", "GeometryCollection"):
                # Take the largest polygon
                polys_parts = [g for g in isect.geoms
                               if g.geom_type == "Polygon" and not g.is_empty]
                if not polys_parts:
                    continue
                largest = max(polys_parts, key=lambda g: g.area)
                coords = np.array(largest.exterior.coords[:-1], dtype=np.float32)
            else:
                continue
            if len(coords) < 3:
                continue
            # To tile-local normalized coordinates (clip for float precision)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--force", action="store_true",
                        help="Re-generate even if output directory exists")
    args = parser.parse_args()

    if OUT_DIR.exists() and not args.force:
        print(f"Tiles v2 directory already exists: {OUT_DIR}")
        print("Use --force to regenerate. Exiting.")
        return

    if OUT_DIR.exists():
        import shutil
        shutil.rmtree(OUT_DIR)

    for split in ("train", "val"):
        for sub in ("images", "labels", "dots"):
            (OUT_DIR / sub / split).mkdir(parents=True)

    # Get all label files in v2 dataset
    image_stems = sorted(
        p.stem for p in SRC_LABELS.glob("*.txt")
        if (SRC_IMAGES / (p.stem + ".jpg")).exists()
        and p.stem not in EXCLUDED_PLATES
    )

    if not image_stems:
        print("No v2 label files found. Run generate_training_masks_v2.py first.")
        return

    # Fixed val/train split
    val_stems = {s for s in image_stems if s in VAL_PLATES}
    train_stems = {s for s in image_stems if s not in VAL_PLATES}
    print(f"Images: {len(image_stems)} total  |  train={len(train_stems)}  val={len(val_stems)}")
    print(f"  Val: {sorted(val_stems)}")
    print(f"  Train: {sorted(train_stems)}")
    print()

    # Load dot positions from DB for the dots file
    db = SessionLocal()
    with open(ROOT / "data" / "settings.json") as f:
        import json
        settings = json.load(f)
    active_sp = [s for s in settings["species"]
                 if s.get("active") and not s.get("is_undifferentiated")]
    class_map = {sp["id"]: i for i, sp in enumerate(active_sp)}

    # Build stem -> [(class, x_px, y_px), ...] from DB
    db_images = db.query(Image).filter(Image.review_status == "annotated").all()
    stem_to_dots: dict[str, list[tuple[int, float, float]]] = {}
    for img_rec in db_images:
        stem = Path(img_rec.filename).stem
        if stem not in image_stems:
            continue
        anns = db.query(Annotation).filter_by(image_id=img_rec.id).all()
        dots = [
            (class_map[a.species_id], float(a.x_px), float(a.y_px))
            for a in anns
            if a.x_px is not None and a.y_px is not None
            and a.species_id in class_map
        ]
        stem_to_dots[stem] = dots
    db.close()

    tile_origins = _tile_origins(args.tile_size, args.stride, IMG_W, IMG_H)
    n_tiles_per_image = len(tile_origins)

    hdr = (f"{'Image':<14} {'Split':>5} {'TilesTotal':>11} "
           f"{'TilesNoLabel':>13} {'Labels':>8}")
    print(hdr)
    print("-" * len(hdr))

    grand_total_tiles = 0
    grand_empty_tiles = 0
    grand_labels = 0
    split_counts = {"train": {"tiles": 0, "empty": 0, "labels": 0},
                    "val": {"tiles": 0, "empty": 0, "labels": 0}}

    for stem in image_stems:
        split = "val" if stem in val_stems else "train"
        img_path = SRC_IMAGES / (stem + ".jpg")
        lbl_path = SRC_LABELS / (stem + ".txt")

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"{stem:<14} SKIP — cannot read image")
            continue

        h, w = img_bgr.shape[:2]
        polys = _parse_labels(lbl_path, w, h)
        dots_for_image = stem_to_dots.get(stem, [])

        tiles_written = 0
        empty_tiles = 0
        total_labels = 0

        for tx, ty in tile_origins:
            out_img = OUT_DIR / "images" / split / f"{stem}_tx{tx}_ty{ty}.jpg"
            out_lbl = OUT_DIR / "labels" / split / f"{stem}_tx{tx}_ty{ty}.txt"
            out_dot = OUT_DIR / "dots" / split / f"{stem}_tx{tx}_ty{ty}.txt"

            n_inst = _write_tile_v2(img_bgr, polys, tx, ty, args.tile_size,
                                     out_img, out_lbl)
            tiles_written += 1
            total_labels += n_inst
            if n_inst == 0:
                empty_tiles += 1

            # Write dots file: dots whose center is inside this tile
            dot_lines = []
            for cls, dx, dy in dots_for_image:
                if tx <= dx < tx + args.tile_size and ty <= dy < ty + args.tile_size:
                    local_x = dx - tx
                    local_y = dy - ty
                    dot_lines.append(f"{cls} {local_x:.2f} {local_y:.2f}")
            out_dot.write_text("\n".join(dot_lines))

        split_counts[split]["tiles"] += tiles_written
        split_counts[split]["empty"] += empty_tiles
        split_counts[split]["labels"] += total_labels
        grand_total_tiles += tiles_written
        grand_empty_tiles += empty_tiles
        grand_labels += total_labels

        print(f"{stem:<14} {split:>5} {tiles_written:>11} "
              f"{empty_tiles:>13} {total_labels:>8}")

    print("-" * len(hdr))
    print(f"{'TOTAL':<14} {'':>5} {grand_total_tiles:>11} "
          f"{grand_empty_tiles:>13} {grand_labels:>8}")
    print(f"\n  Train: {split_counts['train']['tiles']} tiles, "
          f"{split_counts['train']['empty']} empty, "
          f"{split_counts['train']['labels']} labels")
    print(f"  Val:   {split_counts['val']['tiles']} tiles, "
          f"{split_counts['val']['empty']} empty, "
          f"{split_counts['val']['labels']} labels")

    # Write dataset.yaml
    yaml_content = f"""# BarnacleCounter YOLOv8-seg tiled training dataset v2
path: {OUT_DIR.resolve()}
train: images/train
val: images/val

nc: 2
names: ['White barnacle', 'Dark barnacle']
"""
    (OUT_DIR / "dataset.yaml").write_text(yaml_content)
    print(f"\nDataset YAML written to {OUT_DIR}/dataset.yaml")


if __name__ == "__main__":
    main()
