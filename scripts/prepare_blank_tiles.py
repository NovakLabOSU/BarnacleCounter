"""
Tile blank (zero-barnacle) plate images for YOLO negative-example training.

Outputs 1024×1024 tiles at stride 512 for each blank plate, with empty label
files, into data/yolo_tiles_blanks/{images,labels}/train/.

No DB required — blank plates have no annotations.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent

BLANK_PLATES = ["BLANK3A", "BLANK3D", "BLANK5D", "BLANK9C", "BLANK10B", "BLANK10C"]
SRC_IMAGES = ROOT / "images"
OUT_DIR = ROOT / "data" / "yolo_tiles_blanks"

TILE_SIZE = 1024
STRIDE = 512
IMG_W, IMG_H = 5408, 3600


def tile_origins(tile_size: int, stride: int, w: int, h: int) -> list[tuple[int, int]]:
    tiles = []
    ty = 0
    while ty < h:
        tx = 0
        while tx < w:
            tiles.append((tx, ty))
            tx += stride
        ty += stride
    return tiles


def main() -> None:
    for split in ("train",):
        for sub in ("images", "labels"):
            (OUT_DIR / sub / split).mkdir(parents=True, exist_ok=True)

    origins = tile_origins(TILE_SIZE, STRIDE, IMG_W, IMG_H)
    print(f"Tile origins per image: {len(origins)}")
    print(f"Expected tiles total: {len(origins) * len(BLANK_PLATES)}")
    print()

    grand_total = 0
    per_plate: dict[str, int] = {}

    for stem in BLANK_PLATES:
        img_path = SRC_IMAGES / f"{stem}.jpg"
        if not img_path.exists():
            print(f"  SKIP {stem}: image not found at {img_path}")
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"  SKIP {stem}: cv2 could not read image")
            continue

        h, w = img_bgr.shape[:2]
        count = 0

        for tx, ty in origins:
            tile_name = f"{stem}_tx{tx}_ty{ty}"
            out_img = OUT_DIR / "images" / "train" / f"{tile_name}.jpg"
            out_lbl = OUT_DIR / "labels" / "train" / f"{tile_name}.txt"

            # Crop and pad
            x1 = min(tx + TILE_SIZE, w)
            y1 = min(ty + TILE_SIZE, h)
            tile = img_bgr[ty:y1, tx:x1]
            if tile.shape[0] < TILE_SIZE or tile.shape[1] < TILE_SIZE:
                pad = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
                pad[: tile.shape[0], : tile.shape[1]] = tile
                tile = pad

            cv2.imwrite(str(out_img), tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
            out_lbl.write_text("")  # empty — no barnacles
            count += 1

        per_plate[stem] = count
        grand_total += count
        print(f"  {stem:<12} {count:>4} tiles")

    print()
    print(f"Total tiles: {grand_total}")
    print()

    # Verify empty labels
    label_dir = OUT_DIR / "labels" / "train"
    non_empty = [p for p in label_dir.glob("*.txt") if p.stat().st_size > 0]
    print(f"Label files with content (should be 0): {len(non_empty)}")
    if non_empty:
        for p in non_empty[:5]:
            print(f"  Non-empty: {p.name}")


if __name__ == "__main__":
    main()
