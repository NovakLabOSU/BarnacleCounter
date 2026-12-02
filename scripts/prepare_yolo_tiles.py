"""
Slice full-resolution barnacle images into 1024×1024 training tiles.

Why: At 5408px wide, barnacles (~30 px) appear as ~6px inside YOLO's internal
1024px representation — below reliable detection threshold. Tile-based training
keeps barnacles at their native scale (~30px in a 1024px tile).

Outputs:
  data/yolo_tiles/
    images/train/   images/val/
    labels/train/   labels/val/
    dataset.yaml

Usage:
    python scripts/prepare_yolo_tiles.py [--tile-size 1024] [--stride 512]
                                          [--val-fraction 0.2]
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
SRC_IMAGES = ROOT / "data" / "yolo_dataset" / "images"
SRC_LABELS = ROOT / "data" / "yolo_dataset" / "labels"
OUT_DIR    = ROOT / "data" / "yolo_tiles"

IMG_W, IMG_H = 5408, 3600   # native resolution of all images


def _tile_origins(tile_size: int, stride: int, w: int, h: int) -> list[tuple[int,int]]:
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
        # coords: x1 y1 x2 y2 ... (normalized)
        pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= img_w
        pts[:, 1] *= img_h
        polys.append({"cls": cls, "pts_px": pts})
    return polys


def _centroid(pts: np.ndarray) -> tuple[float, float]:
    return float(pts[:, 0].mean()), float(pts[:, 1].mean())


def _write_tile(img_bgr: np.ndarray, polys: list[dict],
                 tx: int, ty: int, tile_size: int,
                 out_img: Path, out_lbl: Path) -> bool:
    """Extract one tile, write image + label. Returns False if no annotations."""
    # Crop (handle edge)
    x1, y1 = min(tx + tile_size, img_bgr.shape[1]), min(ty + tile_size, img_bgr.shape[0])
    tile = img_bgr[ty:y1, tx:x1]
    if tile.shape[0] < tile_size or tile.shape[1] < tile_size:
        pad = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
        pad[:tile.shape[0], :tile.shape[1]] = tile
        tile = pad

    # Find polygons whose centroid falls within this tile
    lines = []
    for poly in polys:
        cx, cy = _centroid(poly["pts_px"])
        if not (tx <= cx < tx + tile_size and ty <= cy < ty + tile_size):
            continue
        # Transform to tile space and normalize
        pts_local = poly["pts_px"].copy()
        pts_local[:, 0] -= tx
        pts_local[:, 1] -= ty
        # Clamp to tile bounds
        pts_local[:, 0] = np.clip(pts_local[:, 0], 0, tile_size - 1)
        pts_local[:, 1] = np.clip(pts_local[:, 1], 0, tile_size - 1)
        # Normalize
        pts_norm = pts_local / tile_size
        coords_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts_norm)
        lines.append(f"{poly['cls']} {coords_str}")

    if not lines:
        return False

    cv2.imwrite(str(out_img), tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out_lbl.write_text("\n".join(lines))
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="Fraction of images to hold out for validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="Re-generate even if output directory exists")
    args = parser.parse_args()

    if OUT_DIR.exists() and not args.force:
        print(f"Tiles directory already exists: {OUT_DIR}")
        print("Use --force to regenerate. Exiting.")
        return

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    for split in ("train", "val"):
        (OUT_DIR / "images" / split).mkdir(parents=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True)

    # List images that have label files
    image_stems = sorted(
        p.stem for p in SRC_LABELS.glob("*.txt")
        if (SRC_IMAGES / (p.stem + ".jpg")).exists()
    )

    # Stratified train/val split (by treatment suffix)
    random.seed(args.seed)
    n_val = max(1, round(len(image_stems) * args.val_fraction))
    val_stems = set(random.sample(image_stems, n_val))
    train_stems = set(image_stems) - val_stems
    print(f"Images: {len(image_stems)} total  |  train={len(train_stems)}  val={len(val_stems)}")
    print(f"  Val: {sorted(val_stems)}")
    print()

    tile_origins = _tile_origins(args.tile_size, args.stride, IMG_W, IMG_H)

    total_train, total_val = 0, 0
    hdr = f"{'Image':<14} {'Split':>5} {'Tiles':>7} {'Polys':>8}"
    print(hdr)
    print("-" * len(hdr))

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

        tiles_written = 0
        for tx, ty in tile_origins:
            out_img = OUT_DIR / "images" / split / f"{stem}_tx{tx}_ty{ty}.jpg"
            out_lbl = OUT_DIR / "labels" / split / f"{stem}_tx{tx}_ty{ty}.txt"
            if _write_tile(img_bgr, polys, tx, ty, args.tile_size, out_img, out_lbl):
                tiles_written += 1

        poly_count = sum(1 for lf in (OUT_DIR / "labels" / split).glob(f"{stem}_*.txt")
                         for _ in lf.read_text().strip().splitlines() if _)
        print(f"{stem:<14} {split:>5} {tiles_written:>7} {poly_count:>8}")
        if split == "train":
            total_train += tiles_written
        else:
            total_val += tiles_written

    print("-" * len(hdr))
    print(f"{'TOTAL':<14} {'':>5} train={total_train} val={total_val}")

    # Write dataset.yaml
    yaml = f"""# BarnacleCounter YOLOv8-seg tiled training dataset
path: {OUT_DIR.resolve()}
train: images/train
val: images/val

nc: 2
names: ['White barnacle', 'Dark barnacle']
"""
    (OUT_DIR / "dataset.yaml").write_text(yaml)
    print(f"\nDataset YAML written to {OUT_DIR}/dataset.yaml")
    print(f"Run:  python scripts/train_yolov8.py")


if __name__ == "__main__":
    main()
