"""
Merge training tiles from three sources into data/yolo_tiles_v3/.

Sources:
  - data/yolo_tiles_v2/        (train 968 + val 264)
  - data/yolo_tiles_new_plates/ (train 704)
  - data/yolo_tiles_blanks/    (train 528)

Expected totals: 2200 train + 264 val.
Uses os.link (hard-link) first, falls back to shutil.copy2 on cross-device.
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

SOURCES_TRAIN = [
    ROOT / "data" / "yolo_tiles_v2" / "images" / "train",
    ROOT / "data" / "yolo_tiles_new_plates" / "images" / "train",
    ROOT / "data" / "yolo_tiles_blanks" / "images" / "train",
]
SOURCES_VAL = [
    ROOT / "data" / "yolo_tiles_v2" / "images" / "val",
]

LABEL_SOURCES_TRAIN = [
    ROOT / "data" / "yolo_tiles_v2" / "labels" / "train",
    ROOT / "data" / "yolo_tiles_new_plates" / "labels" / "train",
    ROOT / "data" / "yolo_tiles_blanks" / "labels" / "train",
]
LABEL_SOURCES_VAL = [
    ROOT / "data" / "yolo_tiles_v2" / "labels" / "val",
]

DST = ROOT / "data" / "yolo_tiles_v3"


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def populate(src_dirs: list[Path], dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for src_dir in src_dirs:
        if not src_dir.exists():
            print(f"  WARNING: source directory not found: {src_dir}", file=sys.stderr)
            continue
        for f in sorted(src_dir.iterdir()):
            if f.is_file():
                link_or_copy(f, dst_dir / f.name)
                n += 1
    return n


def main():
    print("Populating data/yolo_tiles_v3/ ...")

    n_img_train = populate(SOURCES_TRAIN, DST / "images" / "train")
    n_img_val   = populate(SOURCES_VAL,   DST / "images" / "val")
    n_lbl_train = populate(LABEL_SOURCES_TRAIN, DST / "labels" / "train")
    n_lbl_val   = populate(LABEL_SOURCES_VAL,   DST / "labels" / "val")

    print(f"  images/train : {n_img_train}")
    print(f"  images/val   : {n_img_val}")
    print(f"  labels/train : {n_lbl_train}")
    print(f"  labels/val   : {n_lbl_val}")

    # Sanity checks
    expected_train = 968 + 704 + 528  # 2200
    expected_val   = 264

    ok = True
    if n_img_train != expected_train:
        print(f"  WARNING: expected {expected_train} train images, got {n_img_train}", file=sys.stderr)
        ok = False
    else:
        print(f"  OK: train images match expected {expected_train}")

    if n_img_val != expected_val:
        print(f"  WARNING: expected {expected_val} val images, got {n_img_val}", file=sys.stderr)
        ok = False
    else:
        print(f"  OK: val images match expected {expected_val}")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
