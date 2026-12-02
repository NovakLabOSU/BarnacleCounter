"""
Verification script for the v2 label dataset.

Computes:
1. Per plate and class: dots, SAM2 labels, fallback labels, total == dots
2. Labels containing >1 dot (should be ~0 after containment check)
3. Labels where the dot lies outside the polygon
4. Area distribution comparison (v2 vs v1)
5. Tile counts and label instances per split
6. Number of empty tiles

Usage:
    python scripts/verify_v2_labels.py
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from code.data.database import Annotation, Image, SessionLocal

V2_LABELS = ROOT / "data" / "yolo_dataset_v2" / "labels"
V1_LABELS = ROOT / "data" / "yolo_dataset" / "labels"
V2_SIDECARS = ROOT / "data" / "yolo_dataset_v2" / "sidecars"
V2_TILES = ROOT / "data" / "yolo_tiles_v2"
V1_TILES = ROOT / "data" / "yolo_tiles"

IMG_W, IMG_H = 5408, 3600

EXCLUDED = {"1B110N"}


def parse_yolo_seg(path: Path, img_w: int = IMG_W, img_h: int = IMG_H) -> list[dict]:
    """Parse YOLO-seg label file, return list of {cls, pts_px}."""
    polys = []
    if not path.exists():
        return polys
    for line in path.read_text().strip().splitlines():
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


def poly_area(pts: np.ndarray) -> float:
    return float(cv2.contourArea(pts.astype(np.float32)))


def point_in_poly(px: float, py: float, pts: np.ndarray) -> bool:
    return cv2.pointPolygonTest(
        pts.reshape(-1, 1, 2).astype(np.float32),
        (float(px), float(py)), False
    ) >= 0


def equiv_radius(area: float) -> float:
    return math.sqrt(area / math.pi)


def main():
    db = SessionLocal()
    images = db.query(Image).filter(Image.review_status == "annotated").all()
    images = [img for img in images if Path(img.filename).stem not in EXCLUDED]

    with open(ROOT / "data" / "settings.json") as f:
        settings = json.load(f)
    active_sp = [s for s in settings["species"]
                 if s.get("active") and not s.get("is_undifferentiated")]
    class_map = {sp["id"]: i for i, sp in enumerate(active_sp)}

    print("=" * 80)
    print("VERIFICATION: V2 LABEL DATASET")
    print("=" * 80)

    # --- 1. Per plate and class verification ---
    print("\n1. PER PLATE AND CLASS COUNTS")
    hdr = (f"{'Plate':<14} {'SpID':>5} {'Cls':>4} {'Dots':>7} "
           f"{'SAM2':>7} {'Fall':>7} {'Total':>7} {'OK':>5} {'Fall%':>7}")
    print(hdr)
    print("-" * len(hdr))

    grand_ok = True
    all_v2_areas = {1: [], 2: []}
    all_v1_areas = {1: [], 2: []}

    for img_rec in sorted(images, key=lambda x: x.filename):
        stem = Path(img_rec.filename).stem
        sidecar_path = V2_SIDECARS / (stem + ".json")
        if not sidecar_path.exists():
            print(f"{stem:<14}   MISSING SIDECAR")
            continue

        sidecar = json.loads(sidecar_path.read_text())

        anns = db.query(Annotation).filter_by(image_id=img_rec.id).all()
        dots = [a for a in anns if a.species_id in class_map
                and a.x_px is not None and a.y_px is not None]

        # Group by species
        for sp_id in sorted(set(d.species_id for d in dots)):
            sp_dots = [d for d in dots if d.species_id == sp_id]
            sp_sidecar = [r for r in sidecar if r["species_id"] == sp_id]

            n_dots = len(sp_dots)
            n_sam2 = sum(1 for r in sp_sidecar if r["source"] == "sam2")
            n_fall = sum(1 for r in sp_sidecar if r["source"] == "fallback")
            n_total = len(sp_sidecar)
            ok = n_total == n_dots
            fall_pct = n_fall / max(n_dots, 1) * 100

            if not ok:
                grand_ok = False

            cls = class_map[sp_id]
            print(f"{stem:<14} {sp_id:>5} {cls:>4} {n_dots:>7} "
                  f"{n_sam2:>7} {n_fall:>7} {n_total:>7} "
                  f"{'YES' if ok else 'NO!':>5} {fall_pct:>6.1f}%")

        # Collect areas for distribution comparison
        for r in sidecar:
            sp_id = r["species_id"]
            if sp_id in all_v2_areas:
                all_v2_areas[sp_id].append(r["area_px2"])

    db.close()
    print(f"\nAll labels == dots: {'YES' if grand_ok else 'NO (some plates have mismatches)'}")

    # --- 2. Labels with >1 dot inside ---
    print("\n2. MERGED MASK CHECK (labels containing >1 annotated dot)")
    # Re-open DB for this check
    db = SessionLocal()
    images = db.query(Image).filter(Image.review_status == "annotated").all()
    images = [img for img in images if Path(img.filename).stem not in EXCLUDED]

    n_merged = 0
    n_dot_outside = 0
    n_checked = 0

    for img_rec in images:
        stem = Path(img_rec.filename).stem
        sidecar_path = V2_SIDECARS / (stem + ".json")
        label_path = V2_LABELS / (stem + ".txt")
        if not sidecar_path.exists() or not label_path.exists():
            continue

        sidecar = json.loads(sidecar_path.read_text())
        anns = db.query(Annotation).filter_by(image_id=img_rec.id).all()
        all_dots = [(a.species_id, a.x_px, a.y_px)
                    for a in anns if a.species_id in class_map
                    and a.x_px is not None and a.y_px is not None]
        polys = parse_yolo_seg(label_path)

        # Match each poly to its dot (by sidecar order)
        if len(polys) != len(sidecar):
            continue

        for poly, rec in zip(polys, sidecar):
            pts = poly["pts_px"]
            dot_x, dot_y = rec["x_px"], rec["y_px"]

            # Check if own dot is inside polygon
            if not point_in_poly(dot_x, dot_y, pts):
                n_dot_outside += 1

            # Check if any OTHER dot is inside this polygon
            other_inside = sum(
                1 for sp_id, dx, dy in all_dots
                if not (abs(dx - dot_x) < 1 and abs(dy - dot_y) < 1)
                and point_in_poly(dx, dy, pts)
            )
            if other_inside > 0:
                n_merged += 1
            n_checked += 1

    db.close()
    print(f"  Labels checked: {n_checked}")
    print(f"  Labels with >0 other dots inside: {n_merged} "
          f"({n_merged/max(n_checked,1)*100:.2f}%)")
    print(f"  Labels where own dot is outside:  {n_dot_outside} "
          f"({n_dot_outside/max(n_checked,1)*100:.2f}%)")

    # --- 3. Area distribution comparison ---
    print("\n3. AREA DISTRIBUTION COMPARISON (v2 vs v1)")

    for img_rec in db.query(Image).filter(Image.review_status == "annotated").all() \
            if False else []:
        pass  # (re-open not needed here; using v1 label files directly)

    # Read v1 label areas
    for label_path in sorted(V1_LABELS.glob("*.txt")):
        stem = label_path.stem
        if stem in EXCLUDED:
            continue
        # Map YOLO class 0 -> sp_id 1, class 1 -> sp_id 2
        for poly in parse_yolo_seg(label_path):
            sp_id = poly["cls"] + 1  # class 0 -> sp_id 1, class 1 -> sp_id 2
            if sp_id in all_v1_areas:
                area = poly_area(poly["pts_px"])
                if area > 0:
                    all_v1_areas[sp_id].append(area)

    hdr2 = f"{'SpID':>5} {'Dataset':>10} {'N':>8} {'Median':>10} {'P10':>10} {'P90':>10}"
    print(hdr2)
    print("-" * len(hdr2))
    for sp_id in [1, 2]:
        for label, areas in [("v1", all_v1_areas[sp_id]), ("v2", all_v2_areas[sp_id])]:
            if not areas:
                print(f"  {sp_id:>5} {label:>10}  (no data)")
                continue
            arr = np.array(areas)
            print(f"  {sp_id:>5} {label:>10} {len(arr):>8} "
                  f"{np.median(arr):>10.1f} {np.percentile(arr,10):>10.1f} "
                  f"{np.percentile(arr,90):>10.1f}")

    # --- 4. Tile counts ---
    if V2_TILES.exists():
        print("\n4. TILE COUNTS (v2)")
        for split in ("train", "val"):
            img_dir = V2_TILES / "images" / split
            lbl_dir = V2_TILES / "labels" / split
            if not img_dir.exists():
                continue
            n_tiles = len(list(img_dir.glob("*.jpg")))
            n_labels = sum(1 for p in lbl_dir.glob("*.txt") if p.stat().st_size > 0)
            n_empty = sum(1 for p in lbl_dir.glob("*.txt") if p.stat().st_size == 0)
            n_instances = sum(
                sum(1 for l in p.read_text().strip().splitlines() if l)
                for p in lbl_dir.glob("*.txt")
            )
            print(f"  {split}: {n_tiles} tiles  |  {n_labels} with labels  "
                  f"|  {n_empty} empty  |  {n_instances} label instances")
    else:
        print("\n4. Tiles v2 not yet generated.")

    print("\nVerification complete.")


if __name__ == "__main__":
    main()
