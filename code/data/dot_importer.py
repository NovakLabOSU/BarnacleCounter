"""
Import existing _dots.jpg annotation images into the BarnacleCounter database.

Each _dots.jpg has colored dots on a white background:
  - Red   dots  → Species 1 (white barnacle)
  - Green dots  → Species 2 (dark barnacle)
  - Black dots  → Species 0 (undifferentiated total count)

Usage:
    python -m code.data.dot_importer [--images-dir PATH] [--dry-run]
"""
import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "code"))

from data.database import (  # noqa: E402
    Annotation, Image, SessionLocal, init_db, seed_species_from_settings,
)

SETTINGS_PATH = ROOT / "data" / "settings.json"
IMAGES_DIR = ROOT / "images"

# Minimum dot area in pixels (at full 5408×3600 resolution)
MIN_DOT_AREA_PX = 5
MAX_DOT_AREA_PX = 500   # large enough for any hand-placed dot


# ---------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------

FILENAME_RE = re.compile(
    r"^(\d)([A-Z])([01])(\d{1,2})([A-Z])$"
)


def parse_plate_id(stem: str) -> dict:
    """
    Parse a plate filename stem like '1B08N' into structured fields.

    Returns keys matching the current Image ORM schema:
        plate_id, trial, site_letter, treatment_code, plate_num, placement.
    Returns an empty dict if the stem does not match the expected pattern.
    """
    m = FILENAME_RE.match(stem.upper())
    if not m:
        return {}
    return {
        "plate_id": stem,
        "trial": int(m.group(1)),
        "site_letter": m.group(2),
        "treatment_code": int(m.group(3)),
        "plate_num": int(m.group(4)),
        "placement": m.group(5),
    }


# ---------------------------------------------------------------------------
# Dot detection
# ---------------------------------------------------------------------------

@dataclass
class DotResult:
    species_id: int           # 0=undifferentiated, 1=white, 2=dark, etc.
    x: float
    y: float
    area_px: float


def _mask_from_hsv_range(hsv_img: np.ndarray, hsv_range: dict,
                          wrap_range: Optional[dict] = None) -> np.ndarray:
    lo = np.array([hsv_range["h_min"], hsv_range["s_min"], hsv_range["v_min"]], dtype=np.uint8)
    hi = np.array([hsv_range["h_max"], hsv_range["s_max"], hsv_range["v_max"]], dtype=np.uint8)
    mask = cv2.inRange(hsv_img, lo, hi)
    if wrap_range:
        lo2 = np.array([wrap_range["h_min"], wrap_range["s_min"], wrap_range["v_min"]], dtype=np.uint8)
        hi2 = np.array([wrap_range["h_max"], wrap_range["s_max"], wrap_range["v_max"]], dtype=np.uint8)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv_img, lo2, hi2))
    return mask


def find_dots(dots_img_path: Path, species_list: list) -> list[DotResult]:
    """
    Detect dots in a _dots.jpg image for all configured species.

    Non-undifferentiated species are detected first; undifferentiated species
    use a residual mask (pixels not already claimed) to avoid double-counting.
    Returns a list of DotResult objects.
    """
    img_bgr = cv2.imread(str(dots_img_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {dots_img_path}")

    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # Track all pixels claimed by named species to exclude from undifferentiated
    claimed_mask = np.zeros(img_hsv.shape[:2], dtype=np.uint8)

    results = []
    named_species = [s for s in species_list if not s.get("is_undifferentiated") and s.get("dot_color_hsv")]
    undiff_species = [s for s in species_list if s.get("is_undifferentiated") and s.get("dot_color_hsv")]

    for sp in named_species:
        mask = _mask_from_hsv_range(img_hsv, sp["dot_color_hsv"], sp.get("dot_color_hsv_wrap"))
        claimed_mask = cv2.bitwise_or(claimed_mask, mask)
        mask_eroded = cv2.erode(mask, kernel, iterations=1)
        _extract_components(mask_eroded, sp["id"], results)

    for sp in undiff_species:
        mask = _mask_from_hsv_range(img_hsv, sp["dot_color_hsv"], sp.get("dot_color_hsv_wrap"))
        # Exclude pixels already claimed by named species
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(claimed_mask))
        mask_eroded = cv2.erode(mask, kernel, iterations=1)
        _extract_components(mask_eroded, sp["id"], results)

    return results


def _extract_components(mask: np.ndarray, species_id: int, results: list):
    """Find connected components in mask and append DotResult entries to results."""
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < MIN_DOT_AREA_PX or area > MAX_DOT_AREA_PX:
            continue
        cx, cy = centroids[i]
        results.append(DotResult(species_id=species_id, x=float(cx), y=float(cy), area_px=float(area)))


# ---------------------------------------------------------------------------
# File hash
# ---------------------------------------------------------------------------

def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Main import logic
# ---------------------------------------------------------------------------

def import_dots_image(
    raw_path: Path,
    dots_path: Path,
    species_list: list,
    db,
    dry_run: bool = False,
) -> dict:
    """
    Import one _dots.jpg file into the database.
    Returns a summary dict: {plate_id, counts_per_species, skipped_reason}.
    """
    stem = raw_path.stem  # e.g. "1B08N"
    metadata = parse_plate_id(stem)

    # Duplicate detection (skip in dry-run)
    file_hash = md5(raw_path)
    if db is not None:
        existing = db.query(Image).filter_by(file_hash=file_hash).first()
        if existing:
            return {"plate_id": stem, "skipped_reason": f"duplicate of image id={existing.id}"}

    dots = find_dots(dots_path, species_list)

    counts = {}
    for d in dots:
        counts[d.species_id] = counts.get(d.species_id, 0) + 1

    if dry_run:
        return {"plate_id": stem, "counts": counts, "total": len(dots)}

    # Create Image record
    image = Image(
        filename=raw_path.name,
        file_hash=file_hash,
        review_status="annotated",
        processing_status="unprocessed",
        **metadata,
    )
    db.add(image)
    db.flush()  # get image.id

    # Create Annotation records (one per dot)
    for d in dots:
        ann = Annotation(
            image_id=image.id,
            species_id=d.species_id if d.species_id != 0 else None,
            x_px=d.x,
            y_px=d.y,
            area_px2=d.area_px,
            source="imported",
            reviewer_confirmed=True,
            species_uncertain=False,
        )
        db.add(ann)

    db.commit()
    return {"plate_id": stem, "counts": counts, "total": len(dots), "image_id": image.id}


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Import _dots.jpg annotations into the database.")
    parser.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Detect dots but don't write to database")
    args = parser.parse_args()

    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    species_list = settings["species"]

    if not args.dry_run:
        init_db()
        db = SessionLocal()
        seed_species_from_settings(db, SETTINGS_PATH)
    else:
        db = None

    # Find all _dots.jpg files and their corresponding raw images
    dots_files = sorted(args.images_dir.glob("*_dots.jpg"))
    if not dots_files:
        print(f"No _dots.jpg files found in {args.images_dir}")
        return

    print(f"\nFound {len(dots_files)} annotation files in {args.images_dir}\n")
    print(f"{'Plate':<12} {'Sp1 (white)':>12} {'Sp2 (dark)':>12} {'Undiff':>8} {'Total':>8}  Status")
    print("-" * 70)

    grand_total = 0
    for dots_path in dots_files:
        raw_stem = dots_path.stem.replace("_dots", "")
        raw_path = dots_path.parent / (raw_stem + ".jpg")
        if not raw_path.exists():
            print(f"{raw_stem:<12}  {'':>12} {'':>12} {'':>8} {'':>8}  MISSING raw image")
            continue

        try:
            result = import_dots_image(raw_path, dots_path, species_list, db, dry_run=args.dry_run)
        except Exception as e:
            print(f"{raw_stem:<12}  {'':>12} {'':>12} {'':>8} {'':>8}  ERROR: {e}")
            continue

        if "skipped_reason" in result:
            print(f"{result['plate_id']:<12}  {'':>12} {'':>12} {'':>8} {'':>8}  SKIPPED: {result['skipped_reason']}")
            continue

        counts = result.get("counts", {})
        sp1 = counts.get(1, 0)
        sp2 = counts.get(2, 0)
        undiff = counts.get(0, 0) + counts.get(None, 0)
        total = result["total"]
        grand_total += total
        flag = " (dry run)" if args.dry_run else ""
        print(f"{result['plate_id']:<12} {sp1:>12} {sp2:>12} {undiff:>8} {total:>8}{flag}")

    print("-" * 70)
    print(f"{'TOTAL':<12} {'':>12} {'':>12} {'':>8} {grand_total:>8}\n")

    if not args.dry_run and db is not None:
        db.close()


if __name__ == "__main__":
    main()
