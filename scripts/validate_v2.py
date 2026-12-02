"""
Validate the Phase B (YOLO v2) detector against human dot annotations.

For each of the three held-out plates (1B010N, 1B08N, 1B17N):
  1. Run plate segmentation (plate corners, washer)
  2. Run detect_barnacles with the new weights (Phase B)
  3. Score full-plate detections against imported dot annotations via
     one-to-one nearest-unmatched-dot-inside-box matching

Does NOT write to the live database.  Reads the DB read-only.
"""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from code.data.database import Annotation, Image, SessionLocal
from code.ml.barnacle_detector import YOLO_BEST, detect_barnacles
from code.ml.plate_segmenter import segment_plate

IMAGES_DIR = ROOT / "images"
SETTINGS_PATH = ROOT / "data" / "settings.json"
PLATES = ["1B010N", "1B08N", "1B17N"]


def _match_detections(detections, dots):
    """
    One-to-one matching: iterate detections in descending confidence order.
    Each detection is matched to the nearest unmatched dot whose centroid
    falls inside the detection's bounding box.

    Returns (matches, unmatched_dets, unmatched_dots)
    where matches = list of (det, dot) pairs.
    """
    # Sort detections by confidence descending (already sorted, but be safe)
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    dot_used = [False] * len(dots)

    matches = []
    unmatched_dets = []

    for det in ordered:
        bx, by, bw, bh = det.bbox_px
        cx, cy = det.centroid_x_px, det.centroid_y_px

        best_idx = None
        best_dist = float("inf")
        for j, dot in enumerate(dots):
            if dot_used[j]:
                continue
            dx, dy = dot["x"], dot["y"]
            if bx <= dx <= bx + bw and by <= dy <= by + bh:
                dist = math.hypot(cx - dx, cy - dy)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = j

        if best_idx is not None:
            dot_used[best_idx] = True
            matches.append((det, dots[best_idx]))
        else:
            unmatched_dets.append(det)

    unmatched_dots = [d for j, d in enumerate(dots) if not dot_used[j]]
    return matches, unmatched_dets, unmatched_dots


def main():
    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    species_list = settings["species"]
    plate_cfg = settings.get("plate", {})

    db = SessionLocal()

    print(f"\nPhase B (barnacle_seg_v2) validation — {YOLO_BEST}")
    print(f"conf={settings['detection']['confidence_threshold']}  "
          f"iou={settings['detection']['yolo_iou_threshold']}  "
          f"max_det={settings['detection']['max_det']}")
    print("=" * 90)
    print(f"{'Plate':<10}  {'Dets':>5}  {'Dots':>5}  "
          f"{'P(ig)':>6}  {'R(ig)':>6}  "
          f"{'P(sp)':>6}  {'R(sp)':>6}  "
          f"{'Det1':>5}  {'Ann1':>5}  {'Det2':>5}  {'Ann2':>5}  {'Time':>7}")
    print("-" * 90)

    for plate_id in PLATES:
        img_row = db.query(Image).filter(Image.plate_id == plate_id).first()
        if img_row is None:
            print(f"{plate_id:<10}  NOT FOUND IN DB")
            continue

        img_path = IMAGES_DIR / img_row.filename
        if not img_path.exists():
            print(f"{plate_id:<10}  IMAGE FILE MISSING: {img_path}")
            continue

        # Fetch imported dot annotations
        dot_rows = db.query(Annotation).filter_by(
            image_id=img_row.id, source="imported"
        ).all()
        dots = [{"x": a.x_px, "y": a.y_px, "species_id": a.species_id} for a in dot_rows]

        # Run plate segmentation
        t0 = time.time()
        seg = segment_plate(
            img_path,
            plate_width_mm=plate_cfg.get("width_mm"),
            plate_height_mm=plate_cfg.get("height_mm"),
            washer_diameter_mm=plate_cfg.get("washer_diameter_mm"),
            edge_margin_mm=plate_cfg.get("edge_exclusion_margin_mm", 0.0) or 0.0,
        )

        if not seg.plate_detected or not seg.plate_corners:
            print(f"{plate_id:<10}  PLATE DETECTION FAILED")
            continue

        plate_corners = np.array(seg.plate_corners, dtype=np.float32)
        washer_cx = seg.washer.cx_px if seg.washer else None
        washer_cy = seg.washer.cy_px if seg.washer else None
        washer_r  = seg.washer.radius_px if seg.washer else None

        # Run detection (Phase B, no DB write)
        detections = detect_barnacles(
            img_path=img_path,
            plate_corners=plate_corners,
            washer_cx_px=washer_cx,
            washer_cy_px=washer_cy,
            washer_radius_px=washer_r,
            px_per_mm=seg.px_per_mm,
            affine_transform=seg.affine_transform,
            species_list=species_list,
            settings=settings,
            amg=None,
            yolo_weights=YOLO_BEST,
        )
        elapsed = time.time() - t0

        n_det = len(detections)
        n_dot = len(dots)

        # Score ignoring species
        matches, unmatched_dets, unmatched_dots = _match_detections(detections, dots)
        tp = len(matches)
        fp = len(unmatched_dets)
        fn = len(unmatched_dots)
        prec_ig = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_ig  = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        # Score with species required to match
        tp_sp = sum(1 for d, dot in matches
                    if d.species_id == dot["species_id"])
        fp_sp = n_det - tp_sp
        fn_sp = n_dot - tp_sp
        prec_sp = tp_sp / n_det if n_det > 0 else 0.0
        rec_sp  = tp_sp / n_dot if n_dot > 0 else 0.0

        # Per-species counts
        det_sp1  = sum(1 for d in detections if d.species_id == 1)
        ann_sp1  = sum(1 for x in dots if x["species_id"] == 1)
        det_sp2  = sum(1 for d in detections if d.species_id == 2)
        ann_sp2  = sum(1 for x in dots if x["species_id"] == 2)

        print(f"{plate_id:<10}  {n_det:>5}  {n_dot:>5}  "
              f"{prec_ig:>6.3f}  {rec_ig:>6.3f}  "
              f"{prec_sp:>6.3f}  {rec_sp:>6.3f}  "
              f"{det_sp1:>5}  {ann_sp1:>5}  {det_sp2:>5}  {ann_sp2:>5}  "
              f"{elapsed:>6.1f}s")

    print("=" * 90)
    print("Columns: P(ig)/R(ig) = precision/recall ignoring species")
    print("         P(sp)/R(sp) = precision/recall with species required to match")
    print("         Det1/Ann1 = species_id 1 (White) detected/annotated")
    print("         Det2/Ann2 = species_id 2 (Dark) detected/annotated")
    db.close()


if __name__ == "__main__":
    main()
