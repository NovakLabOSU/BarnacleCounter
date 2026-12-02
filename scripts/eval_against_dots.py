"""
eval_against_dots.py — Score any detector against human dot annotations.

The human dot files are the ground truth; YOLO mask labels are derived from
them and may not cover every dot.  This script measures precision, recall and
F1 by matching predicted bounding boxes to dot positions.

Matching rule
-------------
Predictions are taken in descending confidence order.  A prediction matches the
nearest *unmatched* dot whose centre falls strictly inside the prediction box.
Matching is done independently per tile.

Border tiles
------------
Each dot appears in exactly one tile's dot file: the tile whose [tx, tx+1024)
x [ty, ty+1024) region contains the dot centre (see prepare_yolo_tiles_v2.py).
A barnacle near a tile edge will have its dot in one tile and may also be
detected (or missed) by the adjacent tile's inference, but since the dot file
for that adjacent tile does not contain it there is no double-counting of TPs.
Conversely a barnacle that sits mostly inside the adjacent tile but whose dot
centre is in this tile may be hard to detect: that is a real recall cost and
this script measures it honestly.

Counts are tile-instance counts: each tile is scored independently and totals
are summed across tiles.  No cross-tile deduplication is performed.

Usage
-----
# 1. Generate predictions from a weights file (runs inference on CPU):
python scripts/eval_against_dots.py \\
    --weights models/yolo/barnacle_seg/weights/best.pt \\
    --val-images data/yolo_tiles_v2/images/val \\
    --dots-dir   data/yolo_tiles_v2/dots/val \\
    --out-preds  /tmp/preds_old.csv

# 2. Score a pre-built predictions CSV:
python scripts/eval_against_dots.py \\
    --preds /tmp/preds_old.csv \\
    --dots-dir data/yolo_tiles_v2/dots/val

Predictions CSV format (--out-preds / --preds)
----------------------------------------------
tile_name,class,conf,x1,y1,x2,y2[,cx,cy]
  tile_name : stem of the tile file (no directory, no extension)
  class     : integer 0 or 1
  conf      : float 0..1
  x1,y1,x2,y2 : bounding box in tile-local pixels
  cx,cy     : optional centroid (unused by scoring; kept for round-tripping)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class Dot(NamedTuple):
    cls: int
    x: float
    y: float


class Pred(NamedTuple):
    cls: int
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_dots(dots_dir: Path) -> dict[str, list[Dot]]:
    """Return {tile_stem: [Dot, ...]} from a dots directory."""
    result: dict[str, list[Dot]] = {}
    for f in sorted(dots_dir.glob("*.txt")):
        dots = []
        for line in f.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            dots.append(Dot(int(parts[0]), float(parts[1]), float(parts[2])))
        result[f.stem] = dots
    return result


def load_preds_csv(csv_path: Path) -> dict[str, list[Pred]]:
    """Load predictions from CSV produced by save_preds_csv / this script."""
    result: dict[str, list[Pred]] = defaultdict(list)
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            result[row["tile_name"]].append(Pred(
                cls=int(row["class"]),
                conf=float(row["conf"]),
                x1=float(row["x1"]),
                y1=float(row["y1"]),
                x2=float(row["x2"]),
                y2=float(row["y2"]),
            ))
    return dict(result)


def save_preds_csv(preds: dict[str, list[Pred]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["tile_name", "class", "conf", "x1", "y1", "x2", "y2"])
        for tile_name in sorted(preds):
            for p in preds[tile_name]:
                writer.writerow([tile_name, p.cls, f"{p.conf:.6f}",
                                 f"{p.x1:.2f}", f"{p.y1:.2f}",
                                 f"{p.x2:.2f}", f"{p.y2:.2f}"])
    print(f"Predictions saved to {out_path}")


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------

def run_inference(
    weights: Path,
    images_dir: Path,
    imgsz: int = 1024,
    conf_floor: float = 0.01,
    max_det: int = 3000,
    device: str = "cpu",
) -> dict[str, list[Pred]]:
    """
    Run YOLO inference on every image in images_dir and return predictions.

    Uses a low confidence floor so that the full curve can be evaluated.
    max_det=3000 is well above any observed tile density (max ~886 labels/tile).
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))
    image_paths = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    result: dict[str, list[Pred]] = {}
    total = len(image_paths)
    for i, img_path in enumerate(image_paths, 1):
        if i % 50 == 0 or i == total:
            print(f"  Inference {i}/{total} …", flush=True)
        preds_for_tile: list[Pred] = []
        try:
            res = model.predict(
                str(img_path),
                imgsz=imgsz,
                conf=conf_floor,
                iou=0.45,
                max_det=max_det,
                device=device,
                verbose=False,
            )
            for r in res:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    preds_for_tile.append(Pred(
                        cls=int(box.cls.item()),
                        conf=float(box.conf.item()),
                        x1=x1, y1=y1, x2=x2, y2=y2,
                    ))
        except Exception as exc:
            print(f"  WARNING: inference failed on {img_path.name}: {exc}")
        result[img_path.stem] = preds_for_tile

    return result


# ---------------------------------------------------------------------------
# Matching & scoring
# ---------------------------------------------------------------------------

def _plate_from_stem(stem: str) -> str:
    """Extract plate name from tile stem, e.g. '1B010N_tx0_ty512' -> '1B010N'."""
    # Stem format: <plate>_tx<int>_ty<int>
    parts = stem.rsplit("_tx", 1)
    return parts[0] if len(parts) == 2 else stem


def score_at_threshold(
    all_preds: dict[str, list[Pred]],
    all_dots: dict[str, list[Dot]],
    conf_thresh: float,
    class_agnostic: bool = False,
) -> dict:
    """
    Score predictions against dots at a single confidence threshold.

    Returns dict with keys: tp, fp, fn, precision, recall, f1,
    per_class (dict of class_id -> same), per_plate (dict of plate -> counts).
    """
    tp_total = fp_total = fn_total = 0
    tp_cls: dict[int, int] = defaultdict(int)
    fp_cls: dict[int, int] = defaultdict(int)
    fn_cls: dict[int, int] = defaultdict(int)

    # Per plate: predicted count vs dot count
    plate_pred_count: dict[str, int] = defaultdict(int)
    plate_dot_count: dict[str, int] = defaultdict(int)
    plate_tp: dict[str, int] = defaultdict(int)
    plate_fp: dict[str, int] = defaultdict(int)
    plate_fn: dict[str, int] = defaultdict(int)

    # Union of tile stems that appear in either preds or dots
    all_stems = set(all_preds.keys()) | set(all_dots.keys())

    for stem in all_stems:
        plate = _plate_from_stem(stem)
        dots: list[Dot] = all_dots.get(stem, [])
        preds_all: list[Pred] = all_preds.get(stem, [])

        # Filter predictions by confidence
        preds = [p for p in preds_all if p.conf >= conf_thresh]

        # Sort by confidence descending
        preds = sorted(preds, key=lambda p: p.conf, reverse=True)

        matched_dot = [False] * len(dots)
        tile_tp = tile_fp = 0

        for pred in preds:
            # Find nearest unmatched dot inside this box
            best_dist = float("inf")
            best_idx = -1
            for di, dot in enumerate(dots):
                if matched_dot[di]:
                    continue
                # Must be inside the box
                if not (pred.x1 <= dot.x <= pred.x2 and
                        pred.y1 <= dot.y <= pred.y2):
                    continue
                # Class check (if class-aware)
                if not class_agnostic and dot.cls != pred.cls:
                    continue
                cx = (pred.x1 + pred.x2) / 2
                cy = (pred.y1 + pred.y2) / 2
                dist = (dot.x - cx) ** 2 + (dot.y - cy) ** 2
                if dist < best_dist:
                    best_dist = dist
                    best_idx = di

            if best_idx >= 0:
                matched_dot[best_idx] = True
                tile_tp += 1
                tp_cls[pred.cls] += 1
                plate_tp[plate] += 1
            else:
                tile_fp += 1
                fp_cls[pred.cls] += 1
                plate_fp[plate] += 1

        tile_fn = sum(1 for m in matched_dot if not m)
        # For class-aware fn, attribute to dot class
        for di, dot in enumerate(dots):
            if not matched_dot[di]:
                fn_cls[dot.cls] += 1

        tp_total += tile_tp
        fp_total += tile_fp
        fn_total += tile_fn

        plate_pred_count[plate] += len(preds)
        plate_dot_count[plate] += len(dots)
        plate_fn[plate] += tile_fn

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return p, r, f

    p, r, f = prf(tp_total, fp_total, fn_total)

    per_class = {}
    all_classes = sorted(set(list(tp_cls) + list(fp_cls) + list(fn_cls)))
    for c in all_classes:
        cp, cr, cf = prf(tp_cls[c], fp_cls[c], fn_cls[c])
        per_class[c] = dict(tp=tp_cls[c], fp=fp_cls[c], fn=fn_cls[c],
                            precision=cp, recall=cr, f1=cf)

    per_plate = {}
    for plate in sorted(set(list(plate_pred_count) + list(plate_dot_count))):
        pp, pr, pf = prf(plate_tp[plate], plate_fp[plate], plate_fn[plate])
        per_plate[plate] = dict(
            pred_count=plate_pred_count[plate],
            dot_count=plate_dot_count[plate],
            tp=plate_tp[plate], fp=plate_fp[plate], fn=plate_fn[plate],
            precision=pp, recall=pr, f1=pf,
        )

    return dict(tp=tp_total, fp=fp_total, fn=fn_total,
                precision=p, recall=r, f1=f,
                per_class=per_class, per_plate=per_plate)


# ---------------------------------------------------------------------------
# Full threshold sweep
# ---------------------------------------------------------------------------

def sweep_thresholds(
    all_preds: dict[str, list[Pred]],
    all_dots: dict[str, list[Dot]],
    thresholds: list[float] | None = None,
) -> tuple[list[dict], list[dict]]:
    """
    Sweep confidence thresholds.

    Returns (agnostic_rows, aware_rows) — one row per threshold,
    each row: conf_thresh, tp, fp, fn, precision, recall, f1,
              per_class (by class id), per_plate.
    """
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.arange(0.05, 0.91, 0.05)]

    agnostic_rows = []
    aware_rows = []
    for thresh in thresholds:
        agnostic_rows.append(
            {"conf_thresh": thresh,
             **score_at_threshold(all_preds, all_dots, thresh, class_agnostic=True)}
        )
        aware_rows.append(
            {"conf_thresh": thresh,
             **score_at_threshold(all_preds, all_dots, thresh, class_agnostic=False)}
        )
    return agnostic_rows, aware_rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

CLASS_NAMES = {0: "White", 1: "Dark"}


def _best_f1_row(rows: list[dict]) -> dict:
    return max(rows, key=lambda r: r["f1"])


def print_sweep_table(rows: list[dict], label: str = "") -> None:
    hdr = f"{'conf':>6}  {'P':>6}  {'R':>6}  {'F1':>6}  {'TP':>6}  {'FP':>6}  {'FN':>6}"
    print(f"\n{label}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        mark = " <-- best F1" if r is _best_f1_row(rows) else ""
        print(f"{r['conf_thresh']:6.2f}  "
              f"{r['precision']:6.4f}  "
              f"{r['recall']:6.4f}  "
              f"{r['f1']:6.4f}  "
              f"{r['tp']:6d}  "
              f"{r['fp']:6d}  "
              f"{r['fn']:6d}"
              f"{mark}")


def print_per_class(row: dict) -> None:
    for c, m in sorted(row["per_class"].items()):
        name = CLASS_NAMES.get(c, str(c))
        print(f"  Class {c} ({name:>5}): "
              f"P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}  "
              f"TP={m['tp']}  FP={m['fp']}  FN={m['fn']}")


def print_per_plate(row: dict) -> None:
    print(f"\n  {'Plate':<14}  {'Pred':>6}  {'Dots':>6}  "
          f"{'P':>6}  {'R':>6}  {'F1':>6}")
    print(f"  {'-'*14}  {'-'*6}  {'-'*6}  {'-'*6}  {'-'*6}  {'-'*6}")
    for plate, m in sorted(row["per_plate"].items()):
        print(f"  {plate:<14}  {m['pred_count']:>6d}  {m['dot_count']:>6d}  "
              f"{m['precision']:>6.4f}  {m['recall']:>6.4f}  {m['f1']:>6.4f}")


def print_full_report(agnostic_rows: list[dict], aware_rows: list[dict]) -> None:
    best_ag = _best_f1_row(agnostic_rows)
    best_aw = _best_f1_row(aware_rows)

    print_sweep_table(agnostic_rows, "=== Class-agnostic (box contains any dot) ===")
    print(f"\nBest F1 threshold (agnostic): {best_ag['conf_thresh']:.2f}")
    print(f"  Overall: P={best_ag['precision']:.4f}  R={best_ag['recall']:.4f}  F1={best_ag['f1']:.4f}")
    print("  Per class:")
    print_per_class(best_ag)
    print("  Per plate (tile-instance counts):")
    print_per_plate(best_ag)

    print()
    print_sweep_table(aware_rows, "=== Class-aware (prediction class must match dot class) ===")
    print(f"\nBest F1 threshold (class-aware): {best_aw['conf_thresh']:.2f}")
    print(f"  Overall: P={best_aw['precision']:.4f}  R={best_aw['recall']:.4f}  F1={best_aw['f1']:.4f}")
    print("  Per class:")
    print_per_class(best_aw)
    print("  Per plate (tile-instance counts):")
    print_per_plate(best_aw)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Score detector predictions against human dot annotations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    # Inference mode
    inf_grp = parser.add_argument_group("Inference (optional — produce predictions from weights)")
    inf_grp.add_argument("--weights", type=Path, default=None,
                         help="Ultralytics .pt weights file; triggers inference mode.")
    inf_grp.add_argument("--val-images", type=Path,
                         default=ROOT / "data" / "yolo_tiles_v2" / "images" / "val",
                         help="Directory of validation tile images.")
    inf_grp.add_argument("--out-preds", type=Path, default=None,
                         help="Where to save the predictions CSV (default: auto in /tmp).")
    inf_grp.add_argument("--device", default="cpu",
                         help="Device for inference (cpu, mps, cuda:0). Default: cpu.")
    inf_grp.add_argument("--conf-floor", type=float, default=0.01,
                         help="Minimum confidence for inference (default 0.01).")
    inf_grp.add_argument("--max-det", type=int, default=3000,
                         help="Max detections per tile during inference (default 3000).")

    # Scoring mode
    score_grp = parser.add_argument_group("Scoring")
    score_grp.add_argument("--preds", type=Path, default=None,
                           help="Pre-built predictions CSV (skip inference).")
    score_grp.add_argument("--dots-dir", type=Path,
                           default=ROOT / "data" / "yolo_tiles_v2" / "dots" / "val",
                           help="Directory of dot annotation .txt files.")
    score_grp.add_argument("--thresholds", type=str, default=None,
                           help="Comma-separated list of thresholds, e.g. 0.1,0.25,0.5. "
                                "Default: 0.05 to 0.90 in steps of 0.05.")

    args = parser.parse_args()

    # Resolve predictions
    if args.preds is not None:
        print(f"Loading predictions from {args.preds} …")
        all_preds = load_preds_csv(args.preds)
    elif args.weights is not None:
        print(f"Running inference with {args.weights} on {args.val_images} …")
        print(f"  device={args.device}  conf_floor={args.conf_floor}  max_det={args.max_det}")
        all_preds = run_inference(
            weights=args.weights,
            images_dir=args.val_images,
            imgsz=1024,
            conf_floor=args.conf_floor,
            max_det=args.max_det,
            device=args.device,
        )
        # Save CSV
        out_path = args.out_preds
        if out_path is None:
            stem = args.weights.parent.parent.name  # e.g. barnacle_seg
            out_path = Path(f"/tmp/preds_{stem}.csv")
        save_preds_csv(all_preds, out_path)
        print(f"Predictions CSV: {out_path}")
    else:
        parser.error("Provide either --weights (inference mode) or --preds (scoring mode).")

    # Load dots
    if not args.dots_dir.exists():
        print(f"ERROR: dots directory not found: {args.dots_dir}")
        sys.exit(1)
    print(f"Loading dots from {args.dots_dir} …")
    all_dots = load_dots(args.dots_dir)

    # Summary
    n_preds = sum(len(v) for v in all_preds.values())
    n_dots = sum(len(v) for v in all_dots.values())
    n_tiles_preds = len(all_preds)
    n_tiles_dots = len(all_dots)
    print(f"  Tiles with predictions: {n_tiles_preds}  total preds: {n_preds}")
    print(f"  Tiles with dots:        {n_tiles_dots}  total dots:  {n_dots}")

    # Threshold list
    if args.thresholds:
        thresholds = [float(t.strip()) for t in args.thresholds.split(",")]
    else:
        thresholds = None  # auto

    print("\nRunning threshold sweep …")
    agnostic_rows, aware_rows = sweep_thresholds(all_preds, all_dots, thresholds)

    print_full_report(agnostic_rows, aware_rows)


if __name__ == "__main__":
    main()
