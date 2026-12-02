"""
analyse_dot_label_fidelity.py
─────────────────────────────
Read-only investigation: for every validation annotation and a spot-check of
training plates, sample the _dots.jpg image at and around the stored (x_px,
y_px) and determine independently what colour of dot the annotator drew.
Compare with the database species label and the model prediction.

Outputs (all written to data/species_classifier_diagnostics/):
  dot_colour_audit.csv      – per-annotation audit (all 18 k+ rows)
  dot_audit_summary.txt     – console-style summary tables

Usage:
  .venv/bin/python scripts/analyse_dot_label_fidelity.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
ROOT       = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "images"
DATA_DIR   = ROOT / "data"
SETTINGS   = DATA_DIR / "settings.json"
DB_PATH    = DATA_DIR / "barnacle_counter.db"
PREDS_CSV  = DATA_DIR / "species_classifier_diagnostics" / "readable" / "all_predictions.csv"
OUT_DIR    = DATA_DIR / "species_classifier_diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RADIUS = 12   # pixels around stored position to test
CLOSE_RADIUS  = 4    # tight sample for centroid check
# Training plates to spot-check
TRAINING_PLATES = ["1B09C", "1B11C", "1B13C"]   # a few non-validation plates

# ---------------------------------------------------------------------------
# HSV utilities (re-implement the same logic as dot_importer.py)
# ---------------------------------------------------------------------------

def load_species_hsv(settings_path: Path) -> dict:
    """Return {species_id: (hsv_range, wrap_range_or_None)} from settings.json."""
    with open(settings_path) as fh:
        cfg = json.load(fh)
    result = {}
    for sp in cfg["species"]:
        if sp.get("dot_color_hsv"):
            result[sp["id"]] = (sp["dot_color_hsv"], sp.get("dot_color_hsv_wrap"))
    return result


def hsv_mask_single(hsv_range: dict, wrap: dict | None,
                    h: float, s: float, v: float) -> bool:
    """Return True if the HSV triple falls inside the given range (or wrap)."""
    def in_range(r):
        return (r["h_min"] <= h <= r["h_max"]
                and r["s_min"] <= s <= r["s_max"]
                and r["v_min"] <= v <= r["v_max"])
    return in_range(hsv_range) or (wrap is not None and in_range(wrap))


def classify_pixels(pixels_hsv: np.ndarray,
                    species_hsv: dict) -> dict[int, int]:
    """
    Count pixels belonging to each species id from a (N,3) HSV array.
    Returns {species_id: count}.  Undifferentiated (id=0) is checked last
    (same as dot_importer).
    """
    counts: dict[int, int] = defaultdict(int)
    named = {sid: v for sid, v in species_hsv.items() if sid != 0}
    undiff = species_hsv.get(0)

    for h, s, v in pixels_hsv:
        claimed = False
        for sid, (rng, wrap) in named.items():
            if hsv_mask_single(rng, wrap, h, s, v):
                counts[sid] += 1
                claimed = True
                break
        if not claimed and undiff is not None:
            rng, wrap = undiff
            if hsv_mask_single(rng, wrap, h, s, v):
                counts[0] += 1
    return dict(counts)


def sample_neighbourhood(img_hsv: np.ndarray, x: float, y: float,
                          radius: int) -> np.ndarray:
    """Return a (N,3) HSV array of non-background pixels within radius."""
    H, W = img_hsv.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    x0 = max(0, cx - radius)
    x1 = min(W, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(H, cy + radius + 1)
    region = img_hsv[y0:y1, x0:x1]
    # Flatten
    flat = region.reshape(-1, 3)
    # Exclude near-white background (S < 30 AND V > 200)
    not_bg = ~((flat[:, 1] < 30) & (flat[:, 2] > 200))
    return flat[not_bg]


def determine_dot_colour(img_hsv: np.ndarray, x: float, y: float,
                          species_hsv: dict, radius: int = SAMPLE_RADIUS
                          ) -> tuple[str, int, dict]:
    """
    Sample a neighbourhood and determine dot colour.
    Returns (colour_label, dominant_species_id, pixel_counts).
    colour_label: 'red'|'green'|'black'|'none'|'mixed'
    """
    px = sample_neighbourhood(img_hsv, x, y, radius)
    if len(px) == 0:
        return "none", -1, {}

    counts = classify_pixels(px, species_hsv)
    if not counts:
        return "none", -1, {}

    dominant_sid = max(counts, key=counts.get)
    total = sum(counts.values())

    # Dominant fraction
    dom_frac = counts[dominant_sid] / total if total > 0 else 0

    # Map species_id to colour name
    sid_to_colour = {1: "red", 2: "green", 0: "black"}
    colour = sid_to_colour.get(dominant_sid, "unknown")

    # If another colour has ≥ 30 % of non-dominant pixels it's mixed
    runner_up_frac = (total - counts[dominant_sid]) / total if total > 0 else 0
    if runner_up_frac >= 0.30:
        colour = "mixed"

    return colour, dominant_sid, counts


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def load_all_predictions() -> list[dict]:
    rows = []
    with open(PREDS_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append({
                "ann_id":     int(row["ann_id"]),
                "plate_id":   row["plate_id"],
                "x_px":       float(row["x_px"]),
                "y_px":       float(row["y_px"]),
                "human_cls":  int(row["human_cls"]),    # 0=white,1=dark
                "model_cls":  int(row["model_cls"]),
                "model_conf": float(row["model_conf"]),
                "human_label": row["human_label"],
                "model_label": row["model_label"],
            })
    return rows


def load_training_annotations(plates: list[str]) -> list[dict]:
    """Load annotations for specified training plates from the database."""
    conn = sqlite3.connect(str(DB_PATH))
    cur  = conn.cursor()
    result = []
    for plate in plates:
        cur.execute(
            "SELECT a.id, i.plate_id, a.x_px, a.y_px, a.species_id "
            "FROM annotations a JOIN images i ON a.image_id=i.id "
            "WHERE i.plate_id=? AND a.species_id IS NOT NULL",
            (plate,)
        )
        for ann_id, pid, x, y, sid in cur.fetchall():
            result.append(dict(ann_id=int(ann_id), plate_id=pid,
                               x_px=float(x), y_px=float(y),
                               human_cls=(0 if sid == 1 else 1),
                               model_cls=-1, model_conf=0.0,
                               db_species_id=int(sid)))
    conn.close()
    return result


# ---------------------------------------------------------------------------
# Dot-image loading cache
# ---------------------------------------------------------------------------
_dots_cache: dict[str, np.ndarray] = {}

def get_dots_hsv(plate_id: str) -> np.ndarray | None:
    if plate_id in _dots_cache:
        return _dots_cache[plate_id]
    p = IMAGES_DIR / f"{plate_id}_dots.jpg"
    if not p.exists():
        _dots_cache[plate_id] = None
        return None
    bgr = cv2.imread(str(p))
    if bgr is None:
        _dots_cache[plate_id] = None
        return None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    _dots_cache[plate_id] = hsv
    return hsv


# ---------------------------------------------------------------------------
# Connected-component centroid finder (for positional fidelity)
# ---------------------------------------------------------------------------
_component_cache: dict[str, list[tuple[float, float, int]]] = {}

def get_dot_centroids(plate_id: str, species_hsv: dict
                      ) -> list[tuple[float, float, int]]:
    """
    Return list of (cx, cy, species_id) for every dot component in the
    dots image, using the same logic as dot_importer.
    """
    if plate_id in _component_cache:
        return _component_cache[plate_id]

    dots_path = IMAGES_DIR / f"{plate_id}_dots.jpg"
    if not dots_path.exists():
        _component_cache[plate_id] = []
        return []

    bgr = cv2.imread(str(dots_path))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    named_sids = [sid for sid in species_hsv if sid != 0]
    claimed_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    centroids: list[tuple[float, float, int]] = []

    for sid in named_sids:
        rng, wrap = species_hsv[sid]
        lo = np.array([rng["h_min"], rng["s_min"], rng["v_min"]], dtype=np.uint8)
        hi = np.array([rng["h_max"], rng["s_max"], rng["v_max"]], dtype=np.uint8)
        mask = cv2.inRange(hsv, lo, hi)
        if wrap:
            lo2 = np.array([wrap["h_min"], wrap["s_min"], wrap["v_min"]], dtype=np.uint8)
            hi2 = np.array([wrap["h_max"], wrap["s_max"], wrap["v_max"]], dtype=np.uint8)
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo2, hi2))
        claimed_mask = cv2.bitwise_or(claimed_mask, mask)
        eroded = cv2.erode(mask, kernel, iterations=1)
        n_lab, _, stats, ctrs = cv2.connectedComponentsWithStats(eroded, connectivity=8)
        for i in range(1, n_lab):
            area = stats[i, cv2.CC_STAT_AREA]
            if 5 <= area <= 500:
                centroids.append((float(ctrs[i, 0]), float(ctrs[i, 1]), sid))

    # Undifferentiated
    if 0 in species_hsv:
        rng, wrap = species_hsv[0]
        lo = np.array([rng["h_min"], rng["s_min"], rng["v_min"]], dtype=np.uint8)
        hi = np.array([rng["h_max"], rng["s_max"], rng["v_max"]], dtype=np.uint8)
        mask = cv2.inRange(hsv, lo, hi)
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(claimed_mask))
        eroded = cv2.erode(mask, kernel, iterations=1)
        n_lab, _, stats, ctrs = cv2.connectedComponentsWithStats(eroded, connectivity=8)
        for i in range(1, n_lab):
            area = stats[i, cv2.CC_STAT_AREA]
            if 5 <= area <= 500:
                centroids.append((float(ctrs[i, 0]), float(ctrs[i, 1]), 0))

    _component_cache[plate_id] = centroids
    return centroids


def nearest_dot_distance(x: float, y: float,
                          centroids: list[tuple[float, float, int]]
                          ) -> tuple[float, int]:
    """Return (distance_px, species_id) of nearest dot centroid."""
    if not centroids:
        return float("inf"), -1
    best_d = float("inf")
    best_sid = -1
    for cx, cy, sid in centroids:
        d = math.hypot(cx - x, cy - y)
        if d < best_d:
            best_d = d
            best_sid = sid
    return best_d, best_sid


# ---------------------------------------------------------------------------
# Image dimension / stats comparison
# ---------------------------------------------------------------------------

def image_stats(plate_id: str, is_dots: bool = True) -> dict:
    suffix = "_dots.jpg" if is_dots else ".jpg"
    p = IMAGES_DIR / f"{plate_id}{suffix}"
    if not p.exists():
        return {}
    bgr = cv2.imread(str(p))
    if bgr is None:
        return {}
    h, w = bgr.shape[:2]
    file_sz = p.stat().st_size
    # For dots image: mean hue of non-background pixels
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    flat = hsv.reshape(-1, 3)
    not_bg = ~((flat[:, 1] < 30) & (flat[:, 2] > 200))
    coloured = flat[not_bg]
    n_coloured = len(coloured)
    return dict(width=w, height=h, file_bytes=file_sz,
                n_coloured_px=n_coloured,
                mean_hue=float(coloured[:, 0].mean()) if n_coloured > 0 else -1,
                mean_sat=float(coloured[:, 1].mean()) if n_coloured > 0 else -1,
                mean_val=float(coloured[:, 2].mean()) if n_coloured > 0 else -1)


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------

def run_audit(records: list[dict], species_hsv: dict,
              label: str = "") -> list[dict]:
    """
    For each record, determine dot colour at stored position and compare with
    database species label.  Returns enriched record list.
    """
    total = len(records)
    for i, rec in enumerate(records):
        if i % 2000 == 0:
            print(f"  [{label}] {i}/{total} ...")
        plate_id = rec["plate_id"]
        hsv_img = get_dots_hsv(plate_id)
        if hsv_img is None:
            rec["dot_colour"]    = "no_image"
            rec["dot_sp_id"]     = -1
            rec["dot_counts"]    = {}
            rec["centroid_dist"] = -1
            rec["nearest_sp"]    = -1
            continue

        colour, dot_sid, counts = determine_dot_colour(
            hsv_img, rec["x_px"], rec["y_px"], species_hsv)
        rec["dot_colour"]  = colour
        rec["dot_sp_id"]   = dot_sid
        rec["dot_counts"]  = counts

        # db_species_id: for validation records this comes from human_cls (0=white→sp1, 1=dark→sp2)
        # for training records it's already in db_species_id
        db_sid = rec.get("db_species_id",
                         (1 if rec["human_cls"] == 0 else 2))
        rec["db_species_id"] = db_sid

        # Label match?
        if colour == "none" or colour == "no_image":
            rec["label_match"] = "no_dot"
        elif colour == "mixed":
            rec["label_match"] = "mixed"
        elif dot_sid == db_sid:
            rec["label_match"] = "match"
        else:
            rec["label_match"] = "mismatch"

        # Positional fidelity
        centroids = get_dot_centroids(plate_id, species_hsv)
        dist, near_sid = nearest_dot_distance(rec["x_px"], rec["y_px"], centroids)
        rec["centroid_dist"] = round(dist, 2)
        rec["nearest_sp"]    = near_sid

    return records


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def pct(n, total):
    return f"{100*n/total:.1f}%" if total else "n/a"


def report_summary(all_records: list[dict], pred_records: list[dict],
                   lines: list[str]):

    def add(s=""):
        lines.append(s)
        print(s)

    total = len(all_records)
    add("=" * 70)
    add("DOT-COLOUR vs DATABASE LABEL AUDIT")
    add("=" * 70)

    # Overall mismatch
    matches    = [r for r in all_records if r["label_match"] == "match"]
    mismatches = [r for r in all_records if r["label_match"] == "mismatch"]
    no_dot     = [r for r in all_records if r["label_match"] == "no_dot"]
    mixed      = [r for r in all_records if r["label_match"] == "mixed"]

    add(f"\nAll validation dots: {total}")
    add(f"  Label match:      {len(matches):>6}  ({pct(len(matches),total)})")
    add(f"  Mismatch:         {len(mismatches):>6}  ({pct(len(mismatches),total)})")
    add(f"  No dot found:     {len(no_dot):>6}  ({pct(len(no_dot),total)})")
    add(f"  Mixed colours:    {len(mixed):>6}  ({pct(len(mixed),total)})")

    # Per plate
    add("\nPer plate (validation):")
    add(f"  {'Plate':<10} {'Total':>7} {'Match':>7} {'Mismatch':>9} {'NoDot':>7} {'Mixed':>7}")
    add("  " + "-" * 55)
    plates = sorted({r["plate_id"] for r in all_records})
    for plate in plates:
        sub = [r for r in all_records if r["plate_id"] == plate]
        m   = sum(1 for r in sub if r["label_match"] == "match")
        mm  = sum(1 for r in sub if r["label_match"] == "mismatch")
        nd  = sum(1 for r in sub if r["label_match"] == "no_dot")
        mx  = sum(1 for r in sub if r["label_match"] == "mixed")
        add(f"  {plate:<10} {len(sub):>7} {m:>7} {mm:>9} {nd:>7} {mx:>7}")

    # Mismatch breakdown by model agreement/disagreement
    add("\nMismatch rates split by model verdict:")
    agree    = [r for r in pred_records if r["human_cls"] == r["model_cls"]]
    disagree = [r for r in pred_records if r["human_cls"] != r["model_cls"]]
    wad = [r for r in disagree if r["human_cls"] == 0]   # human=white, model=dark
    daw = [r for r in disagree if r["human_cls"] == 1]   # human=dark, model=white

    for group, name in [(agree,"Agreements"), (disagree,"All disagreements"),
                        (wad,"Disagr: human=white, model=dark"),
                        (daw,"Disagr: human=dark,  model=white")]:
        gm  = sum(1 for r in group if r["label_match"] == "match")
        gmm = sum(1 for r in group if r["label_match"] == "mismatch")
        gnd = sum(1 for r in group if r["label_match"] == "no_dot")
        gmx = sum(1 for r in group if r["label_match"] == "mixed")
        add(f"\n  {name} (n={len(group)}):")
        add(f"    match={gm} ({pct(gm,len(group))})  "
            f"mismatch={gmm} ({pct(gmm,len(group))})  "
            f"no_dot={gnd} ({pct(gnd,len(group))})  "
            f"mixed={gmx} ({pct(gmx,len(group))})")

    # Mismatch per plate for each disagreement direction (focus on 1B17N)
    add("\nPer plate: human=white,model=dark disagreements vs dot-colour mismatch:")
    add(f"  {'Plate':<10} {'n_wad':>7} {'wad_mismatch':>13} {'wad_mismatch%':>14}")
    add("  " + "-" * 50)
    for plate in sorted({r["plate_id"] for r in pred_records}):
        sub_wad = [r for r in wad if r["plate_id"] == plate]
        mm_wad  = [r for r in sub_wad if r["label_match"] == "mismatch"]
        add(f"  {plate:<10} {len(sub_wad):>7} {len(mm_wad):>13} {pct(len(mm_wad),len(sub_wad)):>14}")


def report_positional(all_records: list[dict], lines: list[str]):

    def add(s=""):
        lines.append(s)
        print(s)

    add("\n" + "=" * 70)
    add("POSITIONAL FIDELITY  (distance from stored centroid to nearest dot)")
    add("=" * 70)

    dists = [r["centroid_dist"] for r in all_records if r["centroid_dist"] >= 0]
    if not dists:
        add("  No distance data.")
        return

    dists_arr = np.array(dists)
    add(f"\n  n = {len(dists_arr)}")
    add(f"  Median distance:    {np.median(dists_arr):.1f} px")
    add(f"  Mean distance:      {np.mean(dists_arr):.1f} px")
    add(f"  90th pct:           {np.percentile(dists_arr, 90):.1f} px")
    add(f"  95th pct:           {np.percentile(dists_arr, 95):.1f} px")
    add(f"  99th pct:           {np.percentile(dists_arr, 99):.1f} px")
    add(f"  Max:                {dists_arr.max():.1f} px")

    # Fraction within various thresholds
    for thresh in [5, 10, 15, 20, 30]:
        n = np.sum(dists_arr <= thresh)
        add(f"  Within {thresh:>2} px:        {n:>6}  ({pct(n, len(dists_arr))})")

    # By plate
    add("\n  Per plate (median dist px):")
    for plate in sorted({r["plate_id"] for r in all_records}):
        sub_d = [r["centroid_dist"] for r in all_records
                 if r["plate_id"] == plate and r["centroid_dist"] >= 0]
        if sub_d:
            add(f"    {plate:<10}  n={len(sub_d):>5}  "
                f"median={np.median(sub_d):.1f}  "
                f"p90={np.percentile(sub_d, 90):.1f}  "
                f"max={np.max(sub_d):.1f}")

    # Dots whose nearest dot is the wrong species
    wrong_near = [r for r in all_records
                  if r["nearest_sp"] != -1
                  and r["nearest_sp"] != r["db_species_id"]
                  and r["centroid_dist"] >= 0]
    add(f"\n  Stored position nearest to WRONG-species dot: "
        f"{len(wrong_near)} / {len(dists_arr)} "
        f"({pct(len(wrong_near), len(dists_arr))})")

    # By plate for wrong-nearest
    for plate in sorted({r["plate_id"] for r in all_records}):
        sub = [r for r in all_records if r["plate_id"] == plate
               and r["centroid_dist"] >= 0]
        wn  = [r for r in sub if r["nearest_sp"] != -1
               and r["nearest_sp"] != r["db_species_id"]]
        if sub:
            add(f"    {plate:<10}  wrong-nearest: {len(wn):>5} / {len(sub):>5}  "
                f"({pct(len(wn), len(sub))})")


def report_1B17N_vs_others(pred_records: list[dict], lines: list[str]):

    def add(s=""):
        lines.append(s)
        print(s)

    add("\n" + "=" * 70)
    add("PLATE 1B17N vs OTHERS — IMAGE STATS")
    add("=" * 70)

    all_plates = ["1B010N", "1B08N", "1B17N"]
    for plate in all_plates:
        st = image_stats(plate, is_dots=True)
        add(f"\n  {plate}_dots.jpg:")
        if st:
            add(f"    Dimensions:       {st['width']} x {st['height']}")
            add(f"    File size (KB):   {st['file_bytes']//1024}")
            add(f"    Coloured px:      {st['n_coloured_px']}")
            add(f"    Mean hue (HSV):   {st['mean_hue']:.1f}")
            add(f"    Mean sat (HSV):   {st['mean_sat']:.1f}")
            add(f"    Mean val (HSV):   {st['mean_val']:.1f}")
        else:
            add("    (file not found)")

    # Count of each dot colour by plate
    add("\n  Dot colour distribution (from classification of coloured pixels):")
    for plate in all_plates:
        dots_hsv_img = get_dots_hsv(plate)
        if dots_hsv_img is None:
            add(f"    {plate}: no image"); continue

        # Load and count
        p = IMAGES_DIR / f"{plate}_dots.jpg"
        bgr = cv2.imread(str(p))
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h_flat = hsv.reshape(-1, 3)
        # Non-background pixels
        not_bg = ~((h_flat[:, 1] < 30) & (h_flat[:, 2] > 200))
        col = h_flat[not_bg]
        n_tot = len(col)
        # Count by hue ranges for red/green/black
        red = np.sum(((col[:,0] <= 10) | (col[:,0] >= 170)) & (col[:,1] >= 100))
        grn = np.sum((col[:,0] >= 40) & (col[:,0] <= 90) & (col[:,1] >= 80))
        blk = np.sum(col[:,2] < 100)
        add(f"    {plate}: total_col_px={n_tot}  red={red} ({pct(red,n_tot)})  "
            f"green={grn} ({pct(grn,n_tot)})  black={blk} ({pct(blk,n_tot)})")

    # 1B17N per-dot species from components vs database
    add("\n  1B17N — components found by dot_importer logic (species counts):")
    p17 = IMAGES_DIR / "1B17N_dots.jpg"
    if p17.exists():
        bgr17 = cv2.imread(str(p17))
        hsv17 = cv2.cvtColor(bgr17, cv2.COLOR_BGR2HSV)
        with open(SETTINGS) as fh:
            cfg = json.load(fh)
        sp_list = cfg["species"]
        # Re-run find_dots logic quickly
        named = [s for s in sp_list if not s.get("is_undifferentiated") and s.get("dot_color_hsv")]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        claimed = np.zeros(hsv17.shape[:2], dtype=np.uint8)
        for sp in named:
            rng = sp["dot_color_hsv"]
            wrap = sp.get("dot_color_hsv_wrap")
            lo = np.array([rng["h_min"], rng["s_min"], rng["v_min"]], dtype=np.uint8)
            hi = np.array([rng["h_max"], rng["s_max"], rng["v_max"]], dtype=np.uint8)
            mask = cv2.inRange(hsv17, lo, hi)
            if wrap:
                lo2 = np.array([wrap["h_min"], wrap["s_min"], wrap["v_min"]], dtype=np.uint8)
                hi2 = np.array([wrap["h_max"], wrap["s_max"], wrap["v_max"]], dtype=np.uint8)
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv17, lo2, hi2))
            claimed = cv2.bitwise_or(claimed, mask)
            eroded = cv2.erode(mask, kernel, iterations=1)
            n_lab, _, stats, _ = cv2.connectedComponentsWithStats(eroded, connectivity=8)
            cnt = sum(1 for i in range(1, n_lab)
                      if 5 <= stats[i, cv2.CC_STAT_AREA] <= 500)
            add(f"    sp_id={sp['id']} ({sp['name']}): {cnt} components")

    # Compare against 1B17N database counts
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.execute("SELECT a.species_id, COUNT(*) FROM annotations a "
                "JOIN images i ON a.image_id=i.id WHERE i.plate_id='1B17N' "
                "AND a.species_id IS NOT NULL GROUP BY a.species_id")
    add("  1B17N — database species counts:")
    for sid, cnt in cur.fetchall():
        add(f"    species_id={sid}: {cnt}")
    conn.close()


def report_training(train_records: list[dict], lines: list[str]):

    def add(s=""):
        lines.append(s)
        print(s)

    add("\n" + "=" * 70)
    add("TRAINING PLATE SPOT CHECK")
    add("=" * 70)

    plates = sorted({r["plate_id"] for r in train_records})
    for plate in plates:
        sub = [r for r in train_records if r["plate_id"] == plate]
        m   = sum(1 for r in sub if r["label_match"] == "match")
        mm  = sum(1 for r in sub if r["label_match"] == "mismatch")
        nd  = sum(1 for r in sub if r["label_match"] == "no_dot")
        mx  = sum(1 for r in sub if r["label_match"] == "mixed")
        dists = [r["centroid_dist"] for r in sub if r["centroid_dist"] >= 0]
        med_d = np.median(dists) if dists else -1
        add(f"\n  {plate} (n={len(sub)}):")
        add(f"    match={m} ({pct(m,len(sub))})  mismatch={mm} ({pct(mm,len(sub))})  "
            f"no_dot={nd}  mixed={mx}")
        add(f"    centroid dist: median={med_d:.1f} px")


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

def write_audit_csv(records: list[dict], path: Path):
    fieldnames = ["ann_id","plate_id","x_px","y_px",
                  "db_species_id","human_cls","model_cls","model_conf",
                  "dot_colour","dot_sp_id","label_match",
                  "centroid_dist","nearest_sp"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for rec in records:
            row = {k: rec.get(k, "") for k in fieldnames}
            w.writerow(row)
    print(f"  Audit CSV written: {path}  ({len(records)} rows)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    print("Loading species HSV ranges from settings.json ...")
    species_hsv = load_species_hsv(SETTINGS)
    for sid, (rng, wrap) in species_hsv.items():
        print(f"  species {sid}: H={rng['h_min']}-{rng['h_max']}  "
              f"S={rng['s_min']}-{rng['s_max']}  V={rng['v_min']}-{rng['v_max']}"
              + (f"  +wrap H={wrap['h_min']}-{wrap['h_max']}" if wrap else ""))

    print("\nLoading all_predictions.csv ...")
    pred_records = load_all_predictions()
    print(f"  {len(pred_records)} validation predictions loaded")

    # Tag with db_species_id  (human_cls 0=white→sp1=1, 1=dark→sp2=2)
    for r in pred_records:
        r["db_species_id"] = 1 if r["human_cls"] == 0 else 2

    print("\nRunning dot-colour audit on validation plates ...")
    pred_records = run_audit(pred_records, species_hsv, "val")

    print("\nLoading training plate annotations ...")
    train_records = load_training_annotations(TRAINING_PLATES)
    print(f"  {len(train_records)} training annotations loaded")

    print("\nRunning dot-colour audit on training plates ...")
    train_records = run_audit(train_records, species_hsv, "train")

    all_val = pred_records   # for reporting

    # Collect report lines
    lines: list[str] = []
    report_summary(all_val, pred_records, lines)
    report_positional(all_val, lines)
    report_1B17N_vs_others(pred_records, lines)
    report_training(train_records, lines)

    # Also append training positional
    lines.append("\nTraining plate positional fidelity:")
    report_positional(train_records, lines)

    # Write summary
    summary_path = OUT_DIR / "dot_audit_summary.txt"
    with open(summary_path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"\nSummary written: {summary_path}")

    # Write full audit CSV (validation + training combined)
    all_records = pred_records + train_records
    audit_csv = OUT_DIR / "dot_colour_audit.csv"
    write_audit_csv(all_records, audit_csv)
    print("Done.")


if __name__ == "__main__":
    main()
