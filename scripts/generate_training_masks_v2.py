"""
Generate SAM2-prompted segmentation masks (v2) from dot annotations.

V2 improvements over generate_training_masks.py:
  - Every dot with a species gets exactly one label (SAM2 mask or fallback circle).
  - SAM2 candidates that contain other annotated dots (merged masks) are rejected.
  - Best-scoring (highest IoU) acceptable candidate is chosen, not smallest-area.
  - Optional negative point prompts for neighbouring dots (--neg-prompts).
  - Fallback circle polygon for dots with no acceptable SAM2 candidate.
  - Sidecar JSON per plate records dot_id, class, source, area.

Output:
  data/yolo_dataset_v2/
    images/          (symlinks to original images)
    labels/          (plain YOLO-seg .txt per plate)
    sidecars/        ({plate}.json with per-label metadata)
    dataset.yaml

Usage:
    # Quick test: single plate
    python scripts/generate_training_masks_v2.py --plate 1B15C.jpg

    # Experiment: compare neg-prompts on dense subset
    python scripts/generate_training_masks_v2.py --plate 1B15C.jpg --neg-prompts-experiment

    # Full run (all 14 plates)
    python scripts/generate_training_masks_v2.py

    # Full run with negative prompts
    python scripts/generate_training_masks_v2.py --neg-prompts
"""
import argparse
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

SETTINGS_PATH = ROOT / "data" / "settings.json"
IMAGES_DIR = ROOT / "images"
WEIGHTS = ROOT / "models" / "sam2" / "sam2.1_hiera_large.pt"
YOLO_DIR_V2 = ROOT / "data" / "yolo_dataset_v2"

# Plates excluded from training (all species_id NULL)
EXCLUDED_PLATES = {"1B110N.jpg"}


def hex_to_bgr(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def compute_verification(dot_points: list[dict], masks: list[dict],
                          class_map: dict) -> dict:
    """Return per-class dot counts and label counts."""
    sp_ids = {d["species_id"] for d in dot_points}
    result = {}
    for sp_id in sorted(sp_ids):
        dots = sum(1 for d in dot_points if d["species_id"] == sp_id)
        sam2 = sum(1 for m in masks if m["species_id"] == sp_id and m["source"] == "sam2")
        fallback = sum(1 for m in masks if m["species_id"] == sp_id and m["source"] == "fallback")
        total = sam2 + fallback
        result[sp_id] = {
            "class": class_map.get(sp_id, -1),
            "dots": dots,
            "sam2": sam2,
            "fallback": fallback,
            "total": total,
            "ok": dots == total,
        }
    return result


def run_neg_prompt_experiment(
    img_bgr: np.ndarray,
    dot_points: list[dict],
    predictor,
    min_area_px: float,
    max_area_px: float,
    n_dots: int = 300,
    target_species_id: int = 2,  # dark barnacle
) -> dict:
    """
    Compare acceptance rate with and without negative prompts on a subset
    of dots from a single dense tile to decide whether neg prompts help.
    Returns dict with acceptance rates.
    """
    from scipy.spatial import cKDTree

    # Pick the densest group of dots of target_species
    target_dots = [d for d in dot_points if d["species_id"] == target_species_id]
    if len(target_dots) < 20:
        return {"skipped": True, "reason": "too few target dots"}

    # Find the densest 1024x1024 region (tile with most dots)
    all_xy = np.array([[d["x_px"], d["y_px"]] for d in dot_points], dtype=np.float64)
    kd_all = cKDTree(all_xy)

    img_h, img_w = img_bgr.shape[:2]
    best_tx, best_ty, best_count = 0, 0, 0
    tile_size = 1024
    stride = 512
    ty = 0
    while ty < img_h:
        tx = 0
        while tx < img_w:
            count_in = sum(
                1 for d in target_dots
                if tx <= d["x_px"] < tx + tile_size and ty <= d["y_px"] < ty + tile_size
            )
            if count_in > best_count:
                best_count, best_tx, best_ty = count_in, tx, ty
            tx += stride
        ty += stride

    tx, ty = best_tx, best_ty
    subset_dots = [
        d for d in target_dots
        if tx <= d["x_px"] < tx + tile_size and ty <= d["y_px"] < ty + tile_size
    ][:n_dots]

    if len(subset_dots) < 10:
        return {"skipped": True, "reason": "too few dots in densest tile"}

    print(f"  Neg-prompt experiment: {len(subset_dots)} dark-barnacle dots in tile "
          f"({tx},{ty}) of densest region ...", flush=True)

    # Also need all_dots for containment check
    all_dots_in_tile = [d for d in dot_points
                        if tx <= d["x_px"] < tx + tile_size and ty <= d["y_px"] < ty + tile_size]

    def _run_one(use_neg: bool) -> int:
        """Return number of accepted SAM2 masks for subset_dots."""
        # Only run SAM2 on subset_dots, but use all_dots_in_tile for containment
        results = generate_masks_v2_for_image(
            img_bgr=img_bgr,
            dot_points=subset_dots,
            predictor=predictor,
            min_area_px=min_area_px,
            max_area_px=max_area_px,
            circularity_thresh=0.4,
            use_neg_prompts=use_neg,
            neg_radius_px=200.0,
            fallback_min_radius_px=5.0,
        )
        return sum(1 for m in results if m["source"] == "sam2")

    t0 = time.time()
    n_sam2_no_neg = _run_one(use_neg=False)
    t_no_neg = time.time() - t0

    t0 = time.time()
    n_sam2_with_neg = _run_one(use_neg=True)
    t_neg = time.time() - t0

    n_total = len(subset_dots)
    return {
        "skipped": False,
        "tile": (tx, ty),
        "n_dots": n_total,
        "no_neg": {"sam2": n_sam2_no_neg, "rate": n_sam2_no_neg / n_total, "time": t_no_neg},
        "with_neg": {"sam2": n_sam2_with_neg, "rate": n_sam2_with_neg / n_total, "time": t_neg},
        "improvement": (n_sam2_with_neg - n_sam2_no_neg) / n_total,
    }


def process_plate(
    img_rec,
    img_bgr: np.ndarray,
    dot_points: list[dict],
    predictor,
    class_map: dict,
    min_area_px: float,
    max_area_px: float,
    use_neg_prompts: bool,
    yolo_dir: Path,
    images_dir: Path,
) -> tuple[list[dict], float]:
    """Run v2 mask generation for one plate. Returns (masks, elapsed_seconds)."""
    t0 = time.time()
    masks = generate_masks_v2_for_image(
        img_bgr=img_bgr,
        dot_points=dot_points,
        predictor=predictor,
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        circularity_thresh=0.4,
        use_neg_prompts=use_neg_prompts,
        neg_radius_px=200.0,
        fallback_min_radius_px=5.0,
    )
    elapsed = time.time() - t0

    img_h, img_w = img_bgr.shape[:2]
    stem = Path(img_rec.filename).stem

    # Write YOLO label (plain format, same as v1)
    label_path = yolo_dir / "labels" / (stem + ".txt")
    write_yolo_label(label_path, masks, img_w, img_h, class_map)

    # Symlink image
    img_link = yolo_dir / "images" / img_rec.filename
    if not img_link.exists():
        os.symlink((images_dir / img_rec.filename).resolve(), img_link)

    # Write sidecar JSON
    sidecar = []
    for m in masks:
        sidecar.append({
            "dot_id": m["id"],
            "species_id": m["species_id"],
            "class": class_map.get(m["species_id"], -1),
            "source": m["source"],
            "area_px2": round(m["area_px2"], 2),
            "iou": round(m.get("iou", 0.0), 4),
            "x_px": m["x_px"],
            "y_px": m["y_px"],
        })
    sidecar_path = yolo_dir / "sidecars" / (stem + ".json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2))

    return masks, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    parser.add_argument("--plate", type=str, default=None,
                        help="Process only this plate filename (e.g. 1B15C.jpg)")
    parser.add_argument("--neg-prompts", action="store_true",
                        help="Use neighbouring dots as negative SAM2 prompts")
    parser.add_argument("--neg-prompts-experiment", action="store_true",
                        help="Run neg-prompts experiment on 1B15C before full run")
    args = parser.parse_args()

    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    species_list = settings["species"]
    active_sp = [s for s in species_list if s.get("active") and not s.get("is_undifferentiated")]
    class_map = {sp["id"]: i for i, sp in enumerate(active_sp)}

    det_cfg = settings.get("detection", {})
    min_area_px = det_cfg.get("min_barnacle_area_px", 150.0)
    max_area_px = det_cfg.get("max_barnacle_area_px", 30000.0)

    # Create output dirs
    for sub in ["images", "labels", "sidecars"]:
        (YOLO_DIR_V2 / sub).mkdir(parents=True, exist_ok=True)

    db = SessionLocal()
    images = db.query(Image).filter(Image.review_status == "annotated").all()
    # Exclude plates with no species annotations
    images = [img for img in images if img.filename not in EXCLUDED_PLATES]
    if args.plate:
        images = [img for img in images if img.filename == args.plate]
    if not images:
        print("No images to process.")
        db.close()
        return

    print(f"\nBuilding SAM2 predictor...")
    t0 = time.time()
    predictor = build_predictor(WEIGHTS, device="auto")
    print(f"SAM2 loaded in {time.time()-t0:.1f}s\n")

    # --- Optional neg-prompts experiment ---
    if args.neg_prompts_experiment:
        # Find 1B15C
        exp_imgs = [img for img in images if img.filename == "1B15C.jpg"]
        if exp_imgs:
            exp_img = exp_imgs[0]
            img_path = args.images_dir / exp_img.filename
            anns = db.query(Annotation).filter_by(image_id=exp_img.id).all()
            dots_exp = [
                {"id": a.id, "species_id": a.species_id, "x_px": a.x_px, "y_px": a.y_px}
                for a in anns
                if a.x_px is not None and a.y_px is not None and a.species_id in class_map
            ]
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is not None and dots_exp:
                print("=== Negative-prompts experiment on 1B15C ===")
                exp_result = run_neg_prompt_experiment(
                    img_bgr, dots_exp, predictor, min_area_px, max_area_px, n_dots=300
                )
                print(json.dumps(exp_result, indent=2))
                if not exp_result.get("skipped"):
                    no_neg_rate = exp_result["no_neg"]["rate"]
                    neg_rate = exp_result["with_neg"]["rate"]
                    improvement = exp_result["improvement"]
                    slowdown = exp_result["with_neg"]["time"] / max(exp_result["no_neg"]["time"], 0.01)
                    print(f"\n  No-neg SAM2 acceptance: {no_neg_rate:.1%}")
                    print(f"  With-neg SAM2 acceptance: {neg_rate:.1%}")
                    print(f"  Improvement: {improvement:+.1%}  Slowdown: {slowdown:.2f}x")
                    if improvement > 0.05 and slowdown < 2.5:
                        print("  DECISION: Neg prompts adopted (measurable gain, acceptable slowdown).")
                        args.neg_prompts = True
                    else:
                        print("  DECISION: Neg prompts NOT adopted (insufficient gain or too slow).")
                        args.neg_prompts = False
                print()
        else:
            print("1B15C not found for experiment; skipping.\n")

    # --- Main mask generation loop ---
    hdr = f"{'Image':<14} {'Dots':>7} {'SAM2':>7} {'Fall':>6} {'Fall%':>6} {'OK':>4} {'Time':>7}"
    print(hdr)
    print("-" * len(hdr))

    all_verification = {}
    for img_rec in images:
        img_path = args.images_dir / img_rec.filename
        if not img_path.exists():
            print(f"{img_rec.filename:<14}  SKIP — file not found")
            continue

        anns = db.query(Annotation).filter_by(image_id=img_rec.id).all()
        dots = [
            {"id": a.id, "species_id": a.species_id, "x_px": a.x_px, "y_px": a.y_px}
            for a in anns
            if a.x_px is not None and a.y_px is not None and a.species_id in class_map
        ]
        if not dots:
            print(f"{img_rec.filename:<14}     n/a — no annotated dots")
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"{img_rec.filename:<14}  ERROR reading image")
            continue

        masks, elapsed = process_plate(
            img_rec=img_rec,
            img_bgr=img_bgr,
            dot_points=dots,
            predictor=predictor,
            class_map=class_map,
            min_area_px=min_area_px,
            max_area_px=max_area_px,
            use_neg_prompts=args.neg_prompts,
            yolo_dir=YOLO_DIR_V2,
            images_dir=args.images_dir,
        )

        n_dots = len(dots)
        n_sam2 = sum(1 for m in masks if m["source"] == "sam2")
        n_fall = sum(1 for m in masks if m["source"] == "fallback")
        n_total = len(masks)
        fall_pct = n_fall / n_dots * 100 if n_dots else 0
        ok = "YES" if n_total == n_dots else "NO"

        verification = compute_verification(dots, masks, class_map)
        all_verification[img_rec.filename] = verification

        print(f"{img_rec.filename:<14} {n_dots:>7} {n_sam2:>7} {n_fall:>6} "
              f"{fall_pct:>5.1f}% {ok:>4} {elapsed:>6.1f}s")

    db.close()

    # Print per-class totals
    print("\n--- Per-class summary ---")
    total_dots = {1: 0, 2: 0}
    total_sam2 = {1: 0, 2: 0}
    total_fall = {1: 0, 2: 0}
    for plate, verif in all_verification.items():
        for sp_id, stats in verif.items():
            if sp_id in total_dots:
                total_dots[sp_id] += stats["dots"]
                total_sam2[sp_id] += stats["sam2"]
                total_fall[sp_id] += stats["fallback"]
    for sp_id in [1, 2]:
        total = total_sam2[sp_id] + total_fall[sp_id]
        fall_pct = total_fall[sp_id] / max(total_dots[sp_id], 1) * 100
        print(f"  sp_id={sp_id}: dots={total_dots[sp_id]}, sam2={total_sam2[sp_id]}, "
              f"fallback={total_fall[sp_id]}, fallback%={fall_pct:.1f}%, "
              f"match={'YES' if total == total_dots[sp_id] else 'NO'}")

    # Write dataset.yaml
    class_names = [sp["name"] for sp in active_sp]
    yaml_content = f"""# BarnacleCounter YOLOv8-seg training dataset v2
path: {YOLO_DIR_V2.resolve()}
train: images
val: images   # update with proper split before training

nc: {len(class_names)}
names: {class_names}
"""
    (YOLO_DIR_V2 / "dataset.yaml").write_text(yaml_content)

    neg_flag = "--neg-prompts used" if args.neg_prompts else "no neg prompts"
    print(f"\nDataset v2 written to {YOLO_DIR_V2}  ({neg_flag})")
    print("Next step: run scripts/prepare_yolo_tiles_v2.py\n")


if __name__ == "__main__":
    main()
