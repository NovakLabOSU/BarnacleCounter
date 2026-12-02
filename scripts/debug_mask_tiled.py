"""
Debug: show all 3 SAM2 candidates per dot in the tiled approach.
Helps diagnose why masks are being rejected.
"""
import json
import sys
import time
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import math

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from code.data.database import Annotation, Image, SessionLocal
from code.ml.mask_generator import build_predictor, _mask_to_contour

SETTINGS_PATH = ROOT / "data" / "settings.json"
IMAGES_DIR = ROOT / "images"
WEIGHTS = ROOT / "models" / "sam2" / "sam2.1_hiera_large.pt"


def main():
    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    species_list = settings["species"]
    active_sp = [s for s in species_list if s.get("active") and not s.get("is_undifferentiated")]
    class_map = {sp["id"]: i for i, sp in enumerate(active_sp)}

    db = SessionLocal()
    img_rec = db.query(Image).filter(Image.filename == "1B14N.jpg").first()
    anns = db.query(Annotation).filter_by(image_id=img_rec.id).limit(10).all()
    db.close()

    dots = [
        {"species_id": a.species_id, "x_px": a.x_px, "y_px": a.y_px}
        for a in anns if a.x_px is not None and a.y_px is not None
        and a.species_id in class_map
    ][:10]

    img_bgr = cv2.imread(str(IMAGES_DIR / "1B14N.jpg"))
    img_h, img_w = img_bgr.shape[:2]
    print(f"Image: {img_w}×{img_h}")
    print(f"Testing {len(dots)} dots\n")

    t0 = time.time()
    predictor = build_predictor(WEIGHTS, device="auto")
    print(f"Predictor loaded in {time.time()-t0:.1f}s\n")

    tile_size = 1024
    tile_stride = 512
    min_area = 800.0
    max_area = 30000.0
    circ_thresh = 0.4

    # Build tile grid
    tiles = []
    ty = 0
    while ty < img_h:
        tx = 0
        while tx < img_w:
            tiles.append((tx, ty))
            tx += tile_stride
        ty += tile_stride
    print(f"Total tiles in grid: {len(tiles)}")

    # Assign dots to tiles
    def assign(dot_x, dot_y):
        half = tile_size / 2
        best_i, best_d = 0, float("inf")
        for i, (tx, ty) in enumerate(tiles):
            d = (dot_x - (tx + half))**2 + (dot_y - (ty + half))**2
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    tile_groups = defaultdict(list)
    for dot in dots:
        tidx = assign(dot["x_px"], dot["y_px"])
        tile_groups[tidx].append(dot)

    print(f"Dots map to {len(tile_groups)} unique tiles\n")

    hdr = f"{'dot':>4}  {'cand':>5}  {'area_px2':>10}  {'circ':>6}  {'iou':>5}  {'in_range?':>12}  {'pass_circ?':>10}"
    print(hdr)
    print("-" * len(hdr))

    dot_idx = 0
    for tidx, tdots in tile_groups.items():
        tx, ty = tiles[tidx]
        x1 = min(tx + tile_size, img_w)
        y1 = min(ty + tile_size, img_h)
        tile_bgr = img_bgr[ty:y1, tx:x1]

        if tile_bgr.shape[0] < tile_size or tile_bgr.shape[1] < tile_size:
            pad = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            pad[:tile_bgr.shape[0], :tile_bgr.shape[1]] = tile_bgr
            tile_bgr = pad

        tile_rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
        t1 = time.time()
        predictor.set_image(tile_rgb)
        print(f"\n[Tile {tidx} origin=({tx},{ty})]  set_image: {time.time()-t1:.2f}s  {len(tdots)} dots:")

        for dot in tdots:
            lx = max(0.0, min(float(tile_size-1), dot["x_px"] - tx))
            ly = max(0.0, min(float(tile_size-1), dot["y_px"] - ty))
            pts = np.array([[lx, ly]], dtype=np.float32)
            lbls = np.array([1], dtype=np.int32)

            t2 = time.time()
            masks, iou_preds, _ = predictor.predict(pts, lbls, multimask_output=True)
            pred_ms = (time.time()-t2)*1000

            for k in range(3):
                cont = _mask_to_contour(masks[k])
                if cont is None or len(cont) < 3:
                    print(f"{dot_idx:>4}  mask_{k}  {'(no contour)':>22}")
                    continue
                area = float(cv2.contourArea(cont))
                peri = cv2.arcLength(cont, True)
                circ = 4*math.pi*area/(peri*peri) if peri > 0 else 0.0
                in_range = min_area <= area <= max_area
                pass_circ = circ >= circ_thresh
                marker = "  <-- KEEP" if (in_range and pass_circ) else ""
                print(f"{dot_idx:>4}  mask_{k}  {area:>10.0f}  {circ:>6.2f}  {float(iou_preds[k]):>5.2f}  "
                      f"{'YES' if in_range else '-':>12}  {'YES' if pass_circ else '-':>10}{marker}")

            print(f"       predict: {pred_ms:.0f}ms  local_pt=({lx:.0f},{ly:.0f})")
            dot_idx += 1


if __name__ == "__main__":
    main()
