"""Debug SAM2 mask quality for center-plate barnacles."""
import json
import sys
import time
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from code.data.database import Annotation, Image, SessionLocal
from code.ml.mask_generator import build_predictor, _mask_to_contour

WEIGHTS = ROOT / "models" / "sam2" / "sam2.1_hiera_large.pt"
IMAGES_DIR = ROOT / "images"


def main():
    db = SessionLocal()
    img_rec = db.query(Image).filter(Image.filename == "1B14N.jpg").first()
    anns = db.query(Annotation).filter_by(image_id=img_rec.id).all()
    # center-plate dots
    dots = [
        {"species_id": a.species_id, "x_px": a.x_px, "y_px": a.y_px}
        for a in anns
        if a.y_px and 1600 < a.y_px < 2000
        and a.x_px and 1500 < a.x_px < 4000
    ][:10]
    db.close()

    print(f"Testing {len(dots)} CENTER-PLATE dots\n")

    img_bgr = cv2.imread(str(IMAGES_DIR / "1B14N.jpg"))
    img_h, img_w = img_bgr.shape[:2]

    predictor = build_predictor(WEIGHTS, device="auto")
    print("SAM2 loaded\n")

    tile_size = 1024
    tile_stride = 512

    tiles = []
    ty = 0
    while ty < img_h:
        tx = 0
        while tx < img_w:
            tiles.append((tx, ty))
            tx += tile_stride
        ty += tile_stride

    def assign(dx, dy):
        half = tile_size / 2
        best_i, best_d = 0, float("inf")
        for i, (ttx, tty) in enumerate(tiles):
            d = (dx-(ttx+half))**2 + (dy-(tty+half))**2
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    from collections import defaultdict
    tile_groups = defaultdict(list)
    for dot in dots:
        tidx = assign(dot["x_px"], dot["y_px"])
        tile_groups[tidx].append(dot)

    hdr = f"{'dot':>4}  {'cand':>5}  {'area_px2':>10}  {'circ':>6}  {'iou':>5}  note"
    print(hdr)
    print("-"*60)

    dot_idx = 0
    for tidx, tdots in tile_groups.items():
        tx, ty = tiles[tidx]
        x1, y1 = min(tx+tile_size, img_w), min(ty+tile_size, img_h)
        tile_bgr = img_bgr[ty:y1, tx:x1]
        if tile_bgr.shape[0] < tile_size or tile_bgr.shape[1] < tile_size:
            pad = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            pad[:tile_bgr.shape[0], :tile_bgr.shape[1]] = tile_bgr
            tile_bgr = pad

        predictor.set_image(cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB))
        print(f"\n[Tile origin=({tx},{ty})]  {len(tdots)} dot(s):")

        for dot in tdots:
            lx = max(0.0, min(float(tile_size-1), dot["x_px"]-tx))
            ly = max(0.0, min(float(tile_size-1), dot["y_px"]-ty))
            pts = np.array([[lx, ly]], dtype=np.float32)
            lbls = np.array([1], dtype=np.int32)
            masks, iou_preds, _ = predictor.predict(pts, lbls, multimask_output=True)

            for k in range(3):
                cont = _mask_to_contour(masks[k])
                if cont is None or len(cont) < 3:
                    print(f"{dot_idx:>4}  mask_{k}  {'(no contour)':>22}")
                    continue
                area = float(cv2.contourArea(cont))
                peri = cv2.arcLength(cont, True)
                circ = 4*math.pi*area/(peri*peri) if peri > 0 else 0
                diam = 2*(area/math.pi)**0.5
                note = ""
                if 150 <= area <= 50000 and circ >= 0.4:
                    note = " <-- KEEP (new threshold)"
                elif area < 150:
                    note = " too small"
                elif area > 50000:
                    note = " too large (plate)"
                print(f"{dot_idx:>4}  mask_{k}  {area:>10.0f}  {circ:>6.2f}  {float(iou_preds[k]):>5.2f}  d={diam:.1f}px{note}")
            print(f"       full_pt=({dot['x_px']:.0f},{dot['y_px']:.0f})  local=({lx:.0f},{ly:.0f})")
            dot_idx += 1


if __name__ == "__main__":
    main()
