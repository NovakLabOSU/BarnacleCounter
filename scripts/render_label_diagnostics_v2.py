"""
Render diagnostic overlay images for the v2 label dataset.

Shows SAM2 masks (blue), fallback circles (orange), and annotated dots (red).

Outputs 8 images to data/label_diagnostics_v2/:
  - Specified tiles: 1B010N_tx3072_ty2048 + 7 others
    (densest val tiles, sparse/edge tiles, densest 1B15C tile)

Usage:
    python scripts/render_label_diagnostics_v2.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

TILES_DIR = ROOT / "data" / "yolo_tiles_v2"
SIDECARS_DIR = ROOT / "data" / "yolo_dataset_v2" / "sidecars"
OUT_DIR = ROOT / "data" / "label_diagnostics_v2"
IMAGES_DIR = ROOT / "images"

# SAM2 mask colour (blue, BGR), fallback colour (orange, BGR)
COLOR_SAM2 = (200, 80, 20)      # blue-ish
COLOR_FALLBACK = (0, 150, 255)  # orange
COLOR_DOT = (0, 0, 255)         # red

TILE_SIZE = 1024


def load_sidecar(stem: str) -> dict:
    """Load sidecar JSON for a plate, return dict keyed by (x_px, y_px) -> source."""
    path = SIDECARS_DIR / (stem + ".json")
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {(round(r["x_px"]), round(r["y_px"])): r for r in data}


def render_tile(
    tile_img_path: Path,
    label_path: Path,
    dot_path: Path,
    sidecar: dict,
    tx: int, ty: int,
    out_path: Path,
):
    """Render one tile overlay and save."""
    tile = cv2.imread(str(tile_img_path))
    if tile is None:
        print(f"  Cannot read tile: {tile_img_path}")
        return

    overlay = tile.copy()

    # Draw labels
    if label_path.exists():
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            coords = list(map(float, parts[1:]))
            pts = (np.array(coords).reshape(-1, 2) * TILE_SIZE).astype(np.int32)

            # Determine source from sidecar by matching centroid to nearest dot
            # Centroid in tile-local pixels
            cx_local = float(pts[:, 0].mean())
            cy_local = float(pts[:, 1].mean())
            # Full-image coords
            cx_full = round(cx_local + tx)
            cy_full = round(cy_local + ty)
            # Find nearest sidecar entry
            source = "sam2"
            if sidecar:
                best_dist = 1e9
                for (sx, sy), rec in sidecar.items():
                    d = abs(sx - cx_full) + abs(sy - cy_full)
                    if d < best_dist:
                        best_dist = d
                        source = rec["source"]

            color = COLOR_SAM2 if source == "sam2" else COLOR_FALLBACK
            cv2.fillPoly(overlay, [pts.reshape(-1, 1, 2)], color)

    # Blend overlay
    vis = cv2.addWeighted(overlay, 0.45, tile, 0.55, 0)

    # Draw polygon outlines
    if label_path.exists():
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            coords = list(map(float, parts[1:]))
            pts = (np.array(coords).reshape(-1, 2) * TILE_SIZE).astype(np.int32)
            coords_f = list(map(float, parts[1:]))
            pts2 = (np.array(coords_f).reshape(-1, 2) * TILE_SIZE).astype(np.int32)
            cv2.polylines(vis, [pts2.reshape(-1, 1, 2)], True, (255, 255, 255), 1)

    # Draw dots
    if dot_path.exists():
        for line in dot_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            dx, dy = int(float(parts[1])), int(float(parts[2]))
            cv2.drawMarker(vis, (dx, dy), COLOR_DOT, cv2.MARKER_CROSS, 7, 1)

    # Add title
    title = f"{out_path.stem}  tx={tx} ty={ty}"
    cv2.putText(vis, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(vis, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"  Written: {out_path.name}")


def find_densest_tile(stem: str, split: str = "train") -> tuple[int, int] | None:
    """Return (tx, ty) of the tile with most label instances for a given stem."""
    lbl_dir = TILES_DIR / "labels" / split
    tiles = list(lbl_dir.glob(f"{stem}_tx*_ty*.txt"))
    if not tiles:
        return None
    best = max(tiles, key=lambda p: sum(1 for l in p.read_text().splitlines() if l.strip()))
    # Parse tx, ty from filename like stem_tx3072_ty2048.txt
    name = best.stem
    parts = name.split("_")
    tx = int([p for p in parts if p.startswith("tx")][0][2:])
    ty = int([p for p in parts if p.startswith("ty")][0][2:])
    return tx, ty


def find_sparse_tile(stem: str, split: str) -> tuple[int, int] | None:
    """Return (tx, ty) of a tile near the edge with few or no labels."""
    lbl_dir = TILES_DIR / "labels" / split
    tiles = list(lbl_dir.glob(f"{stem}_tx*_ty*.txt"))
    if not tiles:
        return None
    # Sort by label count ascending, then pick one with 0-5 labels
    for t in sorted(tiles, key=lambda p: len(p.read_text().strip().splitlines())):
        name = t.stem
        parts = name.split("_")
        tx_parts = [p for p in parts if p.startswith("tx")]
        ty_parts = [p for p in parts if p.startswith("ty")]
        if not tx_parts or not ty_parts:
            continue
        tx = int(tx_parts[0][2:])
        ty = int(ty_parts[0][2:])
        return tx, ty
    return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Define the 8 tiles to render:
    # 1. Required: 1B010N_tx3072_ty2048
    # 2. Required: densest 1B15C tile
    # 3-5: other dense val tiles
    # 6-8: sparse/edge tiles

    tiles_to_render = []

    # Required tiles
    tiles_to_render.append(("1B010N", "val", 3072, 2048, "required"))

    # Densest 1B15C tile
    result_15c = find_densest_tile("1B15C", "train")
    if result_15c:
        tiles_to_render.append(("1B15C", "train", result_15c[0], result_15c[1], "dense-1B15C"))

    # Dense val tiles from other val plates
    for stem in ["1B08N", "1B17N"]:
        result = find_densest_tile(stem, "val")
        if result:
            tiles_to_render.append((stem, "val", result[0], result[1], f"dense-{stem}"))

    # Sparse/edge tiles from val
    for stem in ["1B010N", "1B08N"]:
        result = find_sparse_tile(stem, "val")
        if result:
            tiles_to_render.append((stem, "val", result[0], result[1], f"sparse-{stem}"))

    # Dense train tiles
    for stem in ["1B13C", "1B09C"]:
        result = find_densest_tile(stem, "train")
        if result:
            tiles_to_render.append((stem, "train", result[0], result[1], f"dense-{stem}"))

    # Keep only 8
    tiles_to_render = tiles_to_render[:8]

    print(f"Rendering {len(tiles_to_render)} diagnostic tiles to {OUT_DIR}\n")
    print(f"  Legend: BLUE=SAM2 mask  ORANGE=fallback circle  RED-CROSS=annotated dot\n")

    for stem, split, tx, ty, label in tiles_to_render:
        tile_name = f"{stem}_tx{tx}_ty{ty}"
        tile_img = TILES_DIR / "images" / split / f"{tile_name}.jpg"
        tile_lbl = TILES_DIR / "labels" / split / f"{tile_name}.txt"
        tile_dot = TILES_DIR / "dots" / split / f"{tile_name}.txt"
        out_path = OUT_DIR / f"{tile_name}.jpg"

        sidecar = load_sidecar(stem)
        print(f"  [{label}] {tile_name}")
        render_tile(tile_img, tile_lbl, tile_dot, sidecar, tx, ty, out_path)

    print(f"\nDone. {len(tiles_to_render)} images written to {OUT_DIR}")
    print("\nPlease inspect the overlays for label quality.")


if __name__ == "__main__":
    main()
