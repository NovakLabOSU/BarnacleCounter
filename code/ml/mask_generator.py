"""
Generate per-barnacle segmentation masks from known dot-annotation positions.

Uses SAM2ImagePredictor in point-prompted mode: one point per dot → one mask.
Outputs are used to build a YOLOv8-seg training dataset.

Workflow:
  1. Load image + dot annotations (species_id, x_px, y_px) from the database
  2. Build a SAM2ImagePredictor, set the image once
  3. For each dot: prompt SAM2 with that point (foreground), get the best mask
  4. Filter: keep masks within area and circularity bounds
  5. Write YOLO-seg label files (.txt) and optionally diagnostic images

YOLO-seg format per line:
  class_id x1 y1 x2 y2 ... xN yN   (all normalised 0-1 relative to image size)
"""
import json
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# SAM2 predictor helper
# ---------------------------------------------------------------------------

def build_predictor(weights_path: Path, device: str = "auto") -> object:
    """Return a SAM2ImagePredictor ready for point-prompted inference."""
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    if device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    config = "configs/sam2.1/sam2.1_hiera_l.yaml"
    sam2_model = build_sam2(config, str(weights_path), device=device,
                            apply_postprocessing=False)
    return SAM2ImagePredictor(sam2_model)


# ---------------------------------------------------------------------------
# Single-image mask generation
# ---------------------------------------------------------------------------

def _mask_to_contour(binary_mask: np.ndarray, epsilon_frac: float = 0.005
                     ) -> Optional[np.ndarray]:
    """Return simplified largest contour as (N,2) array, or None."""
    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon_frac * peri, True)
    return approx.reshape(-1, 2)


def _assign_dot_to_tile(dot_x: float, dot_y: float,
                         tiles: list[tuple[int, int]], tile_size: int) -> int:
    """Return the index of the tile whose centre is closest to the dot."""
    half = tile_size / 2
    best_i, best_dist = 0, float("inf")
    for i, (tx, ty) in enumerate(tiles):
        d = (dot_x - (tx + half)) ** 2 + (dot_y - (ty + half)) ** 2
        if d < best_dist:
            best_dist, best_i = d, i
    return best_i


def generate_masks_for_image(
    img_bgr: np.ndarray,
    dot_points: list[dict],       # [{species_id, x_px, y_px}, ...]
    predictor,
    min_area_px: float = 50.0,
    max_area_px: float = 50000.0,
    circularity_thresh: float = 0.4,
    batch_size: int = 64,         # kept for API compatibility; unused internally
    tile_size: int = 1024,
    tile_stride: int = 512,
    report_every: int = 200,
) -> list[dict]:
    """
    Generate SAM2 masks for all dot points using a tiled strategy.

    At full 5408×3600 resolution each barnacle (~52 px diameter) is only
    ~10 px in SAM2's internal 1024 px representation — too small.  By
    processing 1024×1024 tiles, barnacles appear as ~52 px objects (5 %
    of tile width), which SAM2 handles reliably.

    Strategy:
      1. Build a tile grid over the plate bounding box.
      2. Assign each dot to the tile whose centre is nearest (one tile per dot).
      3. For each tile group: set_image(tile) once, then predict() per dot.
         SAM2 returns 3 candidate masks; we pick the smallest one that falls
         within the barnacle area range and passes the circularity filter.
      4. Translate contour back to full-image coordinates.

    Cost: ~2.7 s × N_tiles (encoder) + ~30 ms × N_dots (decoder).
    """
    if not dot_points:
        return []

    img_h, img_w = img_bgr.shape[:2]

    # Build tile grid over the full image (or could restrict to plate bbox)
    tiles: list[tuple[int, int]] = []
    ty = 0
    while ty < img_h:
        tx = 0
        while tx < img_w:
            tiles.append((tx, ty))
            tx += tile_stride
        ty += tile_stride

    # Group dots by tile
    from collections import defaultdict
    tile_groups: dict[int, list[dict]] = defaultdict(list)
    for dot in dot_points:
        tidx = _assign_dot_to_tile(dot["x_px"], dot["y_px"], tiles, tile_size)
        tile_groups[tidx].append(dot)

    results = []
    processed = 0
    total_tiles = len(tile_groups)

    for tile_num, (tidx, tile_dots) in enumerate(tile_groups.items()):
        tx, ty = tiles[tidx]
        # Crop (clamp to image bounds)
        x1 = min(tx + tile_size, img_w)
        y1 = min(ty + tile_size, img_h)
        tile_bgr = img_bgr[ty:y1, tx:x1]

        # Pad if edge tile
        if tile_bgr.shape[0] < tile_size or tile_bgr.shape[1] < tile_size:
            pad = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            pad[:tile_bgr.shape[0], :tile_bgr.shape[1]] = tile_bgr
            tile_bgr = pad

        tile_rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
        predictor.set_image(tile_rgb)   # encode this tile (the expensive step)

        for dot in tile_dots:
            # Local coordinates within tile
            local_x = max(0.0, min(float(tile_size - 1), dot["x_px"] - tx))
            local_y = max(0.0, min(float(tile_size - 1), dot["y_px"] - ty))

            pts = np.array([[local_x, local_y]], dtype=np.float32)
            lbls = np.array([1], dtype=np.int32)

            masks, iou_preds, _ = predictor.predict(
                point_coords=pts,
                point_labels=lbls,
                multimask_output=True,   # 3 candidates: small, medium, large
            )

            # Pick the smallest candidate that satisfies area + circularity
            best = None
            for k in range(3):
                contour = _mask_to_contour(masks[k])
                if contour is None or len(contour) < 3:
                    continue
                area = float(cv2.contourArea(contour))
                if not (min_area_px <= area <= max_area_px):
                    continue
                peri = cv2.arcLength(contour, True)
                circ = 4 * math.pi * area / (peri * peri) if peri > 0 else 0.0
                if circ < circularity_thresh:
                    continue
                if best is None or area < best[0]:
                    best = (area, circ, contour, float(iou_preds[k]))

            if best is None:
                processed += 1
                continue

            area, circ, contour, iou = best
            # Shift contour back to full-image coordinates
            full_contour = contour.copy().astype(float)
            full_contour[:, 0] += tx
            full_contour[:, 1] += ty

            results.append({
                "species_id": dot["species_id"],
                "x_px": dot["x_px"],
                "y_px": dot["y_px"],
                "contour": full_contour.tolist(),
                "area_px2": area,
                "circularity": circ,
                "iou": iou,
            })
            processed += 1
            if report_every and processed % report_every == 0:
                print(f"    tile {tile_num+1}/{total_tiles}  "
                      f"{processed}/{len(dot_points)} dots  "
                      f"{len(results)} masks kept", flush=True)

    return results


# ---------------------------------------------------------------------------
# YOLO-seg label writer
# ---------------------------------------------------------------------------

def write_yolo_label(
    label_path: Path,
    masks: list[dict],
    img_w: int,
    img_h: int,
    class_map: dict,   # {species_id: yolo_class_index}
):
    """
    Write a YOLO-seg .txt label file for one image.

    class_map maps species_id → 0-based class index.
    Masks for species_id=None (uncertain/undifferentiated) are skipped.
    """
    lines = []
    for m in masks:
        sp_id = m["species_id"]
        if sp_id not in class_map:
            continue
        cls = class_map[sp_id]
        pts = np.array(m["contour"], dtype=np.float32)
        pts[:, 0] /= img_w
        pts[:, 1] /= img_h
        coords_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
        lines.append(f"{cls} {coords_str}")
    label_path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# V2 helpers: containment check, circle fallback, neg-prompt mask generation
# ---------------------------------------------------------------------------

def _point_in_contour(px: float, py: float, contour: np.ndarray) -> bool:
    """Test if point (px, py) lies inside or on the contour (tile-local coords)."""
    return cv2.pointPolygonTest(
        contour.reshape(-1, 1, 2).astype(np.float32),
        (float(px), float(py)), False
    ) >= 0


def _make_circle_polygon(cx: float, cy: float, radius: float,
                          n_verts: int = 20) -> np.ndarray:
    """Return circle polygon as (n_verts, 2) float array in full-image coordinates."""
    angles = np.linspace(0, 2 * math.pi, n_verts, endpoint=False)
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)
    return np.column_stack([xs, ys])


def generate_masks_v2_for_image(
    img_bgr: np.ndarray,
    dot_points: list[dict],       # [{id, species_id, x_px, y_px}, ...]
    predictor,
    min_area_px: float = 50.0,
    max_area_px: float = 50000.0,
    circularity_thresh: float = 0.4,
    use_neg_prompts: bool = False,
    neg_radius_px: float = 200.0,
    max_neg_prompts: int = 8,
    fallback_min_radius_px: float = 5.0,
    tile_size: int = 1024,
    tile_stride: int = 512,
    report_every: int = 200,
) -> list[dict]:
    """
    V2 mask generation with:
    - Containment check: reject SAM2 candidates that contain any other dot.
    - Best-scoring (highest IoU) acceptable candidate chosen per dot.
    - Optional negative point prompts for dots near the target.
    - Fallback circle polygon for dots with no acceptable SAM2 candidate.

    Returns list of dicts:
        {id, species_id, x_px, y_px, contour, area_px2, circularity, iou, source}
    source is "sam2" or "fallback".
    All contour coordinates are in full-image pixels.
    """
    from collections import defaultdict
    import math as _math
    from scipy.spatial import cKDTree

    if not dot_points:
        return []

    img_h, img_w = img_bgr.shape[:2]

    # Build tile grid
    tiles: list[tuple[int, int]] = []
    _ty = 0
    while _ty < img_h:
        _tx = 0
        while _tx < img_w:
            tiles.append((_tx, _ty))
            _tx += tile_stride
        _ty += tile_stride

    # Spatial index of ALL dot positions (full-image px)
    all_xy = np.array([[d["x_px"], d["y_px"]] for d in dot_points], dtype=np.float64)
    kd = cKDTree(all_xy)

    # Group dots by their nearest tile
    tile_groups: dict[int, list[dict]] = defaultdict(list)
    for dot in dot_points:
        tidx = _assign_dot_to_tile(dot["x_px"], dot["y_px"], tiles, tile_size)
        tile_groups[tidx].append(dot)

    sam2_results: list[dict] = []
    failed_dots: list[dict] = []
    processed = 0
    total_tiles = len(tile_groups)

    for tile_num, (tidx, tile_dots) in enumerate(tile_groups.items()):
        tx, ty = tiles[tidx]
        # Crop and pad tile
        x1 = min(tx + tile_size, img_w)
        y1 = min(ty + tile_size, img_h)
        tile_bgr = img_bgr[ty:y1, tx:x1]
        if tile_bgr.shape[0] < tile_size or tile_bgr.shape[1] < tile_size:
            pad = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            pad[:tile_bgr.shape[0], :tile_bgr.shape[1]] = tile_bgr
            tile_bgr = pad

        tile_rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
        predictor.set_image(tile_rgb)

        # Build set of ALL other dots whose full-image position falls in tile
        # (from any tile group, not just tile_dots) using KDTree
        tile_cx = tx + tile_size / 2.0
        tile_cy = ty + tile_size / 2.0
        tile_half_diag = _math.sqrt(2) * tile_size / 2.0
        nearby_global = kd.query_ball_point([tile_cx, tile_cy], tile_half_diag + 5)
        # Map dot_id -> tile-local (x, y) for dots inside this tile
        tile_local: dict[int, tuple[float, float]] = {}
        for gi in nearby_global:
            od = dot_points[gi]
            lx = od["x_px"] - tx
            ly = od["y_px"] - ty
            if 0.0 <= lx < tile_size and 0.0 <= ly < tile_size:
                tile_local[od["id"]] = (lx, ly)

        for dot in tile_dots:
            local_x = max(0.0, min(float(tile_size - 1), dot["x_px"] - tx))
            local_y = max(0.0, min(float(tile_size - 1), dot["y_px"] - ty))

            # Positive point (the dot itself)
            pos_pts = np.array([[local_x, local_y]], dtype=np.float32)
            pos_lbls = np.array([1], dtype=np.int32)

            if use_neg_prompts:
                idxs = kd.query_ball_point([dot["x_px"], dot["y_px"]], neg_radius_px)
                neg_coords = []
                for gi in idxs:
                    od = dot_points[gi]
                    if od["id"] == dot["id"]:
                        continue
                    nx = od["x_px"] - tx
                    ny = od["y_px"] - ty
                    if 0.0 <= nx < tile_size and 0.0 <= ny < tile_size:
                        neg_coords.append([nx, ny])
                if neg_coords:
                    neg_coords = neg_coords[:max_neg_prompts]
                    neg_arr = np.array(neg_coords, dtype=np.float32)
                    pts = np.vstack([pos_pts, neg_arr])
                    lbls = np.concatenate([pos_lbls,
                                           np.zeros(len(neg_arr), dtype=np.int32)])
                else:
                    pts, lbls = pos_pts, pos_lbls
            else:
                pts, lbls = pos_pts, pos_lbls

            masks, iou_preds, _ = predictor.predict(
                point_coords=pts,
                point_labels=lbls,
                multimask_output=True,
            )

            # Other dots in tile (for containment check), excluding this dot
            other_local = [(lx, ly)
                           for did, (lx, ly) in tile_local.items()
                           if did != dot["id"]]

            best = None  # (iou, area, circ, contour)
            for k in range(3):
                contour = _mask_to_contour(masks[k])
                if contour is None or len(contour) < 3:
                    continue
                area = float(cv2.contourArea(contour))
                if not (min_area_px <= area <= max_area_px):
                    continue
                peri = cv2.arcLength(contour, True)
                circ = 4 * _math.pi * area / (peri * peri) if peri > 0 else 0.0
                if circ < circularity_thresh:
                    continue
                # Containment check: reject if any other dot lies inside this mask
                c_test = contour.reshape(-1, 1, 2).astype(np.float32)
                if any(cv2.pointPolygonTest(c_test, (ox, oy), False) > 0
                       for ox, oy in other_local):
                    continue
                # Acceptable; prefer highest IoU
                iou = float(iou_preds[k])
                if best is None or iou > best[0]:
                    best = (iou, area, circ, contour)

            if best is not None:
                iou, area, circ, contour = best
                full_contour = contour.copy().astype(float)
                full_contour[:, 0] += tx
                full_contour[:, 1] += ty
                sam2_results.append({
                    "id": dot["id"],
                    "species_id": dot["species_id"],
                    "x_px": dot["x_px"],
                    "y_px": dot["y_px"],
                    "contour": full_contour.tolist(),
                    "area_px2": area,
                    "circularity": circ,
                    "iou": iou,
                    "source": "sam2",
                })
            else:
                failed_dots.append(dot)

            processed += 1
            if report_every and processed % report_every == 0:
                print(f"    tile {tile_num+1}/{total_tiles}  "
                      f"{processed}/{len(dot_points)} dots  "
                      f"{len(sam2_results)} masks  "
                      f"{len(failed_dots)} pending fallback", flush=True)

    # ----- Fallback circles for dots with no acceptable SAM2 candidate -----

    # Compute median equivalent radius per species_id from accepted SAM2 masks
    class_radii: dict[int, list[float]] = defaultdict(list)
    for m in sam2_results:
        r = _math.sqrt(m["area_px2"] / _math.pi)
        class_radii[m["species_id"]].append(r)

    DEFAULT_RADIUS = 13.0  # px (~26 px diameter, rough median for barnacles)
    median_radius: dict[int, float] = {}
    for sp_id, radii in class_radii.items():
        median_radius[sp_id] = float(np.median(radii))

    fallback_results: list[dict] = []
    for dot in failed_dots:
        sp_id = dot["species_id"]
        base_r = median_radius.get(sp_id, DEFAULT_RADIUS)

        # Clip radius to half distance to nearest other dot
        k_nn = min(2, len(dot_points))
        dists, _ = kd.query([dot["x_px"], dot["y_px"]], k=k_nn)
        nn_dist = float(dists[1]) if k_nn >= 2 else float("inf")
        radius = max(fallback_min_radius_px, min(base_r, nn_dist / 2.0))

        contour = _make_circle_polygon(dot["x_px"], dot["y_px"], radius, n_verts=20)
        area = _math.pi * radius ** 2

        fallback_results.append({
            "id": dot["id"],
            "species_id": sp_id,
            "x_px": dot["x_px"],
            "y_px": dot["y_px"],
            "contour": contour.tolist(),
            "area_px2": area,
            "circularity": 1.0,
            "iou": 0.0,
            "source": "fallback",
        })

    return sam2_results + fallback_results


# ---------------------------------------------------------------------------
# Diagnostic visualisation
# ---------------------------------------------------------------------------

def draw_mask_results(
    img_bgr: np.ndarray,
    masks: list[dict],
    species_colors: dict,   # {species_id: (B,G,R)}
    scale: float = 0.25,
) -> np.ndarray:
    vis = img_bgr.copy()
    for m in masks:
        color = species_colors.get(m["species_id"], (128, 128, 128))
        pts = np.array(m["contour"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(vis, [pts], color)
    overlay = cv2.addWeighted(vis, 0.4, img_bgr, 0.6, 0)
    h, w = overlay.shape[:2]
    return cv2.resize(overlay, (int(w * scale), int(h * scale)))
