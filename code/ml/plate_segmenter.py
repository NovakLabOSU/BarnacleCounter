"""
Plate boundary and washer detection for BarnacleCounter.

Pipeline per image:
  1. Detect the plate quadrilateral on the dark background
  2. Detect the central silver washer within the plate ROI
  3. Compute areas and px→mm scale factor
  4. Build an affine transform from full-image pixel space to plate mm space

All geometry is returned as a PlateGeometry dataclass; callers persist it via
the database.  No I/O is performed here.
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class WasherGeometry:
    cx_px: float          # centre in full-image pixels
    cy_px: float
    radius_px: float


@dataclass
class SegmentationResult:
    # Plate corners in full-image pixels, clockwise from top-left
    plate_corners: list        # [[x,y], [x,y], [x,y], [x,y]]

    # Washer (may be None if not detected)
    washer: Optional[WasherGeometry]

    # Areas in pixels
    plate_area_px: float
    washer_area_px: float
    edge_margin_area_px: float
    effective_area_px: float

    # Scale (populated after plate_width_mm / plate_height_mm are supplied)
    px_per_mm: Optional[float] = None
    plate_width_mm: Optional[float] = None
    plate_height_mm: Optional[float] = None
    plate_area_mm2: Optional[float] = None
    washer_area_mm2: Optional[float] = None
    edge_margin_area_mm2: Optional[float] = None
    effective_area_mm2: Optional[float] = None

    # 3×3 affine transform matrix (list of lists) from full-image px to plate mm
    affine_transform: Optional[list] = None

    # Quality flags
    plate_detected: bool = True
    washer_detected: bool = True
    partial_plate: bool = False   # True if plate area < 70 % of expected


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Return corners ordered: top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    return np.array([
        pts[np.argmin(s)],    # top-left (min x+y)
        pts[np.argmin(diff)], # top-right (min y-x)
        pts[np.argmax(s)],    # bottom-right (max x+y)
        pts[np.argmax(diff)], # bottom-left (max y-x)
    ])


def _polygon_area(corners: np.ndarray) -> float:
    """Shoelace formula for polygon area in pixels."""
    n = len(corners)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += corners[i][0] * corners[j][1]
        area -= corners[j][0] * corners[i][1]
    return abs(area) / 2.0


def _build_affine(corners_px: np.ndarray, plate_w_mm: float, plate_h_mm: float,
                  edge_margin_mm: float) -> np.ndarray:
    """
    Build a perspective transform from full-image pixel space to plate mm space.
    Origin (0,0) = top-left of effective plate area (after edge margin).
    """
    tl, tr, br, bl = corners_px.astype(np.float32)
    src = np.array([tl, tr, br, bl], dtype=np.float32)
    dst = np.array([
        [edge_margin_mm,                 edge_margin_mm],
        [plate_w_mm - edge_margin_mm,    edge_margin_mm],
        [plate_w_mm - edge_margin_mm,    plate_h_mm - edge_margin_mm],
        [edge_margin_mm,                 plate_h_mm - edge_margin_mm],
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return M.tolist()


# ---------------------------------------------------------------------------
# Plate detection
# ---------------------------------------------------------------------------

_DETECT_SCALE = 0.25   # downsample factor for fast plate detection


def _detect_plate(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    Detect the largest rectangular plate on the dark background.
    Returns 4 corners as [[x,y]×4] in FULL-RESOLUTION pixels, or None.

    The background is very dark (~gray 20-45, reddish-brown wood) while the
    plate fills 90–95 % of the frame.  We downsample 4× before all morphology
    to keep it fast, then scale corners back up.

    Detection strategy:
    1. Threshold the dark background (gray < T), invert → plate mask.
       Try T = 60, 80, 100 in turn until a large-enough quadrilateral is found.
    2. Canny-edge fallback.
    """
    # Work on a small copy for speed
    small = cv2.resize(img_bgr, None, fx=_DETECT_SCALE, fy=_DETECT_SCALE,
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sh, sw = gray.shape
    min_plate_area = 0.30 * sh * sw

    # ~6 px kernel at quarter-res corresponds to ~24 px at full-res
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    def _largest_quad(binary_mask):
        closed = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
        cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < min_plate_area:
            return None
        peri = cv2.arcLength(c, True)
        for eps in (0.02, 0.05, 0.10):
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4:
                return _order_corners(approx)
        rect = cv2.minAreaRect(c)
        return _order_corners(cv2.boxPoints(rect))

    corners_small = None

    # Strategy 1: threshold dark background → invert
    for thresh_val in (60, 80, 100):
        _, dark_bg = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY_INV)
        plate_mask = cv2.bitwise_not(dark_bg)
        corners_small = _largest_quad(plate_mask)
        if corners_small is not None:
            break

    # Strategy 2: Canny edges → filled convex hull
    if corners_small is None:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 20, 80)
        dilated = cv2.dilate(edges, kernel, iterations=3)
        filled = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)
        corners_small = _largest_quad(filled)

    if corners_small is None:
        return None

    # Scale corners back to full-resolution
    return corners_small / _DETECT_SCALE


# ---------------------------------------------------------------------------
# Washer detection
# ---------------------------------------------------------------------------

_WASHER_SCALE = 0.15   # downsample factor for washer detection


def _detect_washer(img_bgr: np.ndarray, plate_corners: np.ndarray,
                   expected_radius_px: Optional[float] = None) -> Optional[WasherGeometry]:
    """
    Detect the central silver washer within the plate region.

    Strategy: the washer is the largest bright connected blob near the plate
    centre.  Threshold on luminance, find the most central circular component,
    fit a minimum enclosing circle to its contour.  This is more robust than
    HoughCircles, which is confused by the dark bolt-hole in the washer centre.

    Works on a 15 % downsampled copy for speed; corners are scaled back up.
    """
    s = _WASHER_SCALE
    small = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    corners_s = (plate_corners * s).astype(np.int32)
    centroid_s = corners_s.mean(axis=0).astype(float)
    plate_width_s = math.dist(corners_s[0], corners_s[1])

    # Plate interior mask
    plate_mask = np.zeros((sh, sw), dtype=np.uint8)
    cv2.fillPoly(plate_mask, [corners_s], 255)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray_in = cv2.bitwise_and(gray, gray, mask=plate_mask)

    # --- Threshold on brightness: washer is distinctly brighter than substrate ---
    # Try decreasing thresholds so we catch washers in algae-covered plates too
    best_contour = None
    for bright_thresh in (160, 140, 120):
        _, bright = cv2.threshold(gray_in, bright_thresh, 255, cv2.THRESH_BINARY)
        # Fill holes (bolt hole is dark inside the bright disc)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # Plausible washer area range (as fraction of plate width²)
        if expected_radius_px:
            r_min_s = expected_radius_px * s * 0.7
            r_max_s = expected_radius_px * s * 1.3
        else:
            r_min_s = plate_width_s * 0.05
            r_max_s = plate_width_s * 0.20
        min_area = math.pi * r_min_s ** 2
        max_area = math.pi * r_max_s ** 2

        # Rank candidates by distance from plate centroid
        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            # Rough circularity check
            peri = cv2.arcLength(c, True)
            if peri == 0:
                continue
            circularity = 4 * math.pi * area / (peri * peri)
            if circularity < 0.5:
                continue
            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            dist = math.dist((cx, cy), centroid_s)
            candidates.append((dist, c))

        if candidates:
            candidates.sort(key=lambda x: x[0])
            best_contour = candidates[0][1]
            break

    if best_contour is None:
        return None

    (cx_s, cy_s), radius_s = cv2.minEnclosingCircle(best_contour)
    return WasherGeometry(
        cx_px=float(cx_s / s),
        cy_px=float(cy_s / s),
        radius_px=float(radius_s / s),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def segment_plate(
    img_path: Path,
    plate_width_mm: Optional[float] = None,
    plate_height_mm: Optional[float] = None,
    washer_diameter_mm: Optional[float] = None,
    edge_margin_mm: float = 0.0,
) -> SegmentationResult:
    """
    Run plate and washer segmentation on a single image.

    Args:
        img_path: Path to the full-resolution JPEG.
        plate_width_mm / plate_height_mm: Physical plate dimensions; if None,
            areas are reported in pixels only.
        washer_diameter_mm: Physical washer diameter; used to seed the Hough
            radius range.
        edge_margin_mm: Exclusion margin inside the plate boundary.

    Returns:
        SegmentationResult with all geometry computed.
    """
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read: {img_path}")

    img_h, img_w = img_bgr.shape[:2]

    # --- Plate detection ---
    corners = _detect_plate(img_bgr)
    if corners is None:
        return SegmentationResult(
            plate_corners=[],
            washer=None,
            plate_area_px=0, washer_area_px=0,
            edge_margin_area_px=0, effective_area_px=0,
            plate_detected=False, washer_detected=False,
        )

    plate_area_px = _polygon_area(corners)

    # Partial plate check: flag if area < 70 % of image (heuristic for
    # plates that are mostly in frame; adjust if images have large borders)
    expected_min_px = 0.30 * img_h * img_w
    partial = plate_area_px < expected_min_px

    # --- Washer detection ---
    expected_r = None
    if washer_diameter_mm and plate_width_mm:
        # Estimate px/mm from plate width
        plate_width_px = math.dist(corners[0], corners[1])
        approx_px_per_mm = plate_width_px / plate_width_mm
        expected_r = (washer_diameter_mm / 2.0) * approx_px_per_mm

    washer = _detect_washer(img_bgr, corners, expected_radius_px=expected_r)
    washer_area_px = math.pi * washer.radius_px ** 2 if washer else 0.0

    # --- Edge margin area ---
    # Approximate: erode plate polygon by edge_margin in pixels
    edge_margin_area_px = 0.0
    if edge_margin_mm and plate_width_mm:
        plate_width_px = math.dist(corners[0], corners[1])
        px_per_mm = plate_width_px / plate_width_mm
        margin_px = edge_margin_mm * px_per_mm
        # Approximate edge strip area: perimeter × margin
        peri = cv2.arcLength(corners.reshape(-1, 1, 2).astype(np.int32), True)
        edge_margin_area_px = peri * margin_px

    effective_area_px = plate_area_px - washer_area_px - edge_margin_area_px

    result = SegmentationResult(
        plate_corners=corners.tolist(),
        washer=washer,
        plate_area_px=plate_area_px,
        washer_area_px=washer_area_px,
        edge_margin_area_px=edge_margin_area_px,
        effective_area_px=max(effective_area_px, 0.0),
        plate_detected=True,
        washer_detected=washer is not None,
        partial_plate=partial,
    )

    # --- Scale calibration ---
    if plate_width_mm and plate_height_mm:
        plate_width_px = math.dist(corners[0], corners[1])
        plate_height_px = math.dist(corners[1], corners[2])
        px_per_mm = (plate_width_px / plate_width_mm + plate_height_px / plate_height_mm) / 2.0

        result.px_per_mm = px_per_mm
        result.plate_width_mm = plate_width_mm
        result.plate_height_mm = plate_height_mm
        result.plate_area_mm2 = plate_area_px / px_per_mm ** 2
        result.washer_area_mm2 = washer_area_px / px_per_mm ** 2
        result.edge_margin_area_mm2 = edge_margin_area_px / px_per_mm ** 2
        result.effective_area_mm2 = result.effective_area_px / px_per_mm ** 2
        result.affine_transform = _build_affine(corners, plate_width_mm, plate_height_mm, edge_margin_mm)

    return result


def draw_segmentation(img_bgr: np.ndarray, result: SegmentationResult,
                       scale: float = 0.25) -> np.ndarray:
    """
    Return a downscaled diagnostic image with plate/washer overlays drawn.
    Useful for validating detection results.
    """
    vis = img_bgr.copy()

    if result.plate_detected and result.plate_corners:
        pts = np.array(result.plate_corners, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=8)

    if result.washer_detected and result.washer:
        w = result.washer
        cv2.circle(vis, (int(w.cx_px), int(w.cy_px)), int(w.radius_px), (255, 165, 0), 8)

    h, ww = vis.shape[:2]
    return cv2.resize(vis, (int(ww * scale), int(h * scale)))
