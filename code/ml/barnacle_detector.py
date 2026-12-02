"""
Barnacle detection pipeline — Phase A (zero-shot SAM2 baseline).

Pipeline per image:
  1. Build a tile grid covering the plate interior
  2. For each tile: run SAM2AutomaticMaskGenerator, filter masks
  3. Stitch tile results with bounding-box IoU NMS
  4. Classify species (HSV) or flag as uncertain
  5. Apply perspective transform to get mm coordinates

Usage (from code, after the SAM2 model is loaded):
    from code.ml.barnacle_detector import BarnacleDetection, detect_barnacles
    detections = detect_barnacles(img_path, geometry_record, species_list,
                                  settings, amg)

The SAM2AutomaticMaskGenerator (amg) must be pre-initialised outside this
module so it is shared across images without reloading weights each time.
"""
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from code.ml.species_classifier import classify_barnacle, suggest_species

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class BarnacleDetection:
    # Location — full-image pixel coordinates
    centroid_x_px: float
    centroid_y_px: float
    # Location — plate mm coordinates (None if px_per_mm not calibrated)
    centroid_x_mm: Optional[float]
    centroid_y_mm: Optional[float]
    # Bounding box in full-image pixels [x, y, w, h]
    bbox_px: tuple
    # Shape
    area_px2: float
    area_mm2: Optional[float]
    equivalent_diameter_mm: Optional[float]
    circularity: float
    # Contour in full-image pixels: list of [x, y]
    mask_polygon: list
    # Classification
    species_id: Optional[int]
    species_uncertain: bool
    species_candidates: list   # [{species_id, species_name, score}] for UI
    # SAM2 quality scores
    confidence: float          # predicted_iou
    stability_score: float
    # Debug
    tile_origin: tuple         # (tx, ty) of the tile this was found in


# ---------------------------------------------------------------------------
# Tile grid
# ---------------------------------------------------------------------------

def _generate_tile_grid(
    plate_corners: np.ndarray,
    img_shape: tuple,
    tile_size: int = 1024,
    stride: int = 512,
) -> list[tuple[int, int]]:
    """
    Return (x, y) top-left offsets for tiles that cover the plate bounding box.
    Tiles extend to tile_size even at the right/bottom edge (clamped to image).
    """
    img_h, img_w = img_shape[:2]
    xs = plate_corners[:, 0]
    ys = plate_corners[:, 1]
    x0 = max(0, int(xs.min()))
    y0 = max(0, int(ys.min()))
    x1 = min(img_w, int(xs.max()))
    y1 = min(img_h, int(ys.max()))

    tiles = []
    ty = y0
    while ty < y1:
        tx = x0
        while tx < x1:
            tiles.append((tx, ty))
            tx += stride
        ty += stride
    return tiles


# ---------------------------------------------------------------------------
# Mask → polygon
# ---------------------------------------------------------------------------

def _mask_to_polygon(binary_mask: np.ndarray, offset: tuple[int, int],
                     epsilon_frac: float = 0.01) -> Optional[np.ndarray]:
    """
    Convert a binary mask to its largest external contour, shifted by offset.
    Returns array of shape (N, 2) in full-image pixel coords, or None.
    """
    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon_frac * peri, True)
    pts = approx.reshape(-1, 2).astype(float)
    pts[:, 0] += offset[0]
    pts[:, 1] += offset[1]
    return pts


def _circularity(contour: np.ndarray) -> float:
    area = cv2.contourArea(contour.reshape(-1, 1, 2).astype(np.float32))
    peri = cv2.arcLength(contour.reshape(-1, 1, 2).astype(np.float32), True)
    if peri == 0:
        return 0.0
    return 4 * math.pi * area / (peri * peri)


# ---------------------------------------------------------------------------
# IoU-based NMS
# ---------------------------------------------------------------------------

def _bbox_iou(b1: tuple, b2: tuple) -> float:
    """IoU of two [x, y, w, h] bounding boxes."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix = max(x1, x2)
    iy = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h1, y2 + h2)
    if ix2 <= ix or iy2 <= iy:
        return 0.0
    inter = (ix2 - ix) * (iy2 - iy)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def _nms(detections: list[BarnacleDetection], iou_threshold: float = 0.5) -> list[BarnacleDetection]:
    """Remove duplicate detections across tile overlaps using bbox IoU NMS."""
    if not detections:
        return []
    # Sort by confidence descending
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept = []
    suppressed = set()
    for i, det in enumerate(ordered):
        if i in suppressed:
            continue
        kept.append(det)
        for j in range(i + 1, len(ordered)):
            if j in suppressed:
                continue
            if _bbox_iou(det.bbox_px, ordered[j].bbox_px) > iou_threshold:
                suppressed.add(j)
    return kept


# ---------------------------------------------------------------------------
# Affine (perspective) transform: px → mm
# ---------------------------------------------------------------------------

def _px_to_mm(x_px: float, y_px: float, M: np.ndarray) -> tuple[float, float]:
    """Apply a 3×3 perspective matrix to a single point, return (x_mm, y_mm)."""
    pt = np.array([[[x_px, y_px]]], dtype=np.float32)
    result = cv2.perspectiveTransform(pt, M)
    return float(result[0, 0, 0]), float(result[0, 0, 1])


# ---------------------------------------------------------------------------
# Main detection function
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).parent.parent.parent
YOLO_BEST = ROOT_DIR / "models" / "yolo" / "barnacle_seg_best.pt"

# ---------------------------------------------------------------------------
# ResNet species classifier — lazy singleton
# ---------------------------------------------------------------------------

# Inference constants matching the training script
_CNN_CROP_HALF = 24        # 48 px crop → half-width = 24
_CNN_MODEL_INPUT = 64      # crops are resized to 64×64 before the network
_CNN_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_CNN_IMAGENET_STD  = (0.229, 0.224, 0.225)
_CNN_BATCH_SIZE = 256

_cnn_model = None
_cnn_device: Optional[str] = None

# ---------------------------------------------------------------------------
# YOLO model — lazy singleton (mirrors the CNN classifier pattern)
# ---------------------------------------------------------------------------

_yolo_model = None
_yolo_weights_path: Optional[str] = None


def _load_yolo_model(weights: Path):
    """
    Lazily load the YOLO model, caching it as a module-level singleton.

    Re-loads only when the weights path changes (e.g. after a retrain that
    promotes a new canonical checkpoint).  Returns the cached YOLO instance.
    """
    global _yolo_model, _yolo_weights_path
    weights_str = str(weights)
    if _yolo_model is not None and _yolo_weights_path == weights_str:
        return _yolo_model
    from ultralytics import YOLO
    _yolo_model = YOLO(weights_str)
    _yolo_weights_path = weights_str
    logger.info("YOLO model loaded from %s", weights_str)
    return _yolo_model


def _load_cnn_classifier(settings: dict):
    """
    Lazily load the ResNet-18 species classifier.

    Returns (model, device) if the checkpoint exists, (None, None) otherwise.
    The model is cached as a module-level singleton so it is loaded only once.
    """
    global _cnn_model, _cnn_device
    if _cnn_model is not None:
        return _cnn_model, _cnn_device

    clf_cfg = settings.get("species_classifier", {})
    rel_path = clf_cfg.get(
        "species_classifier_path",
        "models/species_classifier/best_crop48px.pth",
    )
    ckpt_path = ROOT_DIR / rel_path

    if not ckpt_path.exists():
        logger.warning(
            "Species classifier checkpoint not found at %s. "
            "Falling back to YOLO confidence threshold for species_uncertain.",
            ckpt_path,
        )
        return None, None

    import torch
    import torchvision.models as models_tv

    device = (
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    m = models_tv.resnet18()
    m.fc = torch.nn.Linear(m.fc.in_features, 2)
    m.load_state_dict(torch.load(str(ckpt_path), map_location=device))
    m.to(device)
    m.eval()

    _cnn_model = m
    _cnn_device = device
    logger.info("Species classifier loaded from %s (device=%s)", ckpt_path, device)
    return _cnn_model, _cnn_device


def _apply_cnn_uncertainty(
    detections: list,
    img_bgr: np.ndarray,
    cnn_model,
    cnn_device: str,
) -> list:
    """
    For each detection, extract a 48 px crop centred on the centroid,
    run the ResNet classifier, and set species_uncertain based on whether
    the CNN prediction agrees with YOLO's species assignment.

    Detections are processed in batches of _CNN_BATCH_SIZE for efficiency.
    Out-of-bounds detections keep their existing species_uncertain flag.

    CNN class mapping (matches training):
      class 0 = White barnacle = species_id 1
      class 1 = Dark  barnacle = species_id 2
    """
    if not detections:
        return detections

    import torch

    img_h, img_w = img_bgr.shape[:2]
    mean_t = torch.tensor(_CNN_IMAGENET_MEAN, dtype=torch.float32)[:, None, None]
    std_t  = torch.tensor(_CNN_IMAGENET_STD,  dtype=torch.float32)[:, None, None]

    # Build list of (detection_index, tensor) for valid crops
    crop_entries: list[tuple[int, "torch.Tensor"]] = []
    for i, det in enumerate(detections):
        cx = int(round(det.centroid_x_px))
        cy = int(round(det.centroid_y_px))
        x0 = cx - _CNN_CROP_HALF
        y0 = cy - _CNN_CROP_HALF
        x1 = x0 + 2 * _CNN_CROP_HALF
        y1 = y0 + 2 * _CNN_CROP_HALF
        if x0 < 0 or y0 < 0 or x1 > img_w or y1 > img_h:
            continue  # out-of-bounds: keep existing flag
        crop_bgr = img_bgr[y0:y1, x0:x1].copy()
        # Resize to model input size (48→64)
        if 2 * _CNN_CROP_HALF != _CNN_MODEL_INPUT:
            crop_bgr = cv2.resize(
                crop_bgr,
                (_CNN_MODEL_INPUT, _CNN_MODEL_INPUT),
                interpolation=cv2.INTER_LINEAR,
            )
        # BGR→RGB, uint8→float, normalise
        crop_rgb = crop_bgr[:, :, ::-1].copy()
        t = torch.from_numpy(crop_rgb).float().div(255.0).permute(2, 0, 1)
        t = (t - mean_t) / std_t
        crop_entries.append((i, t))

    if not crop_entries:
        return detections

    # Inference in batches
    det_to_cnn_cls: dict[int, int] = {}
    for chunk_start in range(0, len(crop_entries), _CNN_BATCH_SIZE):
        chunk = crop_entries[chunk_start : chunk_start + _CNN_BATCH_SIZE]
        indices = [item[0] for item in chunk]
        tensors = [item[1] for item in chunk]
        x = torch.stack(tensors).to(cnn_device)
        with torch.no_grad():
            preds = cnn_model(x).argmax(dim=1).cpu().tolist()
        for idx, cls in zip(indices, preds):
            det_to_cnn_cls[idx] = cls

    # Apply disagreement flag
    # species_id 1 (White) → CNN class 0; species_id 2 (Dark) → CNN class 1
    for i, det in enumerate(detections):
        if i not in det_to_cnn_cls:
            continue  # out-of-bounds, keep existing flag
        cnn_cls = det_to_cnn_cls[i]
        if det.species_id is None:
            det.species_uncertain = True
        elif det.species_id not in (1, 2):
            # Undifferentiated (species_id=0) or unknown: leave species_uncertain unchanged
            continue
        else:
            yolo_expected_cnn_cls = det.species_id - 1  # 1→0, 2→1
            det.species_uncertain = (cnn_cls != yolo_expected_cnn_cls)

    return detections


def _common_post_process(
    detections_raw: list,
    img_bgr: np.ndarray,
    plate_corners: np.ndarray,
    washer_cx_px: Optional[float],
    washer_cy_px: Optional[float],
    washer_radius_px: Optional[float],
    px_per_mm: Optional[float],
    affine_transform: Optional[list],
    species_list: list,
    settings: dict,
) -> list[BarnacleDetection]:
    """
    Shared post-processing for both Phase A (SAM2) and Phase B (YOLO) results.

    detections_raw: list of dicts with keys:
      cx_px, cy_px, bbox_px, area_px2, circularity, polygon (np.ndarray N×2),
      confidence, stability_score, tile_origin,
      species_id (or None to trigger HSV classifier), species_uncertain
    """
    det_cfg = settings.get("detection", {})
    min_area_px = det_cfg.get("min_barnacle_area_px", 150.0)
    max_area_px = det_cfg.get("max_barnacle_area_px", 30000.0)
    circularity_thresh = det_cfg.get("circularity_threshold", 0.4)
    edge_margin_mm = settings.get("plate", {}).get("edge_exclusion_margin_mm", 0.0) or 0.0
    edge_margin_px = edge_margin_mm * px_per_mm if px_per_mm else 0.0

    plate_mask_contour = plate_corners.reshape(-1, 1, 2).astype(np.int32)
    M = np.array(affine_transform, dtype=np.float64) if affine_transform else None

    all_detections = []
    for raw in detections_raw:
        cx_px, cy_px = raw["cx_px"], raw["cy_px"]
        area_px2 = raw["area_px2"]
        polygon = raw["polygon"]  # np.ndarray (N,2)

        if area_px2 < min_area_px or area_px2 > max_area_px:
            continue
        if raw["circularity"] < circularity_thresh:
            continue

        dist_to_plate = cv2.pointPolygonTest(
            plate_mask_contour, (cx_px, cy_px), measureDist=True
        )
        if dist_to_plate < edge_margin_px:
            continue

        if washer_cx_px is not None and washer_cy_px is not None and washer_radius_px is not None:
            if math.dist((cx_px, cy_px), (washer_cx_px, washer_cy_px)) < washer_radius_px:
                continue

        area_mm2 = (area_px2 / px_per_mm ** 2) if px_per_mm else None
        eq_diam_mm = (2 * math.sqrt(area_mm2 / math.pi)) if area_mm2 else None

        cx_mm, cy_mm = None, None
        if M is not None:
            cx_mm, cy_mm = _px_to_mm(cx_px, cy_px, M)

        # Species: use pre-assigned from YOLO class, or run HSV classifier.
        # When species_id is provided by YOLO (even with low confidence), keep it and
        # preserve the uncertain flag so the reviewer can confirm the species call.
        # Only fall back to the HSV classifier when species_id is None (unknown YOLO class).
        # species_candidates are not stored to DB and not needed when YOLO provided a class —
        # the confirmation UI shows all active species regardless.
        if raw.get("species_id") is not None:
            species_id = raw["species_id"]
            uncertain = raw.get("species_uncertain", False)
            candidates = []  # YOLO class is already a candidate; HSV re-scoring not needed
        else:
            species_id, uncertain, _ = classify_barnacle(img_bgr, polygon, species_list)
            candidates = suggest_species(img_bgr, polygon, species_list) if uncertain else []

        all_detections.append(BarnacleDetection(
            centroid_x_px=cx_px,
            centroid_y_px=cy_px,
            centroid_x_mm=cx_mm,
            centroid_y_mm=cy_mm,
            bbox_px=raw["bbox_px"],
            area_px2=area_px2,
            area_mm2=area_mm2,
            equivalent_diameter_mm=eq_diam_mm,
            circularity=raw["circularity"],
            mask_polygon=polygon.tolist(),
            species_id=species_id,
            species_uncertain=uncertain,
            species_candidates=candidates,
            confidence=raw["confidence"],
            stability_score=raw.get("stability_score", raw["confidence"]),
            tile_origin=raw["tile_origin"],
        ))

    cross_tile_iou = det_cfg.get("yolo_iou_threshold", 0.3)
    final = _nms(all_detections, iou_threshold=cross_tile_iou)

    # --- CNN disagreement uncertainty (primary signal) ---
    # Replace the YOLO-confidence-threshold uncertain flag with CNN disagreement:
    # flag a detection uncertain when the ResNet classifier disagrees with YOLO.
    # Falls back to the confidence-threshold flag already set in _detect_yolo if
    # the CNN checkpoint is not present.
    cnn_model, cnn_device = _load_cnn_classifier(settings)
    if cnn_model is not None:
        final = _apply_cnn_uncertainty(final, img_bgr, cnn_model, cnn_device)

    return final


def _detect_yolo(
    img_bgr: np.ndarray,
    plate_corners: np.ndarray,
    settings: dict,
    yolo_weights: Path,
    tile_size: int = 1024,
    stride: int = 512,
    conf_thresh: float = 0.15,
) -> list[dict]:
    """Phase B: run YOLO-seg tile by tile, return raw detection dicts."""
    import torch

    det_cfg = settings.get("detection", {})
    iou_threshold = det_cfg.get("yolo_iou_threshold", 0.3)
    max_det = det_cfg.get("max_det", 1500)
    species_uncertain_threshold = det_cfg.get("species_uncertain_threshold", 0.5)

    device = "mps" if torch.backends.mps.is_available() else \
             ("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_yolo_model(yolo_weights)

    # YOLO class 0 → species_id 1 (White), class 1 → species_id 2 (Dark)
    yolo_cls_to_species_id = {0: 1, 1: 2}

    tiles = _generate_tile_grid(plate_corners, img_bgr.shape, tile_size, stride)
    raw_detections = []

    for tx, ty in tiles:
        te_x = min(tx + tile_size, img_bgr.shape[1])
        te_y = min(ty + tile_size, img_bgr.shape[0])
        tile_bgr = img_bgr[ty:te_y, tx:te_x]
        if tile_bgr.shape[0] < tile_size or tile_bgr.shape[1] < tile_size:
            pad = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            pad[:tile_bgr.shape[0], :tile_bgr.shape[1]] = tile_bgr
            tile_bgr = pad

        results = model.predict(
            tile_bgr,
            imgsz=tile_size,
            conf=conf_thresh,
            iou=iou_threshold,
            agnostic_nms=True,
            max_det=max_det,
            device=device,
            verbose=False,
        )
        for r in results:
            if r.masks is None:
                continue
            for i in range(len(r.boxes)):
                box = r.boxes[i]
                mask_xy = r.masks.xy[i]  # (N,2) in tile pixels
                if len(mask_xy) < 3:
                    continue

                # Translate to full-image coordinates
                full_poly = mask_xy.copy().astype(float)
                full_poly[:, 0] += tx
                full_poly[:, 1] += ty

                area = float(cv2.contourArea(full_poly.reshape(-1, 1, 2).astype(np.float32)))
                peri = cv2.arcLength(full_poly.reshape(-1, 1, 2).astype(np.float32), True)
                circ = 4 * math.pi * area / (peri * peri) if peri > 0 else 0.0

                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                cx_px = tx + (bx1 + bx2) / 2
                cy_px = ty + (by1 + by2) / 2
                bbox_px = (tx + bx1, ty + by1, bx2 - bx1, by2 - by1)

                yolo_cls = int(box.cls.item())
                conf = float(box.conf.item())

                species_id = yolo_cls_to_species_id.get(yolo_cls)
                # Flag as species_uncertain if:
                #   (a) YOLO class is unknown (species_id=None) — will fall back to HSV classifier, or
                #   (b) confidence is below the species_uncertain_threshold — YOLO assigned a class
                #       but the call is borderline; a human should confirm the species.
                uncertain = (yolo_cls not in yolo_cls_to_species_id) or (conf < species_uncertain_threshold)
                raw_detections.append({
                    "cx_px": cx_px,
                    "cy_px": cy_px,
                    "bbox_px": bbox_px,
                    "area_px2": area,
                    "circularity": circ,
                    "polygon": full_poly,
                    "confidence": conf,
                    "stability_score": conf,
                    "tile_origin": (tx, ty),
                    "species_id": species_id,
                    "species_uncertain": uncertain,
                })

    return raw_detections


def detect_barnacles(
    img_path: Path,
    plate_corners: np.ndarray,           # (4,2) full-image px
    washer_cx_px: Optional[float],
    washer_cy_px: Optional[float],
    washer_radius_px: Optional[float],
    px_per_mm: Optional[float],
    affine_transform: Optional[list],    # 3×3 JSON-serialised matrix
    species_list: list,
    settings: dict,
    amg=None,                            # SAM2AutomaticMaskGenerator (Phase A fallback)
    yolo_weights: Optional[Path] = None, # YOLO checkpoint (Phase B primary)
    tile_size: int = 1024,
    stride: int = 512,
) -> list[BarnacleDetection]:
    """
    Run the barnacle detection pipeline on one image.

    Phase B (YOLO) is used when yolo_weights is provided or models/yolo/barnacle_seg_best.pt
    exists. Falls back to Phase A (SAM2 AMG) if neither is available.

    Returns a list of BarnacleDetection objects sorted by confidence descending.
    """
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read: {img_path}")

    det_cfg = settings.get("detection", {})
    conf_thresh = det_cfg.get("confidence_threshold", 0.15)

    # --- Choose detection mode ---
    weights = yolo_weights or (YOLO_BEST if YOLO_BEST.exists() else None)

    if weights is not None:
        # Phase B: YOLO-seg (primary once trained)
        raw = _detect_yolo(img_bgr, plate_corners, settings, weights,
                           tile_size, stride, conf_thresh)
    elif amg is not None:
        # Phase A: SAM2 AMG (zero-shot fallback)
        raw = _detect_sam2_amg(img_bgr, plate_corners, settings, amg,
                               tile_size, stride, conf_thresh)
    else:
        raise ValueError("Must provide either yolo_weights or amg")

    detections = _common_post_process(
        raw, img_bgr, plate_corners,
        washer_cx_px, washer_cy_px, washer_radius_px,
        px_per_mm, affine_transform, species_list, settings,
    )
    return sorted(detections, key=lambda d: d.confidence, reverse=True)


def _detect_sam2_amg(
    img_bgr: np.ndarray,
    plate_corners: np.ndarray,
    settings: dict,
    amg,
    tile_size: int,
    stride: int,
    conf_thresh: float,
) -> list[dict]:
    """Phase A: SAM2 AMG per tile. Returns raw detection dicts."""
    det_cfg = settings.get("detection", {})
    min_area_px = det_cfg.get("min_barnacle_area_px", 150.0)
    max_area_px = det_cfg.get("max_barnacle_area_px", 30000.0)

    tiles = _generate_tile_grid(plate_corners, img_bgr.shape, tile_size, stride)
    raw = []
    for tx, ty in tiles:
        te_x = min(tx + tile_size, img_bgr.shape[1])
        te_y = min(ty + tile_size, img_bgr.shape[0])
        tile_bgr = img_bgr[ty:te_y, tx:te_x]
        if tile_bgr.shape[0] < tile_size or tile_bgr.shape[1] < tile_size:
            pad = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            pad[:tile_bgr.shape[0], :tile_bgr.shape[1]] = tile_bgr
            tile_bgr = pad

        try:
            masks = amg.generate(cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB))
        except Exception:
            continue

        for m in masks:
            area_px2 = float(m["area"])
            pred_iou = float(m["predicted_iou"])
            stability = float(m["stability_score"])
            if area_px2 < min_area_px or area_px2 > max_area_px:
                continue
            if pred_iou < conf_thresh:
                continue
            poly = _mask_to_polygon(m["segmentation"], (tx, ty))
            if poly is None or len(poly) < 3:
                continue
            bx, by, bw, bh = m["bbox"]
            circ = _circularity(poly)
            raw.append({
                "cx_px": tx + bx + bw / 2.0,
                "cy_px": ty + by + bh / 2.0,
                "bbox_px": (tx + bx, ty + by, bw, bh),
                "area_px2": area_px2,
                "circularity": circ,
                "polygon": poly,
                "confidence": pred_iou * stability,
                "stability_score": stability,
                "tile_origin": (tx, ty),
                "species_id": None,
                "species_uncertain": True,
            })
    return raw


# ---------------------------------------------------------------------------
# Build the SAM2 AMG (call once per session)
# ---------------------------------------------------------------------------

def build_amg(
    weights_path: Path,
    device: str = "mps",
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.75,
    stability_score_thresh: float = 0.85,
) -> object:
    """
    Load SAM2 large and return a configured SAM2AutomaticMaskGenerator.
    Call this once and reuse the returned amg across images.
    """
    import torch
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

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

    amg = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=points_per_side,
        points_per_batch=64,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        stability_score_offset=1.0,
        mask_threshold=0.0,
        box_nms_thresh=0.7,
        crop_n_layers=0,         # we do our own tiling
        min_mask_region_area=20, # px in tile space
    )
    return amg


# ---------------------------------------------------------------------------
# Visualisation helper
# ---------------------------------------------------------------------------

def draw_detections(
    img_bgr: np.ndarray,
    detections: list[BarnacleDetection],
    species_display_colors: dict,  # {species_id: (B, G, R)}
    scale: float = 0.25,
) -> np.ndarray:
    """Return a downscaled image with barnacle outlines and centroids drawn."""
    vis = img_bgr.copy()
    uncertain_color = (0, 165, 255)  # orange for uncertain
    for d in detections:
        color = uncertain_color if d.species_uncertain else \
                species_display_colors.get(d.species_id, (128, 128, 128))
        pts = np.array(d.mask_polygon, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=3)
        cv2.circle(vis, (int(d.centroid_x_px), int(d.centroid_y_px)),
                   radius=5, color=color, thickness=-1)
    h, w = vis.shape[:2]
    return cv2.resize(vis, (int(w * scale), int(h * scale)))
