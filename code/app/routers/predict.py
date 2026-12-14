"""Predict router — trigger barnacle detection on one image (background task)."""
import json
import re
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.orm import Session

from code.data.database import Annotation, Image, PlateGeometry, SessionLocal, get_db
from code.ml.barnacle_detector import YOLO_BEST, detect_barnacles
from code.ml.plate_segmenter import segment_plate

ROOT = Path(__file__).parent.parent.parent.parent
IMAGES_DIR = ROOT / "images"
SETTINGS_PATH = ROOT / "data" / "settings.json"
WEIGHTS = ROOT / "models" / "sam2" / "sam2.1_hiera_large.pt"

router = APIRouter()

# Shared OCR reader — loaded lazily
_ocr_reader = None


def _get_ocr():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _ocr_reader


# Shared predictor — loaded once on first use and reused across requests
_predictor = None
_predictor_device = None


def _get_predictor():
    global _predictor, _predictor_device
    if _predictor is None:
        from code.ml.mask_generator import build_predictor
        _predictor = build_predictor(WEIGHTS, device="auto")
    return _predictor


# ---------------------------------------------------------------------------
# Trigger prediction (background)
# ---------------------------------------------------------------------------

@router.post("/{image_id}")
def trigger_prediction(
    image_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    if img.processing_status and img.processing_status.startswith("processing"):
        raise HTTPException(status_code=409, detail="Prediction already running for this image")

    has_imported = db.query(Annotation).filter_by(image_id=image_id, source="imported").first()
    if has_imported:
        raise HTTPException(
            status_code=409,
            detail="This plate has imported (hand-annotated) annotations. Detection would duplicate them. Use the imported annotations directly."
        )

    img.processing_status = "processing"
    db.commit()
    background_tasks.add_task(_run_prediction, image_id)
    return {"image_id": image_id, "status": "started"}


# ---------------------------------------------------------------------------
# Prediction status
# ---------------------------------------------------------------------------

@router.get("/{image_id}/status")
def prediction_status(image_id: int, db: Session = Depends(get_db)):
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    ann_count = db.query(Annotation).filter_by(image_id=image_id).count()
    uncertain = db.query(Annotation).filter_by(
        image_id=image_id, species_uncertain=True, flagged=False,
    ).count()
    return {
        "image_id": image_id,
        "processing_status": img.processing_status,
        "review_status": img.review_status,
        "annotation_count": ann_count,
        "uncertain_count": uncertain,
    }


# ---------------------------------------------------------------------------
# Plate segmentation only (fast — no SAM2)
# ---------------------------------------------------------------------------

@router.post("/{image_id}/segment-plate")
def segment_plate_route(image_id: int, db: Session = Depends(get_db)):
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")

    img_path = IMAGES_DIR / img.filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image file not on disk")

    with open(SETTINGS_PATH) as f:
        settings = json.load(f)

    plate_cfg = settings.get("plate", {})
    result = segment_plate(
        img_path,
        plate_width_mm=plate_cfg.get("width_mm"),
        plate_height_mm=plate_cfg.get("height_mm"),
        washer_diameter_mm=plate_cfg.get("washer_diameter_mm"),
        edge_margin_mm=plate_cfg.get("edge_exclusion_margin_mm", 0.0) or 0.0,
    )

    # Save or update geometry record
    geom = db.query(PlateGeometry).filter_by(image_id=image_id).first()
    if geom is None:
        geom = PlateGeometry(image_id=image_id)
        db.add(geom)

    geom.plate_corners_json = json.dumps(result.plate_corners)
    geom.plate_area_px = float(result.plate_area_px)
    geom.washer_area_px = float(result.washer_area_px) if result.washer_area_px else None
    if result.washer:
        geom.washer_json = json.dumps({
            "cx": result.washer.cx_px,
            "cy": result.washer.cy_px,
            "radius": result.washer.radius_px,
        })
    geom.affine_transform_json = json.dumps(result.affine_transform) if result.affine_transform is not None else None
    geom.effective_area_px = float(result.effective_area_px) if result.effective_area_px else None
    geom.px_per_mm = result.px_per_mm
    geom.plate_area_mm2 = result.plate_area_mm2
    geom.washer_area_mm2 = result.washer_area_mm2
    geom.edge_margin_area_mm2 = result.edge_margin_area_mm2
    geom.effective_area_mm2 = result.effective_area_mm2
    db.commit()

    return {
        "image_id": image_id,
        "plate_corners": result.plate_corners,
        "washer": json.loads(geom.washer_json) if geom.washer_json else None,
        "plate_area_px": geom.plate_area_px,
        "effective_area_px": geom.effective_area_px,
    }


# ---------------------------------------------------------------------------
# Quality check (blur, exposure, plate/washer detection)
# ---------------------------------------------------------------------------

@router.get("/{image_id}/quality-check")
def quality_check(image_id: int, db: Session = Depends(get_db)):
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    img_path = IMAGES_DIR / img.filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image file not on disk")

    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise HTTPException(status_code=422, detail="Cannot read image")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Downsample to 1024px wide before Laplacian — otherwise full-res score is artificially low
    scale = min(1.0, 1024.0 / gray.shape[1])
    small = cv2.resize(gray, (0, 0), fx=scale, fy=scale) if scale < 1.0 else gray
    blur_score = float(cv2.Laplacian(small, cv2.CV_64F).var())
    blur_ok = blur_score > 20.0

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    total = gray.size
    dark_frac = float(hist[:20].sum() / total)
    bright_frac = float(hist[235:].sum() / total)
    exposure_ok = dark_frac < 0.3 and bright_frac < 0.1

    geom = db.query(PlateGeometry).filter_by(image_id=image_id).first()
    plate_found = geom is not None and geom.plate_corners_json is not None
    washer_found = geom is not None and geom.washer_json is not None

    checks = {
        "blur": {"ok": blur_ok, "value": round(blur_score, 1), "threshold": 20.0,
                 "note": "Laplacian variance on 1024px thumbnail — higher = sharper"},
        "exposure": {"ok": exposure_ok, "dark_fraction": round(dark_frac, 3),
                     "bright_fraction": round(bright_frac, 3)},
        "plate_found": {"ok": plate_found},
        "washer_found": {"ok": washer_found},
    }
    all_ok = all(v["ok"] for v in checks.values())
    return {"all_ok": all_ok, "checks": checks}


# ---------------------------------------------------------------------------
# OCR — read plate label and cross-validate with filename
# ---------------------------------------------------------------------------

@router.get("/{image_id}/ocr")
def ocr_plate_label(image_id: int, db: Session = Depends(get_db)):
    """
    Read the plate label (top-right white rectangle) with EasyOCR and
    compare against the parsed filename stem.  Returns ocr_text, filename_id,
    and a mismatch flag so the UI can warn the researcher.
    """
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    img_path = IMAGES_DIR / img.filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image file not on disk")

    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise HTTPException(status_code=422, detail="Cannot read image")

    # Crop top-right 20% × 15% — typical label location
    h, w = bgr.shape[:2]
    crop = bgr[:int(h * 0.15), int(w * 0.80):]

    try:
        reader = _get_ocr()
        results = reader.readtext(crop, detail=0, paragraph=False)
        ocr_raw = " ".join(results).strip()
        # Keep only alphanumeric characters for ID matching
        ocr_id = re.sub(r"[^A-Za-z0-9]", "", ocr_raw).upper()
    except Exception as e:
        ocr_raw = ""
        ocr_id = ""

    filename_id = re.sub(r"[^A-Za-z0-9]", "", Path(img.filename).stem).upper()
    # OCR can mis-read 0/O, 1/I — treat as match if Levenshtein distance ≤ 2
    mismatch = False
    match_ratio = 0.0
    if ocr_id and filename_id:
        from difflib import SequenceMatcher
        matcher = SequenceMatcher(None, ocr_id, filename_id)
        match_ratio = matcher.ratio()
        mismatch = match_ratio < 0.75

    return {
        "image_id": image_id,
        "ocr_text": ocr_raw,
        "ocr_id": ocr_id,
        "filename_id": filename_id,
        "mismatch": mismatch,
        "match_ratio": round(match_ratio, 2),
    }


# ---------------------------------------------------------------------------
# Background task implementation
# ---------------------------------------------------------------------------

def _run_prediction(image_id: int):
    db = SessionLocal()
    try:
        img = db.query(Image).filter(Image.id == image_id).first()
        if img is None:
            return

        img_path = IMAGES_DIR / img.filename
        if not img_path.exists():
            img.processing_status = "error_file_missing"
            db.commit()
            return

        with open(SETTINGS_PATH) as f:
            settings = json.load(f)
        species_list = settings["species"]

        # 1. Plate segmentation
        img.processing_status = "processing:plate"
        db.commit()
        plate_cfg = settings.get("plate", {})
        try:
            seg = segment_plate(
                img_path,
                plate_width_mm=plate_cfg.get("width_mm"),
                plate_height_mm=plate_cfg.get("height_mm"),
                washer_diameter_mm=plate_cfg.get("washer_diameter_mm"),
                edge_margin_mm=plate_cfg.get("edge_exclusion_margin_mm", 0.0) or 0.0,
            )
        except Exception as e:
            img.processing_status = f"plate_detection_failed"
            db.commit()
            return

        # Persist geometry
        geom = db.query(PlateGeometry).filter_by(image_id=image_id).first()
        if geom is None:
            geom = PlateGeometry(image_id=image_id)
            db.add(geom)
        geom.plate_corners_json = json.dumps(seg.plate_corners)
        geom.plate_area_px = float(seg.plate_area_px)
        if seg.washer:
            geom.washer_json = json.dumps({
                "cx": seg.washer.cx_px,
                "cy": seg.washer.cy_px,
                "radius": seg.washer.radius_px,
            })
            geom.washer_area_px = float(seg.washer_area_px) if seg.washer_area_px else None
        geom.affine_transform_json = json.dumps(seg.affine_transform) if seg.affine_transform is not None else None
        geom.effective_area_px = float(seg.effective_area_px) if seg.effective_area_px else None
        geom.px_per_mm = seg.px_per_mm
        geom.plate_area_mm2 = seg.plate_area_mm2
        geom.washer_area_mm2 = seg.washer_area_mm2
        geom.edge_margin_area_mm2 = seg.edge_margin_area_mm2
        geom.effective_area_mm2 = seg.effective_area_mm2
        db.flush()

        # 2. Barnacle detection (Phase B via YOLO if weights exist, else Phase A via SAM2 AMG)
        yolo_weights = YOLO_BEST if YOLO_BEST.exists() else None
        amg = _get_predictor() if yolo_weights is None else None

        if yolo_weights is not None or amg is not None:
            # Retrieve geometry values needed by detect_barnacles
            plate_corners_list = json.loads(geom.plate_corners_json) if geom.plate_corners_json else None
            washer_data = json.loads(geom.washer_json) if geom.washer_json else None

            if plate_corners_list is not None:
                plate_corners_arr = np.array(plate_corners_list, dtype=np.float32)
                washer_cx = washer_data["cx"] if washer_data else None
                washer_cy = washer_data["cy"] if washer_data else None
                washer_r  = washer_data["radius"] if washer_data else None
                px_per_mm = geom.px_per_mm
                affine_tf = json.loads(geom.affine_transform_json) if geom.affine_transform_json else None

                img.processing_status = "processing:barnacles"
                db.commit()
                try:
                    detections = detect_barnacles(
                        img_path=img_path,
                        plate_corners=plate_corners_arr,
                        washer_cx_px=washer_cx,
                        washer_cy_px=washer_cy,
                        washer_radius_px=washer_r,
                        px_per_mm=px_per_mm,
                        affine_transform=affine_tf,
                        species_list=species_list,
                        settings=settings,
                        amg=amg,
                        yolo_weights=yolo_weights,
                    )
                except Exception as det_exc:
                    img.processing_status = f"error_detection: {str(det_exc)[:200]}"
                    db.commit()
                    return

                # Remove any existing machine predictions (keep 'imported' and 'manual')
                db.query(Annotation).filter(
                    Annotation.image_id == image_id,
                    Annotation.source.notin_(["imported", "manual"]),
                ).delete(synchronize_session=False)
                db.flush()

                model_ver = "barnacle_seg_v3" if yolo_weights is not None else "sam2_amg"
                for d in detections:
                    db.add(Annotation(
                        image_id=image_id,
                        species_id=d.species_id,
                        x_px=d.centroid_x_px,
                        y_px=d.centroid_y_px,
                        x_mm=d.centroid_x_mm,
                        y_mm=d.centroid_y_mm,
                        mask_polygon_json=json.dumps(d.mask_polygon),
                        area_px2=d.area_px2,
                        area_mm2=d.area_mm2,
                        equivalent_diameter_mm=d.equivalent_diameter_mm,
                        source="predicted_v3" if yolo_weights is not None else "predicted",
                        model_version=model_ver,
                        confidence=d.confidence,
                        species_uncertain=d.species_uncertain,
                    ))

        # Mark as processed
        img.processing_status = "success"
        img.review_status = "processed"
        db.commit()

    except Exception as exc:
        db.rollback()
        db.query(Image).filter(Image.id == image_id).update(
            {"processing_status": f"error: {str(exc)[:200]}"}
        )
        db.commit()
    finally:
        db.close()
