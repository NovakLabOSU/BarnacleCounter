"""Annotations router — CRUD for barnacle annotations, with audit logging."""
import functools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from code.data.database import Annotation, AuditLog, Image, SessionLocal, get_db

ROOT = Path(__file__).parent.parent.parent.parent
IMAGES_DIR = ROOT / "images"
SETTINGS_PATH = ROOT / "data" / "settings.json"


def _species_color_map_bgr() -> dict:
    """Return {species_id: (B, G, R)} from settings.json active species.
    When only one species is active, all species_ids map to that colour so
    annotations stored with an old species_id don't render as a second colour."""
    try:
        s = json.loads(SETTINGS_PATH.read_text())
        all_species = s.get("species", [])
        active = [sp for sp in all_species if sp.get("active", True)]

        def hex_to_bgr(hex_color):
            h = hex_color.lstrip("#")
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return (b, g, r)

        if len(active) == 1:
            single = hex_to_bgr(active[0].get("display_color_hex", "#888888"))
            return {sp["id"]: single for sp in all_species}

        return {sp["id"]: hex_to_bgr(sp.get("display_color_hex", "#888888"))
                for sp in active}
    except Exception:
        return {}

# Small LRU cache for half-resolution images to speed up batch crop requests.
# Each half-res image is ~14 MB; cache 4 = ~56 MB max.
@functools.lru_cache(maxsize=4)
def _load_half_res(path: str, mtime: float):
    full = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if full is None:
        return None
    h, w = full.shape[:2]
    return cv2.resize(full, (w // 2, h // 2), interpolation=cv2.INTER_AREA)

router = APIRouter()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class AnnotationOut(BaseModel):
    id: int
    image_id: int
    species_id: Optional[int]
    x_px: Optional[float]
    y_px: Optional[float]
    x_mm: Optional[float]
    y_mm: Optional[float]
    area_px2: Optional[float]
    area_mm2: Optional[float]
    equivalent_diameter_mm: Optional[float]
    mask_polygon_json: Optional[str]
    source: str
    confidence: Optional[float]
    species_uncertain: bool
    reviewer_confirmed: bool
    flagged: bool

    class Config:
        from_attributes = True


class AnnotationCreate(BaseModel):
    species_id: Optional[int] = None
    x_px: float
    y_px: float
    x_mm: Optional[float] = None
    y_mm: Optional[float] = None
    source: str = "manual"
    reviewer_id: Optional[str] = None


class AnnotationUpdate(BaseModel):
    species_id: Optional[int] = None
    x_px: Optional[float] = None
    y_px: Optional[float] = None
    species_uncertain: Optional[bool] = None
    reviewer_confirmed: Optional[bool] = None
    flagged: Optional[bool] = None
    reviewer_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Browse / grid — paginated list of annotations across all images.
# MUST be registered before /{annotation_id} to avoid int-parse conflict.
# ---------------------------------------------------------------------------

@router.get("/browse")
def browse_annotations(
    species_id: Optional[int] = None,
    image_id: Optional[int] = None,
    uncertain: Optional[bool] = None,
    confirmed: Optional[bool] = None,
    source: Optional[str] = None,
    flagged: bool = False,
    sort: str = "uncertain_first",   # uncertain_first | confidence_asc | id_desc
    limit: int = 100,
    offset: int = 0,
    min_confidence: Optional[float] = None,
    max_confidence: Optional[float] = None,
    db: Session = Depends(get_db),
):
    q = db.query(Annotation, Image.plate_id, Image.filename).join(
        Image, Annotation.image_id == Image.id
    ).filter(Annotation.flagged == flagged)

    if species_id is not None:
        q = q.filter(Annotation.species_id == species_id)
    if image_id is not None:
        q = q.filter(Annotation.image_id == image_id)
    if uncertain is not None:
        q = q.filter(Annotation.species_uncertain == uncertain)
    if confirmed is not None:
        q = q.filter(Annotation.reviewer_confirmed == confirmed)
    if source is not None:
        q = q.filter(Annotation.source == source)
    if min_confidence is not None:
        q = q.filter(Annotation.confidence >= min_confidence)
    if max_confidence is not None:
        q = q.filter(Annotation.confidence < max_confidence)

    if sort == "confidence_asc":
        q = q.order_by(Annotation.confidence.is_(None).asc(), Annotation.confidence.asc())
    else:  # id_desc — most recently added
        q = q.order_by(Annotation.id.desc())

    total = q.count()
    rows = q.offset(offset).limit(limit).all()

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": [
            {
                "id": ann.id,
                "image_id": ann.image_id,
                "plate_id": plate_id,
                "species_id": ann.species_id,
                "species_uncertain": ann.species_uncertain,
                "reviewer_confirmed": ann.reviewer_confirmed,
                "area_px2": ann.area_px2,
                "confidence": ann.confidence,
                "x_px": ann.x_px,
                "y_px": ann.y_px,
            }
            for ann, plate_id, filename in rows
        ],
    }


# ---------------------------------------------------------------------------
# List annotations for an image
# ---------------------------------------------------------------------------

@router.get("/image/{image_id}", response_model=list[AnnotationOut])
def list_annotations(image_id: int, db: Session = Depends(get_db)):
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    return db.query(Annotation).filter_by(image_id=image_id).all()


# ---------------------------------------------------------------------------
# Get single annotation
# ---------------------------------------------------------------------------

@router.get("/{annotation_id}", response_model=AnnotationOut)
def get_annotation(annotation_id: int, db: Session = Depends(get_db)):
    ann = db.query(Annotation).filter(Annotation.id == annotation_id).first()
    if not ann:
        raise HTTPException(status_code=404, detail="Annotation not found")
    return ann


# ---------------------------------------------------------------------------
# Add annotation to an image
# ---------------------------------------------------------------------------

@router.post("/image/{image_id}", response_model=AnnotationOut, status_code=201)
def create_annotation(
    image_id: int,
    body: AnnotationCreate,
    db: Session = Depends(get_db),
):
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")

    ann = Annotation(
        image_id=image_id,
        species_id=body.species_id,
        x_px=body.x_px,
        y_px=body.y_px,
        x_mm=body.x_mm,
        y_mm=body.y_mm,
        source=body.source,
        species_uncertain=(body.species_id is None),
        reviewer_id=body.reviewer_id,
    )
    db.add(ann)
    db.flush()

    _audit(db, "add", image_id=image_id, annotation_id=ann.id,
           reviewer_id=body.reviewer_id,
           new_val={"x_px": body.x_px, "y_px": body.y_px, "species_id": body.species_id})
    db.commit()
    db.refresh(ann)
    return ann


# ---------------------------------------------------------------------------
# Update annotation
# ---------------------------------------------------------------------------

@router.put("/{annotation_id}", response_model=AnnotationOut)
def update_annotation(
    annotation_id: int,
    body: AnnotationUpdate,
    db: Session = Depends(get_db),
):
    ann = db.query(Annotation).filter(Annotation.id == annotation_id).first()
    if not ann:
        raise HTTPException(status_code=404, detail="Annotation not found")

    old_val = {
        "species_id": ann.species_id,
        "x_px": ann.x_px,
        "y_px": ann.y_px,
        "species_uncertain": ann.species_uncertain,
    }

    action = "edit"
    if body.species_id is not None and body.species_id != ann.species_id:
        ann.species_id = body.species_id
        action = "change_species"
    if body.x_px is not None:
        ann.x_px = body.x_px
        action = "change_position" if action == "edit" else action
    if body.y_px is not None:
        ann.y_px = body.y_px
        if action == "edit":
            action = "change_position"
    if body.species_uncertain is not None:
        ann.species_uncertain = body.species_uncertain
    if body.reviewer_confirmed is not None:
        ann.reviewer_confirmed = body.reviewer_confirmed
        if body.reviewer_confirmed:
            action = "confirm_species"
    if body.flagged is not None:
        ann.flagged = body.flagged
    if body.reviewer_id is not None:
        ann.reviewer_id = body.reviewer_id

    new_val = {
        "species_id": ann.species_id,
        "x_px": ann.x_px,
        "y_px": ann.y_px,
        "species_uncertain": ann.species_uncertain,
    }
    _audit(db, action, image_id=ann.image_id, annotation_id=ann.id,
           reviewer_id=body.reviewer_id, old_val=old_val, new_val=new_val)
    db.commit()
    db.refresh(ann)
    return ann


# ---------------------------------------------------------------------------
# Confirm species for an uncertain annotation
# ---------------------------------------------------------------------------

@router.post("/{annotation_id}/confirm")
def confirm_species(
    annotation_id: int,
    body: AnnotationUpdate,
    db: Session = Depends(get_db),
):
    ann = db.query(Annotation).filter(Annotation.id == annotation_id).first()
    if not ann:
        raise HTTPException(status_code=404, detail="Annotation not found")
    if body.species_id is None:
        raise HTTPException(status_code=400, detail="species_id required for confirmation")

    old_species = ann.species_id
    ann.species_id = body.species_id
    ann.species_uncertain = False
    ann.reviewer_confirmed = True
    if body.reviewer_id:
        ann.reviewer_id = body.reviewer_id

    _audit(db, "confirm_species", image_id=ann.image_id, annotation_id=ann.id,
           reviewer_id=body.reviewer_id,
           old_val={"species_id": old_species},
           new_val={"species_id": body.species_id})
    db.commit()
    return {"id": annotation_id, "species_id": body.species_id, "confirmed": True}


# ---------------------------------------------------------------------------
# Delete annotation
# ---------------------------------------------------------------------------

@router.delete("/{annotation_id}", status_code=204)
def delete_annotation(
    annotation_id: int,
    reviewer_id: Optional[str] = None,
    db: Session = Depends(get_db),
):
    ann = db.query(Annotation).filter(Annotation.id == annotation_id).first()
    if not ann:
        raise HTTPException(status_code=404, detail="Annotation not found")
    _audit(db, "delete", image_id=ann.image_id, annotation_id=ann.id,
           reviewer_id=reviewer_id,
           old_val={"x_px": ann.x_px, "y_px": ann.y_px, "species_id": ann.species_id})
    db.delete(ann)
    db.commit()


# ---------------------------------------------------------------------------
# Bulk uncertain count for an image
# ---------------------------------------------------------------------------

@router.get("/image/{image_id}/uncertain-count")
def uncertain_count(image_id: int, db: Session = Depends(get_db)):
    n = db.query(Annotation).filter_by(
        image_id=image_id, species_uncertain=True, flagged=False,
    ).count()
    return {"image_id": image_id, "uncertain_count": n}


# ---------------------------------------------------------------------------
# Individual barnacle crop (150×150 at half-resolution ≈ native barnacle size)
# ---------------------------------------------------------------------------

@router.get("/{annotation_id}/crop.jpg")
def get_crop(annotation_id: int, size: int = 30, db: Session = Depends(get_db)):
    """Serve a tight crop centred on a single barnacle at half-resolution.

    Default size=30 half-res px = 60 full-res px (~2 barnacle spacings).
    A coloured circle marks the target barnacle at centre. The crop is
    upscaled 4× before encoding so grid thumbnails look sharp at 130 px.
    """
    ann = db.query(Annotation).filter(Annotation.id == annotation_id).first()
    if not ann:
        raise HTTPException(status_code=404, detail="Annotation not found")
    if ann.x_px is None or ann.y_px is None:
        raise HTTPException(status_code=422, detail="Annotation has no position")

    img_rec = db.query(Image).filter(Image.id == ann.image_id).first()
    if not img_rec:
        raise HTTPException(status_code=404, detail="Image not found")

    img_path = IMAGES_DIR / img_rec.filename
    half = _load_half_res(str(img_path), img_path.stat().st_mtime)
    if half is None:
        raise HTTPException(status_code=500, detail="Cannot read image")

    # Annotation coords are in full-res pixels; half-res coords are half that.
    cx = int(ann.x_px / 2)
    cy = int(ann.y_px / 2)
    half_size = size // 2
    h, w = half.shape[:2]

    x0 = max(0, cx - half_size)
    y0 = max(0, cy - half_size)
    x1 = min(w, cx + half_size)
    y1 = min(h, cy + half_size)

    crop = half[y0:y1, x0:x1].copy()

    # Pad to exact size if near edge
    if crop.shape[0] != size or crop.shape[1] != size:
        pad = np.zeros((size, size, 3), dtype=np.uint8)
        pad[:crop.shape[0], :crop.shape[1]] = crop
        crop = pad

    # Upscale 4× for sharp display at ~130 px grid thumbnails
    display_size = size * 4
    crop = cv2.resize(crop, (display_size, display_size), interpolation=cv2.INTER_NEAREST)

    # Draw a coloured crosshair so the target barnacle is unambiguous.
    # Colour is read from settings.json (species display colour → BGR).
    color = _species_color_map_bgr().get(ann.species_id, (200, 200, 200))
    cx_d, cy_d = display_size // 2, display_size // 2
    r = max(4, display_size // 10)
    cv2.circle(crop, (cx_d, cy_d), r, color, 1, lineType=cv2.LINE_AA)
    # Short crosshair lines inside the circle
    arm = r // 2
    cv2.line(crop, (cx_d - arm, cy_d), (cx_d + arm, cy_d), color, 1, lineType=cv2.LINE_AA)
    cv2.line(crop, (cx_d, cy_d - arm), (cx_d, cy_d + arm), color, 1, lineType=cv2.LINE_AA)

    _, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(content=buf.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=300"})


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _audit(db, action: str, *, image_id=None, annotation_id=None,
           reviewer_id=None, old_val=None, new_val=None):
    db.add(AuditLog(
        timestamp=datetime.now(timezone.utc),
        reviewer_id=reviewer_id,
        image_id=image_id,
        annotation_id=annotation_id,
        action=action,
        old_value_json=json.dumps(old_val) if old_val else None,
        new_value_json=json.dumps(new_val) if new_val else None,
    ))
