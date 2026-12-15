"""Images router — upload, list, tile server, status updates."""
import hashlib
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image as PILImage
from pydantic import BaseModel
from sqlalchemy.orm import Session

from sqlalchemy import or_

from code.data.database import Annotation, Image, PlateGeometry, SessionLocal, get_db
from code.app.routers.utils import load_conf_threshold as _load_conf_threshold

ROOT = Path(__file__).parent.parent.parent.parent
IMAGES_DIR = ROOT / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


router = APIRouter()


# ---------------------------------------------------------------------------
# Pydantic response schemas
# ---------------------------------------------------------------------------

class ImageSummary(BaseModel):
    id: int
    filename: str
    plate_id: Optional[str]
    trial: Optional[int]
    site_letter: Optional[str]
    treatment_code: Optional[int]
    plate_num: Optional[int]
    placement: Optional[str]
    review_status: str
    quality_flag: bool
    annotation_count: int
    uncertain_count: int
    has_geometry: bool

    class Config:
        from_attributes = True


class ImageDetail(ImageSummary):
    capture_date: Optional[datetime]
    width: Optional[int]
    height: Optional[int]
    geometry: Optional[dict]


# ---------------------------------------------------------------------------
# List images
# ---------------------------------------------------------------------------

@router.get("", response_model=list[ImageSummary])
def list_images(
    status: Optional[str] = None,
    db: Session = Depends(get_db),
):
    q = db.query(Image)
    if status:
        q = q.filter(Image.review_status == status)
    rows = q.order_by(Image.filename).all()
    conf_thresh = _load_conf_threshold()
    result = []
    for img in rows:
        ann_count = db.query(Annotation).filter_by(image_id=img.id, flagged=False).filter(
            or_(Annotation.confidence == None, Annotation.confidence >= conf_thresh)
        ).count()
        uncertain = db.query(Annotation).filter_by(image_id=img.id, species_uncertain=True, flagged=False).filter(
            or_(Annotation.confidence == None, Annotation.confidence >= conf_thresh)
        ).count()
        geom = db.query(PlateGeometry).filter_by(image_id=img.id).first()
        result.append(ImageSummary(
            id=img.id,
            filename=img.filename,
            plate_id=img.plate_id,
            trial=img.trial,
            site_letter=img.site_letter,
            treatment_code=img.treatment_code,
            plate_num=img.plate_num,
            placement=img.placement,
            review_status=img.review_status,
            quality_flag=img.quality_flag or False,
            annotation_count=ann_count,
            uncertain_count=uncertain,
            has_geometry=geom is not None,
        ))
    return result


# ---------------------------------------------------------------------------
# Get single image detail
# ---------------------------------------------------------------------------

@router.get("/{image_id}", response_model=ImageDetail)
def get_image(image_id: int, db: Session = Depends(get_db)):
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    conf_thresh = _load_conf_threshold()
    ann_count = db.query(Annotation).filter_by(image_id=img.id, flagged=False).filter(
        or_(Annotation.confidence == None, Annotation.confidence >= conf_thresh)
    ).count()
    uncertain = db.query(Annotation).filter_by(image_id=img.id, species_uncertain=True, flagged=False).filter(
        or_(Annotation.confidence == None, Annotation.confidence >= conf_thresh)
    ).count()
    geom = db.query(PlateGeometry).filter_by(image_id=img.id).first()
    geom_dict = None
    if geom:
        geom_dict = {
            "plate_area_px": geom.plate_area_px,
            "effective_area_px": geom.effective_area_px,
            "px_per_mm": geom.px_per_mm,
            "plate_width_mm": geom.plate_width_mm,
            "plate_height_mm": geom.plate_height_mm,
            "effective_area_mm2": geom.effective_area_mm2,
            "plate_corners_json": geom.plate_corners_json,
            "washer_json": geom.washer_json,
        }
    # Read image dimensions from JPEG header (PIL reads header only, no full decode)
    img_w: Optional[int] = None
    img_h: Optional[int] = None
    img_path = IMAGES_DIR / img.filename
    if img_path.exists():
        try:
            with PILImage.open(img_path) as pil:
                img_w, img_h = pil.size
        except Exception:
            pass
    return ImageDetail(
        id=img.id,
        filename=img.filename,
        plate_id=img.plate_id,
        trial=img.trial,
        site_letter=img.site_letter,
        treatment_code=img.treatment_code,
        plate_num=img.plate_num,
        placement=img.placement,
        review_status=img.review_status,
        quality_flag=img.quality_flag or False,
        annotation_count=ann_count,
        uncertain_count=uncertain,
        has_geometry=geom is not None,
        geometry=geom_dict,
        capture_date=img.capture_date,
        width=img_w,
        height=img_h,
    )


# ---------------------------------------------------------------------------
# Upload image
# ---------------------------------------------------------------------------

@router.post("/upload", status_code=201)
async def upload_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if not file.filename.lower().endswith((".jpg", ".jpeg")):
        raise HTTPException(status_code=400, detail="Only JPEG files are accepted")

    dest = IMAGES_DIR / file.filename
    data = await file.read()

    # Duplicate check
    md5 = hashlib.md5(data).hexdigest()
    existing = db.query(Image).filter(Image.file_hash == md5).first()
    if existing:
        raise HTTPException(
            status_code=409,
            detail=f"Duplicate image (matches {existing.filename})",
        )

    dest.write_bytes(data)

    # Parse plate ID and metadata from filename stem
    stem = Path(file.filename).stem.upper()
    img_rec = Image(
        filename=file.filename,
        plate_id=stem,
        file_hash=md5,
        review_status="unprocessed",
    )
    # Filename convention: e.g. 1B08N → trial=1 site_letter=B treatment_code=0 plate_num=8 placement=N
    # Regex: ^(\d)([A-Z])([01])(\d{1,2})([A-Z])$
    _STEM_RE = re.compile(r"^(\d)([A-Z])([01])(\d{1,2})([A-Z])$")
    m = _STEM_RE.match(stem)
    if m:
        img_rec.trial = int(m.group(1))
        img_rec.site_letter = m.group(2)
        img_rec.treatment_code = int(m.group(3))
        img_rec.plate_num = int(m.group(4))
        img_rec.placement = m.group(5)

    db.add(img_rec)
    db.commit()
    db.refresh(img_rec)
    return {"id": img_rec.id, "filename": img_rec.filename, "plate_id": img_rec.plate_id}


# ---------------------------------------------------------------------------
# Update image review status
# ---------------------------------------------------------------------------

class StatusUpdate(BaseModel):
    status: str   # reviewed | confirmed_zero | excluded | unprocessed


@router.put("/{image_id}/status")
def update_status(
    image_id: int,
    body: StatusUpdate,
    db: Session = Depends(get_db),
):
    valid = {"reviewed", "confirmed_zero", "excluded", "unprocessed", "annotated"}
    if body.status not in valid:
        raise HTTPException(status_code=400, detail=f"Invalid status '{body.status}'")
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")

    # Cannot mark reviewed if uncertain barnacles remain
    if body.status == "reviewed":
        uncertain = db.query(Annotation).filter_by(
            image_id=image_id, species_uncertain=True, flagged=False,
        ).count()
        if uncertain > 0:
            raise HTTPException(
                status_code=422,
                detail=f"Cannot mark reviewed: {uncertain} barnacles still need species confirmation",
            )

    img.review_status = body.status
    db.commit()
    return {"id": image_id, "status": body.status}


# ---------------------------------------------------------------------------
# Overview image — full image downscaled to max_px wide, correct aspect ratio.
# Used as the review canvas background (no padding squash).
# ---------------------------------------------------------------------------

@router.get("/{image_id}/overview.jpg")
def get_overview(
    image_id: int,
    max_px: int = 1024,
    db: Session = Depends(get_db),
):
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    img_path = IMAGES_DIR / img.filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image file not found on disk")

    full = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if full is None:
        raise HTTPException(status_code=500, detail="Cannot decode image")

    img_h, img_w = full.shape[:2]
    scale = min(1.0, max_px / img_w)
    if scale < 1.0:
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)
        overview = cv2.resize(full, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        overview = full

    _, buf = cv2.imencode(".jpg", overview, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return Response(
        content=buf.tobytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "max-age=3600"},
    )


# ---------------------------------------------------------------------------
# Tile server — serves 256×256 JPEG tiles for the review canvas
# Tiles are generated on-the-fly (no pre-tiling required, but slow at scale)
# ---------------------------------------------------------------------------

@router.get("/{image_id}/tile/{z}/{x}/{y}.jpg")
def get_tile(
    image_id: int,
    z: int,
    x: int,
    y: int,
    db: Session = Depends(get_db),
):
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")

    img_path = IMAGES_DIR / img.filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image file not found on disk")

    # z=0: full image at 256px; z=1: 512px; z=4: 5408px (native)
    # Tile size is 256×256
    TILE_SIZE = 256
    full = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if full is None:
        raise HTTPException(status_code=500, detail="Cannot decode image")

    img_h, img_w = full.shape[:2]
    # Scale factor for this zoom level: 2**z * TILE_SIZE gives view width
    view_w = TILE_SIZE * (2 ** z)
    scale = view_w / img_w
    view_h = int(img_h * scale)

    resized = cv2.resize(full, (view_w, view_h), interpolation=cv2.INTER_AREA)

    # Crop the tile at (x,y)
    tx, ty = x * TILE_SIZE, y * TILE_SIZE
    tile = resized[ty:ty + TILE_SIZE, tx:tx + TILE_SIZE]
    if tile.size == 0:
        # Return blank tile
        tile = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)

    # Pad if smaller (edge tiles)
    if tile.shape[0] < TILE_SIZE or tile.shape[1] < TILE_SIZE:
        pad = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
        pad[:tile.shape[0], :tile.shape[1]] = tile
        tile = pad

    _, buf = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(content=buf.tobytes(), media_type="image/jpeg")


# ---------------------------------------------------------------------------
# Quality flag
# ---------------------------------------------------------------------------

class QualityFlagUpdate(BaseModel):
    flagged: bool
    reason: Optional[str] = None


@router.put("/{image_id}/quality-flag")
def update_quality_flag(
    image_id: int,
    body: QualityFlagUpdate,
    db: Session = Depends(get_db),
):
    img = db.query(Image).filter(Image.id == image_id).first()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    img.quality_flag = body.flagged
    img.quality_flag_reason = body.reason
    db.commit()
    return {"id": image_id, "quality_flag": body.flagged}
