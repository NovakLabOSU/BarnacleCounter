"""Export router — summary CSV, per-barnacle CSV, ZIP of annotated images."""
import csv
import io
import json
import math
import random
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response, StreamingResponse
from sqlalchemy.orm import Session

from code.data.database import Annotation, Image, PlateGeometry, Species, SessionLocal, get_db

ROOT = Path(__file__).parent.parent.parent.parent
IMAGES_DIR = ROOT / "images"
EXPORTS_DIR = ROOT / "exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

router = APIRouter()


# ---------------------------------------------------------------------------
# Per-barnacle CSV
# ---------------------------------------------------------------------------

@router.get("/per-barnacle.csv")
def export_per_barnacle(
    treatment: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    q = db.query(Annotation).join(Image, Annotation.image_id == Image.id)
    if treatment:
        q = q.filter(Image.placement == treatment)
    if status:
        q = q.filter(Image.review_status == status)
    anns = q.all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "plate_id", "trial", "site_letter", "treatment_code", "plate_num", "placement",
        "annotation_id", "source",
        "species_id", "species_uncertain", "reviewer_confirmed",
        "centroid_x_px", "centroid_y_px",
        "centroid_x_mm", "centroid_y_mm",
        "area_px2", "area_mm2", "equivalent_diameter_mm",
        "confidence", "flagged",
    ])
    for a in anns:
        img = a.image
        writer.writerow([
            img.plate_id, img.trial, img.site_letter, img.treatment_code, img.plate_num, img.placement,
            a.id, a.source,
            a.species_id, a.species_uncertain, a.reviewer_confirmed,
            a.x_px, a.y_px,
            a.x_mm, a.y_mm,
            a.area_px2, a.area_mm2, a.equivalent_diameter_mm,
            a.confidence, a.flagged,
        ])

    return Response(
        content=buf.getvalue().encode(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=barnacles_per_individual.csv"},
    )


# ---------------------------------------------------------------------------
# Summary CSV (one row per image)
# ---------------------------------------------------------------------------

@router.get("/summary.csv")
def export_summary(
    treatment: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    q = db.query(Image)
    if treatment:
        q = q.filter(Image.placement == treatment)
    if status:
        q = q.filter(Image.review_status == status)
    images = q.order_by(Image.filename).all()

    species_rows = db.query(Species).filter(
        Species.active == True, Species.is_undifferentiated == False,
    ).all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    header = [
        "plate_id", "trial", "site_letter", "treatment_code", "plate_num", "placement",
        "capture_date", "review_status", "quality_flag",
        "total_count", "uncertain_count",
        "plate_area_mm2", "washer_area_mm2", "effective_area_mm2",
        "px_per_mm",
    ]
    for sp in species_rows:
        header += [f"{sp.name}_count", f"{sp.name}_density_per_cm2",
                   f"{sp.name}_mean_area_mm2", f"{sp.name}_mean_diameter_mm"]
    writer.writerow(header)

    for img in images:
        anns = db.query(Annotation).filter_by(image_id=img.id, flagged=False).all()
        geom = db.query(PlateGeometry).filter_by(image_id=img.id).first()

        total = len(anns)
        uncertain = sum(1 for a in anns if a.species_uncertain)
        eff_area_mm2 = geom.effective_area_mm2 if geom else None

        row = [
            img.plate_id, img.trial, img.site_letter, img.treatment_code, img.plate_num, img.placement,
            img.capture_date.isoformat() if img.capture_date else "",
            img.review_status, img.quality_flag or False,
            total, uncertain,
            geom.plate_area_mm2 if geom else None,
            geom.washer_area_mm2 if geom else None,
            eff_area_mm2,
            geom.px_per_mm if geom else None,
        ]

        for sp in species_rows:
            sp_anns = [a for a in anns if a.species_id == sp.id]
            count = len(sp_anns)
            density = (count / (eff_area_mm2 / 100)) if eff_area_mm2 else None
            areas = [a.area_mm2 for a in sp_anns if a.area_mm2]
            mean_area = sum(areas) / len(areas) if areas else None
            mean_diam = (2 * math.sqrt(mean_area / math.pi)) if mean_area else None
            row += [count, density, mean_area, mean_diam]

        writer.writerow(row)

    return Response(
        content=buf.getvalue().encode(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=barnacles_summary.csv"},
    )


# ---------------------------------------------------------------------------
# Annotated image (single image with overlays, half-resolution PNG)
# ---------------------------------------------------------------------------

@router.get("/annotated-image/{image_id}.png")
def export_annotated_image(
    image_id: int,
    scale: float = Query(0.5, ge=0.1, le=1.0),
    db: Session = Depends(get_db),
):
    img_rec = db.query(Image).filter(Image.id == image_id).first()
    if not img_rec:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Image not found")

    img_path = IMAGES_DIR / img_rec.filename
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Image file not on disk")

    anns = db.query(Annotation).filter_by(image_id=image_id, flagged=False).all()
    species_rows = db.query(Species).filter(Species.active == True).all()
    color_map = {sp.id: _hex_to_bgr(sp.display_color_hex) for sp in species_rows}
    uncertain_color = (0, 165, 255)  # orange

    overlay = img_bgr.copy()
    for ann in anns:
        if ann.mask_polygon_json:
            pts = np.array(json.loads(ann.mask_polygon_json), dtype=np.int32).reshape(-1, 1, 2)
            color = uncertain_color if ann.species_uncertain else color_map.get(ann.species_id, (128, 128, 128))
            cv2.fillPoly(overlay, [pts], color)
    vis = cv2.addWeighted(overlay, 0.4, img_bgr, 0.6, 0)

    for ann in anns:
        if ann.x_px and ann.y_px:
            color = uncertain_color if ann.species_uncertain else color_map.get(ann.species_id, (128, 128, 128))
            cv2.circle(vis, (int(ann.x_px), int(ann.y_px)), 6, color, -1)

    h, w = vis.shape[:2]
    out = cv2.resize(vis, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".png", out)

    fname = f"{img_rec.plate_id or img_rec.filename}_annotated.png"
    return Response(
        content=buf.tobytes(),
        media_type="image/png",
        headers={"Content-Disposition": f"attachment; filename={fname}"},
    )


# ---------------------------------------------------------------------------
# ZIP of annotated images
# ---------------------------------------------------------------------------

@router.get("/annotated-images.zip")
def export_annotated_zip(
    treatment: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    q = db.query(Image)
    if treatment:
        q = q.filter(Image.placement == treatment)
    if status:
        q = q.filter(Image.review_status == status)
    images = q.all()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for img_rec in images:
            img_path = IMAGES_DIR / img_rec.filename
            if not img_path.exists():
                continue
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            anns = db.query(Annotation).filter_by(image_id=img_rec.id, flagged=False).all()
            species_rows = db.query(Species).filter(Species.active == True).all()
            color_map = {sp.id: _hex_to_bgr(sp.display_color_hex) for sp in species_rows}
            uncertain_color = (0, 165, 255)
            overlay = img_bgr.copy()
            for ann in anns:
                if ann.mask_polygon_json:
                    pts = np.array(json.loads(ann.mask_polygon_json), dtype=np.int32).reshape(-1, 1, 2)
                    color = uncertain_color if ann.species_uncertain else color_map.get(ann.species_id, (128, 128, 128))
                    cv2.fillPoly(overlay, [pts], color)
            vis = cv2.addWeighted(overlay, 0.4, img_bgr, 0.6, 0)
            h, w = vis.shape[:2]
            out = cv2.resize(vis, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            _, png_buf = cv2.imencode(".png", out)
            stem = Path(img_rec.filename).stem
            zf.writestr(f"{stem}_annotated.png", png_buf.tobytes())

    buf.seek(0)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=annotated_images_{ts}.zip"},
    )


# ---------------------------------------------------------------------------
# Stratified subsample CSV
# ---------------------------------------------------------------------------

@router.get("/subsample.csv")
def export_subsample(
    fraction: float = Query(0.3, ge=0.1, le=1.0),
    treatment: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    """Return a reproducible stratified random sample of the summary data.

    Stratification is by placement × treatment_code × quality_flag.
    Within each stratum, ceil(fraction × n) images are sampled (minimum 1).
    Seed is fixed at 42 for reproducibility.
    """
    q = db.query(Image)
    if treatment:
        q = q.filter(Image.placement == treatment)
    if status:
        q = q.filter(Image.review_status == status)
    images = q.order_by(Image.filename).all()

    # Group into strata
    strata: dict[str, list] = defaultdict(list)
    for img in images:
        placement = img.placement or "unknown"
        trt = str(img.treatment_code) if img.treatment_code is not None else "unknown"
        qf = "true" if img.quality_flag else "false"
        key = f"placement={placement},treatment={trt},algae={qf}"
        strata[key].append(img)

    # Sample within each stratum using a fixed seed
    rng = random.Random(42)
    sampled_rows: list[tuple] = []  # (img, stratum_key)
    for key in sorted(strata.keys()):
        imgs = strata[key]
        n = max(1, math.ceil(len(imgs) * fraction))
        n = min(n, len(imgs))
        for img in rng.sample(imgs, n):
            sampled_rows.append((img, key))

    sampled_rows.sort(key=lambda t: t[0].filename)

    species_rows = db.query(Species).filter(
        Species.active == True, Species.is_undifferentiated == False,
    ).all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    header = [
        "stratum",
        "plate_id", "trial", "site_letter", "treatment_code", "plate_num", "placement",
        "capture_date", "review_status", "quality_flag",
        "total_count", "uncertain_count",
        "plate_area_mm2", "washer_area_mm2", "effective_area_mm2",
        "px_per_mm",
    ]
    for sp in species_rows:
        header += [
            f"{sp.name}_count", f"{sp.name}_density_per_cm2",
            f"{sp.name}_mean_area_mm2", f"{sp.name}_mean_diameter_mm",
        ]
    writer.writerow(header)

    for img, stratum_key in sampled_rows:
        anns = db.query(Annotation).filter_by(image_id=img.id, flagged=False).all()
        geom = db.query(PlateGeometry).filter_by(image_id=img.id).first()

        total = len(anns)
        uncertain = sum(1 for a in anns if a.species_uncertain)
        eff_area_mm2 = geom.effective_area_mm2 if geom else None

        row = [
            stratum_key,
            img.plate_id, img.trial, img.site_letter, img.treatment_code, img.plate_num, img.placement,
            img.capture_date.isoformat() if img.capture_date else "",
            img.review_status, img.quality_flag or False,
            total, uncertain,
            geom.plate_area_mm2 if geom else None,
            geom.washer_area_mm2 if geom else None,
            eff_area_mm2,
            geom.px_per_mm if geom else None,
        ]

        for sp in species_rows:
            sp_anns = [a for a in anns if a.species_id == sp.id]
            count = len(sp_anns)
            density = (count / (eff_area_mm2 / 100)) if eff_area_mm2 else None
            areas = [a.area_mm2 for a in sp_anns if a.area_mm2]
            mean_area = sum(areas) / len(areas) if areas else None
            mean_diam = (2 * math.sqrt(mean_area / math.pi)) if mean_area else None
            row += [count, density, mean_area, mean_diam]

        writer.writerow(row)

    return Response(
        content=buf.getvalue().encode(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=barnacles_subsample.csv"},
    )


def _hex_to_bgr(h: str) -> tuple:
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)
